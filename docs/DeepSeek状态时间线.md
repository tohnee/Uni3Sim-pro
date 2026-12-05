# DeepSeek-1017 的状态、访存和通信依赖

截至 2026-12-05，`ds41` 的纯文本、无投机路径可按层执行依赖图。两条调度分支使用同一检查点、同一到达轨迹、同一组假设速率，各自持有独立的 KV 版本表和 Engram 缓存。研究者可以从任一批次追溯消费者读取的共享版本、主机提供的行、网络上逐条传输的字节，以及哪个等待决定本批完成时间。CPU 验证说明这些关系在模拟器里成立。H20 和 H100 上的实际执行顺序和耗时仍需测量。

## 结构依据

主干几何根据 DeepSeek 的[固定配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json)、[参考模型](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py)和[哈希实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/engram.py)。[vLLM v0.34.0 Engram](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/common/engram.py) 中的 `prepare_embeddings`、`_finish_prefetch` 和 `embed` 给出提前发起查询、逐层等待和收集 TP 头的逻辑依据。实际实施的重叠取决于流、表放置和运行模式。本轮只模拟 TP4/8、EP1，取 eager TP 的逻辑通信分解，不外推到 DP、SP 或融合通信。层号从 0 开始。

## 从一批输入到完成时间

[工作量账本](../uni3sim_pro/ds41_model.py)遍历请求、绝对 token 位置和 40 个主干层，记录每层的可见行、索引评分、专家集合、FLOPs 和逻辑字节。[适配器](../uni3sim_pro/ds41_graph.py)在[共享引擎](../uni3sim_pro/state_timeline.py)上发布状态并建立依赖。时间轴分为 TP 组 GPU、节点共享主机通道和 TP 互连。批内 GPU 计算和依赖其结果的通信按程序顺序串行，主机提前读可与之并行。前一批排空后再启动新批。逻辑状态带请求 ID 和层号，rank 为 -1 表示 TP 组的共同版本，Engram 则逐 rank 标记。

| 阶段 | 发布与读取 | 逻辑通信及计费 |
|---|---|---|
| 入口 | 从本轮已知输入 ID 推导 n-gram 地址，在词嵌入归约之后预取第 1、14 层主机缺失行 | 嵌入 AllReduce，每 rank 输入为 token 数 × hidden × 2 B |
| Engram | 消费者等待本层本请求各 rank 的预取完成。每 token 每层的 24 个头按 TP 分片，TP4 每 rank 6 头，TP8 每 rank 3 头。一条表行 264 B | 对已展开 BF16 头做 AllGather，随后 WKV 投影和第二条 AllGather。分片输入由输出字节除以 TP 得到 |
| 压缩与窗口 | 各层更新局部窗口。第 2、8、14 层每两 token 完成一条共享 KV 和索引键，第 20 层每 token 完成一条。完整行版号为已完成行数，半组跨批保留 | 每 rank 的窗口行 528 B，共享 KV 行 288 B，索引键 68 B。写流量只归生产层，消费者读取另计 |
| 索引与注意力 | 第 2、8、14、20、24、28、32、36 层对可见键评分。20 层发布候选块，后续重新评分层复用候选块和 20 层的索引键。其余层复用最近选择结果。选择版号为本轮查询区间的右端点 | 评分 AllReduce 计每个被评分行 4 B。输出投影后执行激活 AllReduce。图上以查询区间为执行粒度，账本逐 token 实施因果行数约束 |
| MoE 与采样 | 路由可来自提供的专家记录，否则使用确定性合成路由。分层去重计费专家权重。仅采样行产生词表输出 | MoE 输出 AllReduce，最后一次词表 AllGather 仅覆盖采样行。未包含专家并行 AllToAll |

例子取连续三个 chunk，宽度分别为 2、1、1。第一批的 `L02.publish` 产生第 1 条压缩行，第二批完成至位置 3，`L03.attention` 的 `after` 仍指向第一批的生产事件，同时使用第二批的新选择结果。第三批先读上批遗留半组再发布版本 2。共享只改变行的生产者，后续层在各自查询上仍有读取成本。若选 `ced_bounded`，前缀超出末尾窗口时，第 20 层只维护键值，21 层起跳过该前缀。详见[计算与存储公式](DeepSeek-1017计算与存储.md)。

每条消息单独建 `Operation`，输出 `payload_bytes` 始终按单 rank 输入定义。ring AllReduce 的 TP 组合计为 2(P−1) × 输入，AllGather 为 P(P−1) × 输入。极小评分 AllReduce 的输入若小于 P 字节，公共 ring 注入器需要每片至少 1 B，适配器补齐到 P 字节，同时保留 `meta.unpadded_payload_bytes`。批次的 `tp_padding_tx_bytes` 报告额外计入的合计发送字节。这是模拟器约束，实际 NCCL 算法和填充待测。

## CPU 复现与核对

从项目根目录执行，使用[基础环境](../README.md)中的 Python 和已构建的原生调度器。未提供 `--resource-timeline` 时沿用原聚合公式。

```bash
mkdir -p runs/ds-timeline
python3 -m uni3sim_pro ds41 smoke --world-size 8 --resource-timeline \
  --engram-placement host --trace-out runs/ds-timeline/trace.json --out runs/ds-timeline/tp8.json
python3 -m uni3sim_pro ds41 replay --world-size 4 --resource-timeline \
  --engram-placement host --trace runs/ds-timeline/trace.json --out runs/ds-timeline/tp4.json
python3 -m unittest tests.test_ds41_graph tests.test_ds41_model
```

三个请求，17 个输入 token 和 8 个输出 token。默认每 rank 算力 100 TFLOP/s、HBM 1000 GB/s、互连 100 GB/s，整机主机通道 32 GB/s。批启动 1 µs，主机表无行缓存。下表为默认速率和原生自由调度得到的 **CPU 情景结果**，采用 InferenceX 的请求级统计口径，虚拟引擎交付延迟设为零。两款卡共用这组假设，不能据此排名。只有三个请求，分位数只用于检查计算口径。

| TP | 调度 | 批次 | 逻辑 TP 消息 | P90 TTFT，ms | P90 TPOT，ms | 输出 tok/s，整组 |
|---|---|---:|---:|---:|---:|---:|
| 4 | 固定 | 6 | 563 | 30.771 | 13.507 | 189.49 |
| 4 | 自由 | 4 | 376 | 24.004 | 10.142 | 223.98 |
| 8 | 固定 | 6 | 563 | 16.878 | 7.504 | 339.22 |
| 8 | 自由 | 4 | 376 | 12.808 | 5.513 | 408.56 |

查看 `fixed.steps[i].resource_timeline.events` 与对应的 `free` 字段，事件有步骤内起止时刻和跨步骤唯一 ID。主机事件 `meta.rank_reads` 包含每次请求的位置、rank、查表行和缺失行，可从缺失行数 × 264 B 还原 `bytes_by_rank`。图中 HBM、主机、TP 和 FLOPs 逐批与逻辑账本核对。长上下文的完整行日志体积与查询数成正比，使用真实请求时应留在本地并限制归档范围。

## 待验证的假设

- 缺省的 Engram 地址依据已给 token ID 确定，亦支持外部地址记录。行目录和 LRU 预判遵循逻辑 token 顺序，尚未模拟真实缓存替换、缓存行合并、UVA 事务、NUMA 带宽竞争或共享 PCIe 根。未计算哈希 kernel、排队与逐 rank 到达差。两层查询在词嵌入归约完成后发起，主机通道串行服务，默认重叠可高估收益。
- 状态图检查版本与生产者，CSA2 未执行真正的 top-k 评分或生成逐头命中索引。中间激活、allocator、寄存器溢出和 L2 命中未计入逻辑账本。GPU 每个节点取计算与 HBM 服务时间的较大值，MoE 与 mHC 仍按层合并。
- 模型推导的消息列表需对照服务的 NCCL 或 custom 派发。系统可替换逐条消息价格，带宽价格无法覆盖真实启动和并发。启用 CUDA Graph、融合或分片方式变化时，独立核对消息次数、输入视图和数据类型。
- 本轮同步修正 Engram 微基准。旧版单 rank 查询形状使用 24 个头，本轮按 rank 的 24/P 头发起，旧数据不能直接与新批次拼接。微基准采样热区仍为合成地址。
- 按[集群方案](DeepSeek集群环境.md)分 H20、H100 采样。分别保留固定形状和同到达自由调度的测试集，以及关闭钩子的客户端时间。先验证真实采样行与消息，继而校准主机读取和层耗时，最后比较独立会话上的 TTFT、TPOT 和吞吐。此路径关闭 DSpark，不覆盖投机回滚。
