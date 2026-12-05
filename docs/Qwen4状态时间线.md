# Qwen4-35B-A3B 如何进入统一资源时间线

**结论。** 纯文本、MTP 关闭、TP4/TP8、EP1 的 Qwen4 已接入同一套状态版本检查、资源排程和服务指标计算。CPU 可以检查 GDN 状态连续性、QSA 压缩块边界、PLE 查表地址和通信前后依赖。每步耗时取决于输入的速率和通信定价。H20/H100 的实际执行分支、有效带宽和客户端延迟仍待采集。文中的层编号从 0 起算。

## 固定的一手资料

2026-12-05 对照 [Qwen 官方配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json)、[分片索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/model.safetensors.index.json) 和 [vLLM 实现](https://github.com/vllm-project/vllm/tree/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp)。模型 revision 为 `849378c8db0d4537b7c6731738147378729d8920`。vLLM 参考 commit 为 `0905896b6656eb0669771b5ef999c44a6e74a77b`。离线容器的版本和实际派发需要在会话清单中单独核对。

- [配置副本](../config/qwen4-35b-a3b.json) 的 SHA-256 为 `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`。适配器读取 `text_config`，保留原配置以核对模型标识和分支。40 层按三层 GDN 加一层 QSA 重复十次。配置中的 `full_attention` 由 [NVIDIA 后端](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/nvidia/model.py) 解释为 QSA。
- [哈希常量](../config/qwen4-ngram-hash.json) 从 [第 33 个权重分片](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/model-00033-of-00033.safetensors) 的表头和 280 B 数据提取。表头 JSON 长 81,464 B。数据区的前 280 B 含 3 个乘数、16 个词表偏移和 16 个词表长度，均为小端 int64。整理后的 JSON 的 SHA-256 为 `fa3b965bf2fe01adecf7f439f60919be615fa0e7efab21ba70f3350848e5cd1a`。CPU 回放只需要这些常量和形状。与整模输出是否数值一致需另行验证。

## 每个 batch 如何生成图

[入口](../uni3sim_pro/qwen4_cli.py) 校验 revision、token 范围、纯文本和 `speculative_tokens=0`。回放使用给定 prompt 和输出 token ID。一个成员的 `before` 是已处理的 token 数，`scheduled` 是本轮处理的 token 数。prefill 允许分块，decode 每轮一个 token。最后一块 prefill 和各轮 decode 才产生采样行。中间块跳过 LM head 和 logits 通信。输出 ID 用于恢复后续输入，模型不做数值推理。

[适配器](../uni3sim_pro/qwen4_model.py) 的 `step_work` 从实际成员构造有序事件，`graph_for` 映射到 [状态引擎](../uni3sim_pro/state_timeline.py)。状态键由请求、状态种类、所属层和 rank 组成。Qwen 使用 rank 值 −1 表示 TP 组共同进度，容量仍按每 rank 核算。普通版本为已处理的 token 数，压缩索引版本为已完成的块数。引擎对读版本做精确匹配，自动连到最近写者，保留跨步边。请求完成后释放全部状态。单个事件覆盖同一 batch 的一组行，算量按每行可见前缀求和，避免把预填充末尾长度套用于所有行。

| 阶段 | 状态与计算 | 存储和通信 |
|---|---|---|
| 词嵌入与 PLE | 主词嵌入按词表分片并 AllReduce。随后可在 L0 启动主机查表，L1 的 PLE AllReduce 同时等待 L0 和已返回的行。设备查表在 L1 发起。投影后更新短卷积历史 | 查表按行归属分摊字节，主机时间使用节点共享速率。每个 token 的 16 个 BF16 行共 4,096 B。L1 的短卷积状态按 rank 复制 |
| GDN，30 层 | 算 Q/K/V、门控和输出投影。卷积历史与递推矩阵都从上一版本读，更新到本轮末尾。首块从空状态开始 | 每请求每层 FP32 矩阵大小为 32 × 128 × 128 × 4 / TP。BF16 卷积历史大小为 3 × 8,192 × 2 / TP。按每请求每步写回一次，已有前缀时读一次 |
| QSA，10 层 | 每层有独立主 KV、原始索引尾部、压缩索引和选块状态。先发布 KV 与新压缩块，再选择，再读已选 KV。复用已完成块，分块边界处传递尾部 | 主 KV 共 2 个头，TP4/TP8 时每 rank 各存一个头的 K 和 V，合计 1,024 B/token/层。每完成四个 token 产生一条 128 维 BF16 索引，所有 rank 复制。容量随完整上下文增长 |
| HC 与 MoE，40 层 | 两处超连接各计四路隐藏状态的低秩混合和注入投影，最后另有输出混合。每 token 在 256 个专家中取 8 个，并执行共享专家 | HC 和 router 权重按 rank 复制。专家权重按 TP 分片。同层同批每个激活专家的权重计一次读取。每层注意力和 MoE 输出各发一次 AllReduce |
| 输出 | LM head 仅处理采样行 | 以词表分片的 BF16 logits AllGather 为参考派发。每 rank 输入为采样行数 × 248,320 × 2 / TP |

**QSA 的带宽与容量应分别解读。** 对一行可见长度 `v`，已完成块数为 `b = floor(v/4)`，索引评分计 `b` 个块，注意力计 `4 × min(b, 512) + v mod 4` 个 token。可见 2,051 时计 2,051 个，达到 2,052 时计 2,048 个。选择数量影响本轮读取，主 KV 仍保留全部 token。尾部按逻辑占用计费，物理环形缓冲和分页开销需另计。每个查询的读取独立累加，尚未模拟 kernel 内共享、L2 复用、压缩索引 FP8、短上下文优化或实际 top-k 块 ID。[QSA 注意力](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/nvidia/qsa.py) 与 [索引器](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/nvidia/qsa_indexer.py) 可用于核对对应后端。

**GDN 的状态容量与长度无关。** 单请求跨全部 30 层，在 TP8 每 rank 有 7,864,320 B 递推矩阵和 184,320 B 卷积历史。TP4 两项翻倍。算量使用等价递推中的衰减、矩阵与向量收缩、秩一更新、卷积及线性投影。分块 prefill 的并行扫描、临时矩阵、融合门控和寄存器使用可能显著改变实际时间。另有 PLE 的 147,456 B/请求/rank 卷积历史，来自 8,192 通道 × 9 个历史位置 × 2 B。

**PLE 可以复算地址。** 当前位置与最多两个历史 token 分别乘指定乘数并按位异或。历史不足或遇到上一 EOS 时用 EOS 填充。bigram 和 trigram 各八个 head，逐 head 对词表长度取模后加偏移。表共 160,003,086 个有效行，按 512 对齐后以连续区间分给 ETP，本场景设 ETP=TP。输出含各 rank 字节和唯一行数。当前重复访问仍按冷读计费。主机与 GPU 的并行来自前一层的预取窗口，实际 pinned/UVA 路径、异步流、NUMA、缓存命中和读放大都需要测量。[地址生成与预取](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/nvidia/ngram_embedding.py)、[表分片与归约](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/common/ngram_embedding.py)、[PLE 卷积](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/nvidia/ple_layer.py)。

**路由与通信是显式假设。** 可提供 `routes[request_id][str(position)][str(layer)]`，每条必须有八个不重复的合法专家 ID。缺少整个账本时按请求、位置和层生成确定性路由，同 token 在固定/自由分支的专家选择保持一致。未重放真实路由概率、专家容量限制或 EP 交换。每步参考路径有 82 条 AllReduce，生成采样行时增加一条 AllGather。每条操作携带 rank 集合、类型和每 rank 输入，默认 ring 计逻辑发送量。HC 序列并行、融合、custom AllReduce、仅向一个 rank gather 或分布式采样都可能改变消息清单。优先用真实派发替换参考清单，再评估链路定价。[超连接实现](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/common/hyperconnection.py)。

## CPU 复现与证据边界

在工程根目录使用 Python 3.11。以下命令创建新目录，两个模型共用同一组合成到达、长度和整数 ID。不同词表对同一整数的语义可以不同，跨模型适合比较机制和排程。

```bash
out=$(mktemp -d)
python3 -m unittest tests.test_qwen4_model
python3 -m uni3sim_pro qwen4 smoke --world-size 8 --ngram-placement host \
  --trace-out "$out/trace.json" --out "$out/host.json"
python3 -m uni3sim_pro qwen4 replay --world-size 8 --ngram-placement device \
  --trace "$out/trace.json" --out "$out/device.json"
python3 -m scripts.compare_state_timelines --world-size 8 --out "$out/compare"
```

`smoke` 与 `replay` 各输出固定和自由分支。前者保留输入成员序列，后者按到达和预算重排。价格函数和版本规则相同。比较 `first_shape_difference`、`free_minus_fixed`、逐请求首末 token 和每步 `resource_timeline`。吞吐保留全节点与每分配 GPU 两个分母。设备表命令是同轨迹的放置敏感性实验。虚拟输出无客户端交付延迟，只有加入独立客户端数据时才可算相对真机的误差。

[测试](../tests/test_qwen4_model.py) 覆盖 GDN/PLE 容量、QSA 的 3→4 和 2,048 附近边界、分块状态继承、EOS 与哈希常量、主机和设备查表的正确时点、专家账本、通信计数、纯文本与 MTP 检查、轨迹导出再回放。另有统一引擎的版本失配和资源守恒检查。测试覆盖逻辑正确性，样本规模不足以推断生产分位数。逻辑状态预算不含常驻权重、工作区、分配器、图捕获和运行时开销。

## 迁移 H20/H100 时的验证顺序

1. 确认离线权重 revision、容器、TP、实际 PLE 放置、GDN 状态精度、QSA KV 和索引精度，检查显存及锁页内存余量。按节点各自保存清单。
2. 用 3/4/5 和 2,047/2,048/2,051/2,052 的上下文测试压缩块与短路径。记录索引写入数、选块 ID、真实 KV 分配、逐 rank 字节和单 kernel 时间。测完整 prefill、分块 prefill 与单 token decode 的 GDN 时延。
3. 对照 PLE 行 ID、各 rank 所有权和实际访问量。记录预取开始、完成和消费时点，再比较主机与设备放置。检查每层消息数量、输入精度、长度、算法和最慢 rank，重点核对 logits 是否走 AllGather。
4. 使用独立会话验证固定回放，按算子、主机读取、通信和未归因时间分解残差。再看自由调度首个分歧 batch，并以无钩子的客户端数据检查 TTFT、TPOT、吞吐。保留相同到达和实际输出长度，避免把采集开销混入模型误差。
