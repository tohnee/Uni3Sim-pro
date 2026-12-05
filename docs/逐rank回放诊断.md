# 从逐 rank 记录定位服务回放误差

2026-12-05 · [运行手册](逐rank集群复现.md) · [采集点](逐rank采集.md) · [QSA 与 MoE](Qwen4选块与路由.md) · [原始记录](../evidence/rank-observation/) · [状态时间线原理](统一状态与依赖时间线.md)

**已证实的范围。** 两个纯文本 TP8 服务均可通过独立的调度、worker 和客户端日志完成归因。DeepSeek 关闭 DSpark，Qwen4 关闭 MTP，两边均请求将条件嵌入表放在主机。本次用八个独立 CPU 进程和两次服务启动验证了整条链路，另用真实 CPU 张量与 Gloo 验证片段。固定引擎源码提供采集位置的依据。真机设备数为零，实际 NCCL / custom 派发、主机流量、读与算的重叠比例、选块分布和性能误差尚无测量值。[采集器](../uni3sim_pro/rank_capture.py)和[诊断器](../uni3sim_pro/rank_analysis.py)分别负责编码与解释。

## 合并时保留三种时间

| 时钟 | 采集位置 | 合法的比较 |
|---|---|---|
| 主机单调时钟 | 客户端发出、收包，调度器进入和返回 schedule、进入和返回 update | 同一启动域内，以客户端窗口起点为原点。组批前的间隙、调度、派发至更新、更新耗时分别保留 |
| 单 rank 设备时钟 | worker 执行至采样的包络，通信与查表、计算模块的流事件 | 相对同卡同批起点。取各 rank 包络时长最大值，不能把不同 GPU 的起点视为同步。计时含主机提交空隙及观察干扰 |
| 模拟虚拟时钟 | 固定回放重用真实成员，自由调度按实际发出时间重新排队 | 批次时长和客户窗口相对时刻可分别比较。两条分支的输出 ID 都来自轨迹，消费者感知的排队、网络与序列化由客户端对照评估 |

先匹配模型、版本、会话、TP、rank 和设备 UUID。原始非空批次序号必须连续，worker 与调度器成员按照请求、已处理量和本批推进量逐一对应。预热按照独立请求 ID 排除。混入不属于计划的请求、漏掉 rank 或有重复设备均拒绝。用于对齐张量的 `runner_members` 保留执行顺序，不能通过排序推断张量属于哪个请求。真机会额外核对两个 server manifest 的设备映射、驱动、CUDA、NCCL、PyTorch、vLLM 和发动服务的参数。重新模拟输入并比对保存的回放，防止拿旧预测解释新记录。

## 如何读 rank-analysis.json

1. 先看 `source_kind`、`hardware_run_performed`、`excluded_untracked_batches` 和 `batch_count`。随后检查 `independent_control.matched_output_ids` 和各请求的 `issue_minus_observed_ns`。目标到达完全相同仍可能产生不同的实际发出时刻。输出 ID 不一致时，不给出配对误差，保留两边各自的指标。
2. `dispatch_profile` 按操作、每 rank 输入字节、派发后端分组。默认将 ≤65,536 B 定义为小消息，可用 `--small-bytes` 调整。该阈值是分析选择。样本为 rank 级调用，不能直接用作组级次数。AllGather 输入指单个参与者提供的数据，gather、reduce_scatter 各自单列。观察不到后端时记 unknown。外层与实际命中的后端各自计时，`outside_core_ns` 是二者之差，可能含排队、主机开销和布局转换。无内层事件时保留空值。
3. `diagnosis.batches[i].messages` 给出组级调用次数和首个不匹配。只有各 rank 顺序、字节和参与者一致且为完整 TP 组，才认定组级调用。只有预测序列也完全匹配才逐条比较最慢 rank 和预测时长。这是同一序号的候选对应。相邻同形消息的语义仍需用原始层号、调用点和内核名确认。如果第一条就错，先查是否融合、padding、派发成 gather 或换了进程组。修正结构后再拟合启动项。
4. `per_rank` 中的 `scope_overlap_ns` 为预取与计算区间并集的交集长度。多层嵌套只计一次。`distinct_stream_overlap_excluding_comm_ns` 限不同流且排除通信窗口。`prefetch_outside_compute_scope_ns` 只表明未被计算范围覆盖，是否阻塞消费者还要检查依赖。缺任一类观测返回空值。模块范围可能含空洞，只有 [CUPTI 内核分析](../uni3sim_pro/rank_profile.py)能结合 launch correlation 单独检查实际核执行区间。两者都不直接提供 PCIe 物理字节。
5. `signed_cost_error_ns` 为预测批时长减调度器入口至更新返回的壁钟时长。另给出与最长 worker 包络的差。前一种比较包括调度和观察开销。`start_drift_ns` 与 `end_drift_ns` 包含前面各批的累计影响。两者之差为该批签名误差。MAE 为绝对批误差均值，WAPE 为绝对误差之和除以观测批时长之和。先看 `worst_absolute_batch_error_index`，再对照该批通信、主机查表和上批后间隙。不能把重叠资源的时间直接相加解释误差。
6. `first_free_divergence` 是首个成员或推进量发生变化的批次，忽略成员排列。它同时给出同形前缀的耗时误差、末端漂移和两次调度边界间客户端发出的请求。客户端发出早于服务端接纳，列表只能提示候选原因。后续批次工作量已变化，不再做逐序号耗时归因。
7. Qwen 的 `qwen_observations.coverage` 区分完整、缺层、rank 集合差异和仅顺序不同。选块与专家各自通过覆盖检查后才送入 `qwen_observations.replay`。该回放以真实决策为条件，刻画已知路由下的工作量。默认回放和独立控制组不使用观察组的决策。对给定输出的自由调度保持每 token 选择不变，这个假设需用另一个组批会话验证。
8. `independent_control.scores` 按固定、自由、观察客户端和无钩子客户端列出 InferenceX 与 MLPerf Server 指标。成对误差以控制客户端为分母。另外 `free_on_control_arrivals` 用控制会话自身的实际到达和输出长度重新运行自由调度，不导入观察组的决策。控制组无调度记录，因此无法构造控制组的真实固定批次。吞吐按整个 TP 组的客户端输出 token 除以窗口时长。指标为兼容视图，不构成官方 benchmark 成绩。

## 留下可复算的证据

在工程根目录运行以下命令，前两条读取归档重建分析。后两条启动新的回环会话，HTTP 时延和首次分歧可以随主机负载改变。输出目录应使用新路径。

```bash
python3.11 scripts/bootstrap.py
export PATH="$PWD/.venv/bin:$PATH"
tmp="$(mktemp -d)"
for model in ds41 qwen4; do
  python -m uni3sim_pro.rank_analysis "evidence/rank-observation/$model" --out "$tmp/$model.json"
  python -m scripts.rank_loopback "$model" "$tmp/$model" --control-first
done
```

[CPU 归档表](../evidence/rank-observation/README.md)保留一次实跑的数值。用已知的合成时间线做回归时，第二批观测时长为 94 ns，预测为 80 ns，该批误差 −14 ns。开始时已提前 40 ns，完成时提前 54 ns。首个分歧落在该批，测试会定位到在两个边界之间发出的请求。这个[受控反例](../tests/test_rank_analysis.py)检验计算方向。真实 CPU HTTP 回环的时延受进程调度和日志写盘影响，不能用来拟合 GPU 参数。

## 上机后的判定顺序

先用短计划确认模型加载和各钩子覆盖，再跑跨 2,048-token 边界的计划。如果小消息数目对不上，保留未匹配记录，核对实际后端和层号，分别运行允许和禁用 custom AllReduce 的作业。在相同 SKU 用另一对会话交换控制与观察顺序。另开短 profiler 会话确认预取是侧流、同步路径还是融合内核，并核对消费者等待。Qwen 先检查同 token 的选块与专家是否跨 rank 一致，再比较默认回放和已知决策回放的批次误差。最后在独立负载上验收客户端指标。任何参数拟合都应与留出会话分开，本次未拟合 GPU 速率。
