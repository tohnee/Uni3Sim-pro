# Uni3Sim-pro 如何模拟大模型推理服务

**从请求调度到算子、存储事务与通信包，以及新一代模型的适配边界**

2026 年 12 月 5 日 · 技术架构综述 · 统一状态与依赖接口版

## 核心结论

Uni3Sim-pro 通过改变每批请求的完成时刻来模拟服务。模型结构决定本批要做哪些运算、访问哪些状态、发出哪些消息。设备和互连模型给这些工作估时。调度器推进虚拟时钟，把已完成的 token 和可回收的状态交还给队列。下一批有哪些请求，取决于此刻已经到达哪些请求、还有多少 token 预算和可用槽位。**改进一个 kernel 会同时改变本批的时间与后续分批。** 这条反馈解释了为什么一项优化可以提高总吞吐，同时让某个请求的首末 token 间隔变长。[原生调度循环](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/schedule/single_pool_engine.py#L43) · [Pro 的计价回调](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/calibration.py#L364)

**三块模型的耦合程度取决于入口。** 原生路径把算子、搬运与通信排进资源日历。Pro 的 Qwen3 TP2 采用逐 rank 经验校准。新版 DeepSeek-1017 普通文本开启 `--resource-timeline` 后，会把 CSA2 的发布与复用、Engram 的主机读取、逐层计算和逐条 TP 消息排在同一时间轴。新接入的 Qwen4 文本默认采用该接口。模型工作量能够驱动虚拟引擎的固定与自由调度，GPU 和主机仍以情景速率计价。独立的八介质存储模型尚未按地址接管这两条文本路径。GLM、DSpark 及 DeepSeek 的历史汇总路径各自保留原计价。[统一资源时间线](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/state_timeline.py) · [DeepSeek 依赖图](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/ds41_graph.py) · [Qwen4 工作量与状态](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/qwen4_model.py)

**模型演进已经改变了工作量的定义。** DeepSeek-1017 的压缩 KV 有跨层所有者，GLM 的递归状态随活动请求数增长，Kimi K3.1 Pro 在 KDA 层之外引入稀疏选择，MiniMax M4 把未来层的块选择提前执行。用“层数 × 相同的 attention × 每 token 固定 KV 字节”推算这些模型，会同时误判算力、容量和关键路径。四个目标中，DeepSeek-1017 和 Qwen4-35B-A3B 已有 TP4/8、EP1 的纯文本回放。MiniMax M4 与 Kimi K3.1 Pro 仍处于研究阶段。Qwen4 先关闭 MTP，DeepSeek 的 DSpark 仍用独立入口。[Qwen4 入口](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/qwen4_cli.py) · [DeepSeek 层计划](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L41) · [GLM 状态](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/glm_model.py#L42) · [上游模型目录](https://github.com/thu-nics/uni3sim/tree/ec4c797f3009f918b21df66555118e39430b8e46/configs/model)

### 版本与证据

本文由上一版审计和新版实现验证组成。旧审计基线为 Pro `f6c7b0c`、Uni3Sim `ec4c797` 和 ProtoBridge `408d470`，旧版 268 项回归与机制实验保留当时的提交链接和实验口径。新增状态与依赖接口以发布标签 `v2026.12.05-state-timeline` 为准，相关段落链接新代码及 CPU 证据。文中“CPU 复现”指对应版本的计数或虚拟时间，“官方披露”指模型发布材料，“待实测”指需要 H20/H100 或相应器件才可核实的量。两款卡均未在本次执行。[版本锁](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/sources/lock.json) · [双板证据](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/phasecal/boards.json) · [前次审计](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/架构存储互联代码审计-2026-12-04.md) · [TP8 归档](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/evidence/state-timeline/tp8/summary.json)

## 请求如何驱动三块模型

```mermaid
flowchart TD
  R["请求流 · 到达时刻、输入与输出约束"] --> S["调度 · 选请求、分配本轮 token"]
  S --> W["工作量 · 各层、序列位置与 rank"]
  W --> A["原生图 · kernel、访存、通信依赖"]
  W --> B["Pro 文本回放 · 工作量汇总或阶段价格"]
  A --> T["完成时刻 · 输出 token、更新状态"]
  B --> T
  T --> S
  T --> M["逐请求 TTFT、TPOT 与窗口吞吐"]
```

图中两条计价路径都能推进时钟。它们输出的解释粒度不同。要判断一次实验能回答什么，应先确认模型入口、计时来源和输出终点。

| 入口与运行对象 | 一步的时间从哪里来 | 能回答的研究问题 |
|---|---|---|
| 原生 Uni3Sim。Pro 的 Qwen 示例通过配置清单启动，工作负载经调度、虚拟前向、算子展开、预测和时间线。 | 具体硬件与启动选择下的 kernel 时间、依赖与资源占用。可选接冷恢复和 H200 TP2 互连补丁。 | 哪条依赖让 token 晚到，迁移或集合通信的替换会不会改变后续排队？[启动器](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/scripts/run_upstream.py#L13) |
| Qwen vLLM TP1/TP2 轨迹回放和 H20/H100 算子校准。 | 同形状整步样本中位数，或逐 rank 的算子样本与服务端校正。 | 已知形状误差来自 kernel、通信还是调度？另一种到达序列会出现什么新形状？[整步价格](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/calibration.py#L265) · [算子价格](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/sxm_model.py#L412) |
| GLM-5.3-Flash、DeepSeek-1017，TP4/8、EP1，纯文本。 | 传统汇总路径中，层与位置决定工作量，再按计算、HBM、链路和主机速率折算。普通自由调度使用上游单池 conformance 后端。 | 哪种模型机制增加逻辑流量，改变阶段工作量或并发上限？[文本回放](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/text_replay.py#L325) |
| 新版 DeepSeek-1017 与 Qwen4-35B-A3B，TP4/8、EP1，无投机 | 请求状态版本约束读写，主机提前读取，通信逐条定价。两种调度共享费用接口 | 哪条依赖使用户多等了一步？查看首次组批分歧和逐资源关键路径。[统一资源时间线](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/state_timeline.py) |
| DSpark，逐请求草稿与接受轨迹，固定/自由 × 开/关。 | 目标和草稿分别估时，或从独立会话拟合 target、verify、draft 和主机余量。使用 Pro 自己的同步调度循环。 | 给定接受轨迹，分批和阶段价格怎样改变请求时延？[调度与计价](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_replay.py#L269) · [阶段拟合](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_diagnosis.py#L343) |

### 一次请求的事件顺序

1. 请求带着计划到达时刻进入流。采集时另存实际发起时刻、prompt token 和流式输出。虚拟时钟在队列空闲时跳到下一次到达。合成工作负载可以给定输出长度，轨迹回放可以给定实际 token。回放已有 token 时，生成内容是输入条件。[请求与批成员](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/schedule/schedule_step.py#L15) · [客户端读取](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/calibration.py#L48)
2. 调度器依据已完成前缀、prefill 剩余长度、decode 槽位与预算组批。同批可以有分块 prefill 和单 token decode。普通文本路径用 `before` 与 `scheduled` 表示各请求从哪个绝对位置开始、本轮处理多少个位置。框架调度后端和合成调度后端有各自的版本与约束。[上游单池](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/schedule/single_pool_engine.py#L293) · [回放后端选择](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/calibration.py#L293)
3. 定价器返回本批耗时。对同步深度 1 的批次，开始时刻至少等于前一步完成时刻和最晚成员到达时刻，结束时刻为开始加耗时。完成事件推进计算位置、释放输出、结束请求并更新队列。原生多资源和流水场景按事件依赖计算，不能用一个串行公式概括所有部署。[完成事件](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/schedule/single_pool_engine.py#L403) · [资源日历](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/kernel_lowering/execution_timeline.py#L368)
4. **固定回放**保留每批成员和输出，把待评估的价格代入，便于隔离定价偏差。`locked.reprice` 还可保留原有空闲间隙。**自由调度**让新价格决定下一批形成的时间，报告第一个发生分歧的 batch。两个分支之间的差包含执行时间与队列反馈的交互。客户端另有传输和收包过程，应与引擎虚拟终点分别评价。[固定回放](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/locked.py#L21) · [自由回放与首次分歧](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/calibration.py#L391)

**队列反馈的数值例子。** 仓内 Qwen3-4B TP1 的两个请求同时到达，各输入 4、输出 4 token。并发上限 2 时四步完成，虚拟 P90 TTFT 为 4.542 ms。上限 1 时需八步，第二条请求在 18.017 ms 才入批，P90 TTFT 为 20.733 ms。后文的存储对照进一步量化了冷前缀升迁通过槽位占用传到第二条请求的时间。该实验是 A800 分析情景，适合检查因果路径。[四组原生结果](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/验证结果.md#L11)

## 计算架构如何估时

### 原生路径从虚拟前向展开到硬件服务

**前向图保留张量语义。** 对已适配的模型，`ForwardTrace` 追踪 shape、dtype、stride、存储与视图、别名以及原地修改。用这些元数据可以识别哪次写产生了后续算子的输入、哪些张量共享同一存储、临时工作区何时存活。运行时还要绑定各序列长度、路由、并行组和 KV 位置。具体模型的计算图有分支时，能否走到该分支取决于源码与输入契约。[虚拟前向](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/workload/traced_forward.py#L599) · [服务前向设计](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/serving_system.md#L39)

**算子展开决定实际发出的工作。** `execute_step` 调用 `lower_workload` 生成 KernelPlan，将逻辑算子映射到目标实现、分片、数据类型、tile、grid、split、临时缓冲和启动方式。然后 `predict_kernel_plan` 用 KernelSpec 与 HWSpec 逐项求解，最后构建执行时间线。若 split-K 产生部分结果，主核的输出、归约器的读取和归约依赖都要计入。数学上相同的 GEMM 在不同布局和启动策略下可能有不同费用。[展开入口](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/execution.py#L1248) · [调用预测](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/kernel_lowering/kernel_predict.py#L451) · [KernelSpec](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/kernel_spec.py#L6060) · [HWSpec](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/hardware_spec.py#L11079)

| 核心算子 | 从模型语义得到的需求 | 硬件怎样服务 |
|---|---|---|
| GEMM | 数学工作为 `2BMNK` FLOP，同宽元素的最低逻辑读写量为 `(BMK+BKN+BMN)d` 字节。实际发出的 tile 还含边界填充、split 与归约。 | 根据目标矩阵管线、时钟、活跃计算单元、分波和缓冲来定价。小矩阵容易受到启动下限与尾波影响。查 H200 的启动选择和 GEMM predictor 可定位具体分支。[启动选择](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/launch_config/nvidia_h200/gemm_launch.py#L1056) · [预测器](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/predictors/gemm.py#L9013) |
| Attention | 令 `Vᵢⱼ` 为请求 i 的第 j 个 query 可见的 key 数。QK 与 PV 的主要工作约为 `2 × heads × (d_QK + d_V) × ΣVᵢⱼ`。两种头维度相同时简化为 `4 × heads × head_dim × ΣVᵢⱼ`。因果掩码、前缀、滑窗和稀疏索引决定求和范围。 | 按 tile、QK→softmax→PV 的依赖、KV 数据重用以及矩阵/向量管线建模。选中 token 数、发出 tile 数和 HBM 物理读是三个量。[attention 公式](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/kernel_performance_model.md#L514) · [预测器](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/predictors/flash_attn.py#L16491) |
| MoE | 每个 token 的 top-k 决定专家分派。各 expert 的 token 数决定 grouped GEMM 的行数、填充和权重重读。TP 影响切片，EP 决定 dispatch/combine 的目的 rank。 | 能取得路由和 worker 映射时，按最忙 worker 与资源约束计算。缺少路由时，只能按声明的分布估计。总激活参数量无法决定慢 rank 的耗时。[MoE 求解](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/kernel_performance_model.md#L549) · [fused MoE](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/predictors/fused_moe.py#L8055) |

**时间线决定哪些费用能够重叠。** 对独立且有足够缓冲的加载、计算、写回，稳态发射间隔是三者的最大值，执行时间还包含填充与排空。对有依赖的阶段，沿依赖累计时间。在服务图上，一个事件最早开始于输入就绪且资源可用的时刻。原生预测区分矩阵、向量、归约和特殊函数资源，并分别考虑缓存层级的请求率与字节率。是否使用这些细节取决于算子预测器和证据覆盖。原生 `fast` 模式复用已验证的图结构并重绑动态状态，仍执行统一的预测调用。[管线条件](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/kernel_performance_model.md#L430) · [内存服务](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/kernel_performance_model.md#L194) · [时间线构建](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/execution.py#L1409) · [编译复用](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/serving_system.md#L149)

### Qwen3 经验价格与 GLM/DeepSeek 的汇总价格

**Qwen 的经验模型分两层。** `StepCosts` 用各成员的阶段、已计算长度和本轮宽度形成排序键，同形状用 GPU 时长中位数，未见形状找相近的批次。SXM 的 `NodeCosts` 则先展开 Qwen3-4B 的 36 层算子次数，用两 rank 的测量表查值、插值或按相近形状推算。可用训练中实际派发的通信费用替换独立价格，再按阶段估计服务残差，取较慢 rank 的总价。混批的 attention 保留逐序列长度，纯 prefill 仍以均值查表。`(1,127)` 和 `(64,64)` 的 key 相同，因果配对数却是 8,129 与 4,160。这一反例界定了算子表的形状分辨率。[整步查表](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/calibration.py#L265) · [算子次数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/sxm_model.py#L96) · [插值与回退](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/sxm_model.py#L273) · [rank 汇总](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/sxm_model.py#L451)

**GLM/DeepSeek 的汇总路径在批次层估时。** 设 P 为 TP 数，F 为整组 FLOP，D 为本地逻辑字节总量，C 为通信字节总量，H 为主机读取字节。每卡算力 f、HBM 带宽 b、链路带宽 l 和整节点主机带宽 h 由情景参数给定。统一单位后，代码取 `T = launch + max(F/(P·f), D/(P·b)) + C/(P·l) + H/h`，有 Engram 主机流量时才加入最后一项。默认使用 100 TFLOP/s、1000 GB/s、100 GB/s、主机 32 GB/s 和 1000 ns 启动开销。它把计算与本地内存当作可重叠资源，把通信与主机项串加。先对算子求和再取 max，会掩盖相邻算子的瓶颈切换。两个串行算子若计算/访存耗时分别为 (9,1) 和 (1,9)，逐算子耗时合计 18，整步求 max 得到 10。这是公式的边界例。[计算公式](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/text_replay.py#L151) · [默认参数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_cli.py#L7)

**GLM-5.3-Flash 已展示混合层可建模。** 34 层 KDA 的 CPU 参考更新先对旧状态逐行施加指数衰减，用当前 key 估计 value，按门控后的误差做外积更新，再投影 query。11 层稀疏 MLA 对每个因果位置计算完整池和开放尾部，累计被评分的池及被选 token。服务回放使用这些几何计数、递归及卷积状态、专家直方图估计 FLOP 和字节。独立的数值参考用于验证算子语义。一次回放不会对每个 token 执行完整的模型权重前向。对于 Kimi 或 Qwen 的混合架构，可先复用状态分类，再核对其更新方程与布局。[官方模型](https://huggingface.co/zai-org/GLM-5.3-Flash) · [KDA 更新](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/glm_model.py#L75) · [逐 query 工作量](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/glm_model.py#L206)

## 存储模型

分析一次 decode，需要同时回答三个问题。**容量**决定请求的状态能否驻留，**流量**取决于这一步触及哪些行和哪些副本，**时延**取决于消费者何时拿齐所需数据。Uni3Sim-pro 的原生算子预测、八类介质事务模拟和模型专用回放分别在不同粒度上回答这些问题。只有在调用入口建立了完成依赖时，存储侧的延迟才会传到请求的 token 时间线上。

### 原生算子怎样估计片上缓存与显存流量

固定上游先把内核操作数表示成访存程序，支持连续、跨步、索引与间接区域。程序能区分累计请求字节和去重后的访问范围。例如，一个权重 tile 被四个计算 tile 读取，逻辑请求可累计四次，同一物理范围是否需要四次从显存取回则取决于复用。对于提供访问序列的路径，C 实现的 LRU 模拟器按键、大小和缓存容量更新命中与缺失，GEMM 可比较不同 tile 遍历顺序。应从具体 predictor 核对它是否采用这一访问序列。[访问区域](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/memory_access.py#L176) · [请求量与去重](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/memory_path_solver.py#L1521) · [LRU 与 GEMM](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/cache_traffic_sim.py#L91)

在采用 GPU 访存路径求解器的内核中，硬件配置给出 L2 和 DRAM 的延迟、有效字节速率、活跃单元及未完成请求槽位。求解器限制入口请求速率，使各级服务能力和在途容量都能承受该流量，诊断输出每级事务数、利用率、瓶颈和等待时间。对于具备相应服务参数的未饱和节点，排队等待按 M/D/1 计算。公式层随后按硬件配置仲裁 DRAM 读写，合成该算子的资源时间。由此可以解释两类不同瓶颈，例如小批 decode 在途读不足，大批 prefill 接近吞吐上限。具体瓶颈需以该内核的诊断和计数器验证。[层级实例化](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/memory_path_solver.py#L1641) · [服务速率求解](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/memory_path_solver.py#L2039) · [公式调用与仲裁](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/formula.py#L7755)

在服务层，容量规划对每个 rank 计算 `KV 可用字节 = 按策略可使用的 HBM − 本 rank 常驻权重 − 非 KV 预留`，再通过匹配版本的分配器得到块配置。层级管理器按请求与 token 区间追踪块，先保留目的端容量并登记搬运意图，核对完成事件的 rank、字节、端点和链路后更新驻留。原生 Host DRAM 后端依据方向、并发和访问模式选择工作点，单次服务时间取 `L + bytes/B`，排队由执行时间线单独计入。生产调度器负责准入、抢占与被驱逐请求的选择。[容量预算](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/kv_cache/kv_capacity.py#L1131) · [职责与完成校验](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/kv_cache/kv_cache_tier_manager.py#L535) · [主机服务时间](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/kv_cache/host_dram.py#L404)

### 八类介质怎样把地址变成时间

Pro 的 `Device.access(op, address, size, at_ns)` 接收带地址的事务。它先检查范围、对齐和提交时间，按最小访问单元切开，映射到通道、die、bank 和行。跨页请求以所有子事务的最晚完成时间返回。写事务先经总线再进入阵列，读事务先取阵列数据再占返回总线。每个 bank、通道和共享封装链路各维护可用时刻，既能表达独立 bank 的并行，也能表达返回链路的竞争。[地址映射与总线](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/storage.py#L95) · [提交与拆分](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/storage.py#L154)

| 介质 | 当前执行逻辑 | 对结果有影响的简化 |
|---|---|---|
| DDR、LPDDR | 记录打开的行。行冲突先预充电，激活受相邻 ACT 间隔和四激活窗口限制，刷新期间暂停阵列服务。LPDDR 配置闲置进入和唤醒开销。 | 刷新前登记的 ACT 可能落在刷新黑窗中，刷新后多个 bank 的激活间隔会被低估。 |
| HBM、3D DRAM | 复用 DRAM 行与 bank 逻辑，通过通道宽度、die 数、跨 die 跳数和封装共享带宽表达堆叠差异。 | 热降额是固定系数。目录默认 HBM 为 16 GiB、共享有效速率 819.2 GB/s，研究 H20/H100 时须显式提供相应参数。 |
| SRAM | 按 bank 并行或排队，计算读写耗时和传输能量。 | 端口、面积、泄漏与工艺的关系需要目标宏库。 |
| HBF | 接口按 64 B 对齐，阵列以 4 KiB 数据单元工作，每 bank 缓存两个单元。连续整页编程，块首计擦除，读回与写入有独立方向。 | 按提交顺序提前预留返回链路，一个慢读会阻塞另一通道已就绪的命中。 |
| 原始 NAND | 按块映射，跟踪已编程页，写入需要完整页，重新编程前按块擦除。 | 老化、坏块及重试分布需要额外数据。 |
| SSD | 用最小堆管理队列深度，槽位空闲后加入控制器延迟。写入按固定写放大计价，部分页写增加读改写。 | 稳态 GC、FTL 映射和 SLC 缓冲的演化尚缺，P99 需要设备轨迹验证。 |

参数目录覆盖八种介质，共用五类事务实现。通道有效速率为 `位宽 × MT/s × 效率 / 8000` GB/s，封装上限为 `共享 GB/s × 热降额`，传输取两条资源约束中较晚的完成时刻。阵列工作量按工艺时间系数和逐 die 延迟调整，动态能量按阵列和链路各自的传输 bit 数、每 bit 能量与相对电压平方计。参数目录标明研究情景，工艺名称本身无法测定时序。官网 HBFrame 公开案例可用于对照供给方式，Pro 的事务执行器由工程独立实现。[介质参数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/config/media.json) · [资源与能量](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/storage.py#L154) · [具体介质逻辑](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/storage.py#L180) · [HBFrame 官方案例](https://github.com/thu-nics/uni3sim-website/blob/91c3ed45a53d2e4d23cab2de24f2814977adc187/data/hbframe-tier.js)

**64 B 读请求的接口流量和阵列流量需要分别计数。** 本次 CPU 复跑默认 HBF，先读地址 0，再读 64，再读 4096，均等前一笔完成后提交。三次请求和返回链路都各传 64 B，阵列实际计费分别为 4096、0、4096 B，耗时分别为 5001、1、5001 ns。第二笔命中同一数据单元，第三笔进入另一个单元。这个例子解释了为何仅凭接口字节数无法估计阵列流量。这些时间来自目录参数。[命中与返回](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/storage.py#L214)

### 冷 KV 何时改变下一轮调度

独立的 `Hierarchy.supply` 支持四种供给方式。`direct` 从源介质读取，`promote` 从源读完后经可选桥写入 HBM，`restore` 从 DDR 后备副本恢复，`joint` 把互斥的热、冷区间交给 HBM 和源介质并行读取并等待两者完成。升迁完成后记录驻留时刻，目前以来源、地址、大小三元组精确匹配，已驻留大区间内的小区间仍可能重复搬运。[四种路径](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/hierarchy.py#L29)

原生服务的冷恢复补丁实际接入 `promote`。其作用域是单池、深度一、同步设备计时。每个请求预留 4 KiB 对齐起始地址，decode 所需冷前缀不超过已经计算的 token 数。Qwen3-4B BF16 每 token 的 GQA 有 `2 × 36 层 × 8 个 KV 头 × 128 维 × 2 B = 147,456 B`，TP2 均分后每 rank 73,728 B。四个冷 token 对应每 rank 294,912 B。每 rank 有独立复制引擎，共享桥按源读取完成顺序仲裁，设备派发等待最慢所需分片。随后原有 attention 消费本地 HBM，下一次调度看到的是推迟后的设备完成时间。[几何与分片](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/integration.py#L15) · [按就绪顺序仲裁](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/integration.py#L51) · [调度补丁](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/patches/cold-restore.patch#L31)

这次复跑 Qwen 单卡两请求、并发上限一的 CPU 案例。完全驻留、首次恢复后保留、每轮恢复三种策略分别发生 0、2、6 次搬运，第二条请求分别在 18.017037、18.071316、18.179871 ms 开始。首条请求承担的额外存储等待传到了下一条请求的排队时间。案例的运行记录标明 A800 启动耗时缺少校准，绝对时间只用于复核该情景。TP2 另有独立、共享与非对称链路的归档结果。直接供给或联合供给如要进入原生 attention，仍需按操作数改写访问来源并扣除已经替代的本地读。[运行记录](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/qwen-cap1/run.json) · [驻留](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/qwen-cap1/trace.json) · [首次恢复](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/qwen-hbf-once/trace.json) · [每轮恢复](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/qwen-hbf-each/trace.json) · [TP2 共享桥](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/sxm/rank-restore/shared.json)

### 混合注意力、条件记忆与投机怎样改变存储模型

**GLM-5.3-Flash 的状态包含按请求固定和随上下文增长的两部分。** 34 层 KDA 为每个活跃请求维护每 rank 的 FP32 循环矩阵和短卷积历史，循环矩阵占用与 `活跃请求数 × KDA 层数 × 本地头数 × 头维度²` 成正比。11 层 MLA 的潜变量随 token 数线性增长，稀疏索引采用四 token 池，单序列长为 `n` 时索引存储行数为 `⌊n/4⌋ + 2(n mod 4)`。工作量另按每个 query 的可见位置统计候选池和选中行。普通文本回放在选批后核对逻辑状态上限，超限报错，尚需将每 rank 容量纳入选批前的准入判断。[GLM 状态](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/glm_model.py#L42) · [逐 query 计数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/glm_model.py#L239) · [容量检查](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/text_replay.py#L184)

**DeepSeek-V4.1-Flash-1017 的 CSA2 将写入者与读取者分开。** 每层分别记录压缩比例、KV 来源层和选择索引的来源层。零基第 2、8、14、20 层拥有压缩 KV，其压缩比分别为 2、2、2、1，后续层可以反复读取同一份数据。每 rank 状态按 40 层滑动窗口、完成组的 288 B 压缩 KV 与 68 B 索引键、未满组的 FP32 尾部计费。长度为 129 和 3 的两条序列在 TP8 上共占每 rank 2,907,708 B，其中滑窗 2,766,720 B、压缩 KV 94,176 B、索引键 22,236 B、尾部 24,576 B。共享减少持久副本，每层读取量仍随可见行数变化。[状态计算](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L41) · [读写计数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L270) · [用例](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/tests/test_ds41_model.py#L47)

**Engram 以 token 内容确定查表位置。** 第 1、14 层从最近四个 token、映射表、乘数和各桶素数模数求行号，可导入外部记录。每层每 token 共 24 行，每次主机缺失 264 B，按桶分片。汇总模型把主机费用串加，状态图按请求、位置、层和 rank 记录查询与缺失，主机提前读取，消费层等待相关读取完成。逻辑 LRU 按 token 访问顺序维护。此次修复了探针每 rank 查询量重复计数，TP4/8 现在分别查询 6/3 个头。旧数据应标记版本并重新采集。独立的八介质模型未接入，对 NUMA、PCIe/UVA 事务、L2 命中与重叠仍需真机测量。[DeepSeek 依赖图](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/ds41_graph.py) · [查表账本](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/ds41_model.py) · [修正后的探针](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/ds41_probe.py)

**DSpark 回滚要恢复被覆盖的状态。** 验证器输入为上一枚尚未计算的已提交 token 和本轮草稿。模拟器先给滑窗、每个共享 KV 来源层的压缩组和未满组记录检查点，再暂存全部输入。接受前缀与补采样形成输出，经 EOS 或长度限制裁剪后，只保留相应数量的已计算输入，恢复旧窗口和尾部再写入保留项，并同步草稿上下文。若请求继续，额外采出的末 token 在下一轮成为待计算输入。观测器核对调度器的逻辑游标。物理块何时释放、重用和覆盖仍需逐 rank 块表与设备证据。Qwen 的独立 Nsight 入口已经支持 DRAM 读写字节与 L2 命中计数，接入 TP8 Engram 与回滚路径仍需扩展。[状态恢复](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_state.py#L77) · [验证与裁剪](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_state.py#L120) · [逻辑游标](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_observer.py#L71) · [物理计数器](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/sxm_counters.py#L16)

## 互连模型

### 从模型张量到网络操作

【源码事实】互连模型的起点是算子输出在各卡上的分布。以张量并行（TP）为例，行并行投影使各 rank 持有同一输出的部分和，后继层需要归约后的完整向量，于是产生 AllReduce。词表并行的 LM head 使各 rank 持有不同词表分片，需要完整 logits 的采样路径产生 AllGather。固定上游在工作负载图转为内核图时，根据并行维度找物理参与者，核对操作、算法、ring 顺序、链路、拓扑、后端配置散列和资源 ID。可变长的 AllGatherV、ReduceScatterV 还要核对每 rank 的行数乘行宽和 dtype 字节数是否等于分区字节。**模型和并行策略决定谁需要哪些数据，网络后端决定这些数据何时到达。** [上游参与组校验](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/kernel_lowering/lower_workload.py#L4968) · [字节与资源校验](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/kernel_lowering/lower_workload.py#L5038)

Pro 的独立互连实验将消息表示为 `Operation(kind, algorithm, ranks, payload_bytes)`，将物理参数表示为 `Fabric`。对 N 个 rank，B 表示每 rank 输入字节，点对点时表示待传数据字节。代码同时保存上游注入器的 `dataSize` 和所有发送端的逻辑发送总量。逻辑发送量决定算法所需的数据搬运，线上实际字节还受分包、封装、纠错和重传影响。[操作契约](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric.py#L25) · [链路参数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric.py#L90)

| 操作 | 注入器 dataSize | 逻辑发送总量 | 如何理解 |
|---|---:|---:|---|
| Ring AllReduce | B | 2(N−1)B | reduce-scatter 与 all-gather 各有 N−1 轮，每轮每 rank 发约 B/N |
| Ring AllGather | NB | N(N−1)B | 每 rank 将自己的 B 字节贡献给其余 N−1 个 rank，完成后各自持有 NB |
| NVLS AllGather | NB | NB | 这里仅计各 rank 向交换设备注入的贡献，下游复制由交换路径处理 |
| 均匀 AllToAll | B | (N−1)B | 每 rank 的 B 字节等分 N 份，本地保留一份。专家负载偏斜需要显式分区或流量矩阵 |
| Send/Recv、远读 | B | B、64+B | 远读先发 64 B 请求，等待远端服务，再反向返回 B 字节 |

### 四种计时口径

1. **上游原生通信预测器**把算子操作数转换为每端有效传输量。Ring AllReduce 每端约为 `2(N−1)B/N`，AllGather 为 `(N−1)B`，再除以链路带宽。支持的 vLLM 小消息 custom AllReduce 会取经验服务时间与带宽下界的较大者。特定 RoCE 场景考虑共享 NIC 的负载，矩阵流量可按最大 NIC 负载计算。上游另有按硬件配置散列绑定的 ProtoBridge 白盒后端。使用哪个口径须读取部署配置与调用记录。[原生预测](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/predictors/communication.py#L45) · [小消息实现](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/predictors/communication.py#L166) · [注册代理](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/predictors/protobridge/adapter.py#L1023)
2. **Pro 的独立延迟带宽基线**使用 `启动时间 + 轮数 × 链路延迟 + 8 × 逻辑发送总字节 / (发送端数 × lane 数 × 每 lane 的 Gb/s)`，结果为 ns。Ring AllReduce 有 `2(N−1)` 轮，tree 用 `2⌈log₂N⌉` 轮。这个基线便于单独观察固定时延和带宽的影响，原生服务图中的 `roofline` 则遵循上一项的实现选择。[阶段与启动成本](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric.py#L68) · [基线公式](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric.py#L170)
3. **协议感知白盒代理**按操作选 H200 模型族，再按线速与 lane 数缩放有效带宽，按传播延迟调整带宽时延积（BDP）。代理将启动、各轮固定费用、串行传输、重试、重读源数据和 FEC 时延相加。串行项乘以信用压力、FEC 线路膨胀和竞争三个因子。对受信用限制的路径，压力是 `max(1, 所需在途包数 / 可用信用数)`。显式拓扑可用二分带宽限制有效速率，背景流降低可用带宽。它返回单次操作的预测均值，适合扫参数。[H200 缩放参数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric.py#L143) · [信用模型](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/surrogate/theory/whitebox_surrogate_v2.py#L365) · [代理求和](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/surrogate/theory/whitebox_surrogate_v2.py#L1810)
4. **原生包级执行**由 Pro 生成配置，以 H200 LL128 为基础 profile，设置物理拓扑、虚通道信用、误码率、RS 纠错、重试策略及缓冲，启动固定版本的 ns-3 子进程。集合通信交给原生算法注入器，远读则编译为两段有依赖的传输。操作到包（OTP）层用 ACTION 发起操作、WAIT 等到达、DELAY 建模本地服务、COMPLETE 标记结束。包执行（PEX）层处理分片、路径分散、适用链路的信用检查、交换仲裁、误码和重传。包到达会回调上层解除依赖。Pro 取 `simTimeNs` 给内核计价，同时记录仿真墙钟、计数器、配置、种子与二进制散列。未完成、超时或永久丢包会标为不可用。[参数与两段远读](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/packet.py#L39) · [图节点执行](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/src/gpu-cluster/model/protocol-transaction.cc#L629) · [注入与到达](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/src/gpu-cluster/model/protocol-config-runner.cc#L181) · [交换仲裁](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/src/gpu-cluster/model/nvswitch.cc#L1064) · [结果校验](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/packet.py#L139) · [ProtoBridge 论文](https://arxiv.org/abs/2611.30191)

### 从消息完成到下一轮调度

原生服务补丁在通信内核计价时读取 `UNI3SIM_PRO_FABRIC_CONFIG`。当前 Pro 接口要求 H200、NVLink、rank 组 (0,1) 和 ring AR/AG。它保留原内核的操作数、资源绑定及依赖，只用所选后端提供的一次耗时。相同实验配置下，同类、同算法、同 rank 组、同输入字节的调用复用价格，每次调用仍占据自身的内核图区间。上游时间线等待前驱和主机提交就绪，再向资源日历申请带宽或独占区间。步完成推动虚拟时钟，到达时间落在新时钟之前的请求可以参加下一次调度。通信若落在关键路径上，会改变当前输出时刻，也可能改变后续 batch 形状。**复用独立操作的价格，会丢失相邻操作之间的包队列、信用和重试状态。** [补丁](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/patches/interconnect.patch) · [价格替换](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric_native.py#L35) · [资源日历](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/kernel_lowering/execution_timeline.py#L3688) · [到达与时钟](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/schedule/single_pool_engine.py#L223)

【CPU 可复核实例】Qwen3-4B 的两条请求各输入 4 token、输出 4 token。首步有 73 次 40,960 B/rank 的 AR，每个 decode 步有 73 次 10,240 B/rank 的 AR，每步还有一次 303,872 B/rank 的 logits AG。四步共 296 次调用、三种形状。AG 每 rank 贡献两行、每行 75,968 个 BF16 元素，完整输出为 607,744 B/rank。该 AG 在本机复跑的独立基线、代理与包级费用分别为 **26,195、27,855、26,250 ns**。归档图中，代理每次 decode AR 比包级少 52 ns，AG 多 1,605 ns。合在同一串行步是 `73 × (−52) + 1,605 = −2,191 ns`，正好解释代理与包级的 TPOT 差值。**端到端误差很小也可能源自不同消息误差抵消，单独定位 AG 需要逐调用证据。** [输入](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/interconnect/qwen-packet/workload.json) · [包级调用](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/interconnect/qwen-packet/interconnect.json) · [代理调用](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/interconnect/qwen-surrogate/interconnect.json) · [形状说明](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/TP2校准与H20迁移.md#L9)

还有两个独立入口。其一，`fabric_timeline` 用依赖和具名资源构造存储、传输与计算的场景图，同一 fabric 每次服务一个操作。归档示例中 HBF 的 8 KiB 在 5,020 ns 准备好，链路上的 P/D 交接在 6,852 ns 结束，因此冷数据等待 1,832 ns，随后传输、写 HBM、启动依赖计算。其二，设计空间搜索固定一个同到达、每步各输出一个 token 的串行通信模板，逐步扣除旧通信时间并加入各新消息价格乘调用数。取 TPOT 最低与论文 TGS 最高各前 15% 的并集交包级复核。此处论文 TGS 计输入加输出，另报仅计输出的每卡吞吐。模板保留原批成员，选中的方案需要重新跑服务图来检验分批反馈。仓内 38,880 点对应 Qwen TP2 的自建网格，规模、负载与论文的 38,232 点 CPO 案例各有定义。[资源场景](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric_timeline.py#L43) · [KV 时间线](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/interconnect/kv-timeline.json) · [模板投影](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric_search.py#L22) · [搜索与复核](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric_search.py#L163) · [结果](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/interconnect/sweep-shortlist/summary.json) · [论文实验](https://arxiv.org/html/2611.30191v1)

### 新架构需要怎样的通信模型

Pro 的 GLM 和 DeepSeek 1017 文本汇总路径先统计整个 TP 组的字节。DeepSeek 目标步将隐藏向量与索引打分归入 AR 载荷 A，将 Engram 头、WKV 输出及采样 logits 归入 AG 总载荷 G，得到 `(TP−1) × (2A+G)`。草稿另建通信量。分析计时将组字节除以 `TP × 每卡链路带宽`，与计算/HBM 的较大者、主机访存与启动时间串加。DSpark 可再用独立训练会话的阶段耗时给目标、验证、草稿和主机余量计价。新版资源图按 TP 组和发送者输入分别构造独立的 ring AR、AG。每条消息能够独立选择带宽、基线、代理或包级价格，其完成时刻约束下一子算子。算法、数据类型、输入分片和消息顺序来自逻辑映射。实际 NCCL/custom 派发、融合、路由偏斜和重叠须对比服务采样。EP1 不预计专家 AllToAll。[DeepSeek 依赖图](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/ds41_graph.py) · [Qwen4 工作量与状态](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/qwen4_model.py) · [统一资源时间线](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/state_timeline.py)

【校准与风险】TP2 钩子区分真实命中的 custom、PyNCCL 与 torch NCCL，记录 dtype、布局和内外层事件。对匹配的连续 NCCL 张量，训练时逐 rank 扣除内层耗时、加入独立微基准中位数，再取最慢 rank。若慢 rank 交替，独立中位数会掩盖同轮同步成本。另一个已复跑的选型反例是八 rank、1 MiB/rank AG，显式 ring 从 4 lane 增至 18 lane，代理给出 235,411→295,717 ns，包级给出 140,934→69,282 ns。代理的截面按两条单 lane 算，包级每条边建立多 lane，候选排序反转。优先统一物理边的容量定义，再在 H20/H100 各自采成对 rank 样本，依次验证实际派发、内层对独立基准的差、外层剩余时间和最终服务误差。上述数字用于检验软件内部一致性，两款卡的绝对延迟与候选排名仍待实测。[派发钩子](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/tp2_hooks.py#L113) · [训练替换](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/tp2_analysis.py#L71) · [截面计算](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/surrogate/theory/whitebox_surrogate_v2.py#L2291) · [物理边构图](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/src/gpu-cluster/helper/gpu-cluster-helper.cc#L1455)

## DeepSeek-1017 实例，从跨层共享到投机提交

### 一个 token 经过哪些层

Pro 固定了 DeepSeek-V4.1-Flash-1017 的文本配置和检查点版本 `08c8657`。模型含 40 层，隐藏宽度 5120。源码把 prefill 与 decode 按每个成员的绝对位置划开，并分别累计 FLOP。对同一批的权重读取，按本批访问的专家和活跃层统一计数，避免把共享权重按阶段重复相加。核对计算量时要先看输入 token 行数、进入各层的行数和最终采样行数，它们决定了三种不同的矩阵形状。[官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) · [阶段与组级计数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L439)

1. **因果编码器与解码器（CED）。** `reference` 对 prompt 的每个位置运行完整主干。`ced_bounded` 让前 20 层处理整个 prompt，第 20 层（从 0 起）的边界 KV 仍覆盖所有位置，后 20 层的完整 query、attention 和 FFN 仅处理末尾 128 个位置。后缀由整条 prompt 的长度确定，可跨 prefill chunk。常规 decode 对新位置执行完整主干。两种策略可在普通文本回放选择。DSpark 当前按 reference 计算，集群命令显式关闭 bounded replay。[层内分支](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L270) · [策略选择](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_cli.py#L133) · [集群参数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_probe.py#L65)
2. **CSA2。** 层计划逐层携带压缩比、KV 所有者和索引所有者。0、1 层仅用滑窗，2–19 层压缩比为 2，20–39 层为 1。层 2、8、14、20 产生新的压缩 KV 与 index key。层 2、8、14、20、24、28、32、36 计算新的选择，其余层沿用前一次的结果。对于第 t 个可见位置，拥有压缩比 r 的层可见 `floor(t/r)` 个完整组，最多计 512 个参与全局注意力的行，窗口另计。选择预算约束实际参与 attention 的行数，索引打分量还取决于候选范围。在高层 bounded 分支另设 2048 个候选块、每块 8 行的评分上界。这条路径保留所有者和可见行数，实际选中行的物理局部性仍需轨迹。[层计划](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L41) · [逐位置计数](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L289) · [模型说明](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/DeepSeek-1017计算与存储.md#L7)
3. **Engram 与 MoE 的数据依赖。** 层 1、14 的条件记忆查表由 token 历史决定，可以重建地址并按 rank 统计命中。主干每个 token 从 384 个路由专家中选 6 个，另有共享专家。独立 gate 函数对 logits 做 `sqrt(softplus(x))`，加校正偏置选 top-k，以原分数归一化并缩放。回放若未给出逐层 expert ID，就按请求 ID、位置、层和 seed 生成确定性合成路由。FLOP 依赖分派次数，权重字节依赖本批每层触达的不同专家数。普通路径支持导入观测路由，DSpark 当前计价仍使用合成路由。mHC 残差混合另列算量与权重，融合 kernel 的执行效率待测。[gate 与替代路由](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L168) · [算量与流量](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L324) · [观测输入绑定](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_cli.py#L154) · [DSpark 实际调用](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_replay.py#L420)

### CPU 机制实验，减少解码器行数能节省多少时间

基线审计使用汇总路径做了一组单因素实验。TP8、单请求、一次处理整个 prompt、主机 Engram、无设备行缓存、合成确定性路由、默认速率。输入 ID 全为 1，以控制 token 历史。仅切换 prefill 策略，表中箭头均从 reference 指向 ced_bounded。“层与 token 的配对数”统计每个位置进入每个解码器层的完整计算一次，“压缩行写入”仅统计 owner 完整发布的行。估时来自前述速率公式。[实验入口](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py#L408) · [估时公式](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/text_replay.py#L151)

| prompt 长度 | 解码器层与 token 的配对数 | 压缩行写入 | 整组算量（万亿 FLOP） | 情景步时（ms） |
|---:|---:|---:|---:|---:|
| 128 | 2,560 → 2,560 | 320 → 320 | 4.958 → 4.958 | 35.485 → 35.485 |
| 512 | 10,240 → 2,560 | 1,280 → 1,280 | 20.337 → 12.879 | 48.617 → 42.488 |
| 2048 | 40,960 → 2,560 | 5,120 → 5,120 | 83.821 → 45.200 | 138.550 → 75.865 |

**512 token 的算量下降 36.7%，情景步时只下降 12.6%。** 这时计算项从 25.421 降到 16.098 ms，但更长的 HBM 项从 40.348 仅降到 36.998 ms。原因可以追到读权重的规则，触达的层与专家组合仍有 15,351 → 14,338 个。节点主机读取项两边都是 0.203 ms，因为 Engram 层都在编码器侧。到 2048 token 时，默认速率下的计算项高于 HBM 项，算量节约更直接地反映在步时上。**压缩行写入保持相同，说明减少 query 与减少持久状态是两个独立问题。** 这个实验验证公式和实现的响应，瓶颈切换点会随设备、实际路由和 kernel 改变。单批步时还需经过排队与交付才能转成客户端 TTFT。

### DSpark 怎样处理草稿、验证、回滚与计时

每次 prefill 完成后产生第一枚输出 token。它已被采样，下一次前向才会计算其 KV。设它为 `u`，草稿有 `k` 枚，验证输入就是 `[u,d₁,…,dₖ]`。若接受前 a 枚草稿，原始输出为前 a 枚加一个修正或奖励 token。EOS 与输出预算会进一步截断。状态机先暂写窗口与压缩 owner 的行，保存长度和不完整组，再回退至最终保留的输入前缀。草稿上下文由目标隐藏状态派生，丢弃试探位置。**回滚的是已试算输入的位置，最终新采样的 token 仍等待下一轮计算。**[状态推进](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_state.py#L122) · [回滚实现](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_state.py#L77)

例如目标已计算 100 个位置、另有一枚待计算 token，给出五枚候选，接受前两枚且没有停止截断。目标试算 6 行，临时位置达到 106，最终输出两枚接受 token 和一枚修正 token。持久输入仅增加 3 行，游标回到 103，保留的输入是 u 和前两枚候选。一次发送三枚 token 可以共享同一收包时间。单独的验证器能用给定的目标/草稿概率和随机数验证接受逻辑，也有 greedy 版本。整模自由回放沿用轨迹中的每请求验证结果，以 `1+k` 预留输入预算并重新组批。改变草稿深度、温度、参数或模型后，需重新获得候选与接受分布。[概率验证器](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_verifier.py#L67) · [预算调度](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_replay.py#L269)

**解析模式**将目标步与草稿步分别估时，计入草稿上下文投影、并行块 attention、MoE、输出头及 Markov 头，再串行相加。**阶段拟合模式**在每 rank 采 target、verify、draft 的 CUDA Event 区间，选三段合计最长的 rank，调度墙钟扣除该合计后的非负余量列作主机余量。训练会话按形状取各段中位数，未命中时按同阶段族的工作量比例缩放。这里的 verify 计时包围采样调用，目标网络对候选的前向在 target 中。host 余量还含调度、同步及采集开销，不能直接解释为 KV 回滚时间。当前耗时以同步 eager 调用为边界，逐步同步和记录会扰动执行，需以无钩子客户端会话复核。[草稿成本](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_replay.py#L87) · [计时边界](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/phasecal_timing.py#L135) · [rank 汇总](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_timeline.py#L132) · [阶段拟合](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_diagnosis.py#L43)

**吞吐与尾延迟可以反向变化。** 吞吐看所有请求的输出量除以总窗口。请求 i 的 TPOT 看自身首末 token 的间隔除以其输出数减一。更少的目标轮次可以缩短总窗口，某条短请求却可能等待更长的验证批，或者首 token 更早到达而末 token 提前较少。P90 还可能由不同请求贡献。在原有 3 请求、14 个输出 token 的 CPU 轨迹中，自由调度开启 DSpark 后吞吐从 499.06 到 528.05 tok/s，P90 TPOT 从 3.619 到 4.704 ms。应检查逐请求区间与 P90 插值贡献者，再看阶段分解。此处是轨迹内的机制例，Hopper 的方向仍待测。[反例与逐请求数据](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/evidence/phasecal/original-tp8.json) · [分位数贡献](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_diagnosis.py#L96)

## 模型架构演进与适配

**Uni3Sim-pro 已经针对具体模型改写了计算与状态逻辑，例如 DeepSeek 的跨层 KV 归属、GLM 的循环状态，以及 DSpark 每轮的草稿和提交。新架构能复用多少，需要逐层核对。** 以 2026-12-05 为截点，本文将 Qwen4 具体化为开源 Qwen4-35B-A3B，按 MiniMax 官方名称讨论 M4，将 Kimi K3.1 具体化为 Kimi K3.1 Pro。以下讨论文本推理。视觉编码、图像 token 和多模态路由各有独立成本，须单列验证。[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README.md) · [MiniMax 官方仓库](https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/README.md) · [Moonshot 官方模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md)

| 模型与一手材料 | 仓库里的可执行证据 | 当前可回答的问题 |
|---|---|---|
| DeepSeek-V4.1-Flash-1017，官方配置与参考推理源码，revision `08c8657f` | Pro 内置配置与官方文件逐字节相同。普通文本和 DSpark 各有回放入口。 | 能按给定到达与草稿结果分析工作量、逻辑状态、提交时间和调度分歧。H20/H100 上各阶段耗时仍待独立测量。[官方推理实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py) · [Pro 普通文本](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_cli.py#L133) · [Pro DSpark](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_replay.py#L531) |
| Qwen4-35B-A3B，官方配置 `849378c8`，vLLM 有执行路径 | 固定上游加载器仍拒绝 `qwen4_moe`，Pro 新增独立文本入口，MTP 关闭 | 可核对 GDN、QSA、n-gram、MoE 的逻辑工作量与状态，并执行固定和自由回放。H20/H100 留出会话待测。[官方配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) · [vLLM 注册](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/model_executor/models/registry.py#L652) · [Qwen4 入口](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/qwen4_cli.py) |
| MiniMax M4，官方技术报告，仓库提交 `d9eb072e` | 官方仓库快照含报告与图件，README 说明权重将发布。Pro 有 SSD 事务和通信时间线，尚缺 MSA2/MFlashKV 执行路径。 | 可复现技术报告描述的机制与条件，设计给定访问轨迹的实验。完整 checkpoint、真实访问局部性与实机性能应分别取证。[技术报告](https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/docs/MiniMax_M4_Technical_Report.pdf) · [发布状态](https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/README.md#L17) |
| Kimi K3.1 Pro，官方配置 `80aff651`，vLLM 有 K3.1 注册 | 固定上游已有 Kimi K3 算子与缓存分配。上游加载官方 K3 配置返回 `kimi_linear, 93`，加载 K3.1 Pro 得到 `unsupported nested text model container: 'kimi_k31'`。 | 可以继承 KDA、Attention Residuals 与部分 MoE 工作图。24 层 Gated DSA 需单独建立稀疏索引、选取、访存和输出门控的时间线。[官方配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) · [上游 K3 工作图](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/workload/kimi_k3.py) · [vLLM 分派](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/kimi_k3/nvidia/model.py#L818) |

【已证实事实】表中的加载结果来自 CPU 上对官方配置调用固定上游 `load_model_config`。同一加载器也拒绝 `deepseek_v41`，而 Pro 的独立模型入口可以运行 1017。由此可知，判断支持程度至少要查四个环节，依次是配置能否解析、能否生成正确的工作量与状态、能否进入逐请求调度、价格能否在目标卡与留出轨迹上验证。外部 vLLM 的注册情况说明有可参照的执行实现。本文引用的 vLLM 架构源码固定在 `0905896b`，Pro 的 DSpark 采集脚本固定在 v0.34.0。两者需要分别记录版本。[加载器](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/workload/model_config.py#L890) · [DeepSeek 独立入口](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_model.py) · [采集运行时检查](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/ds41_probe.py#L564)

**已有模型的原生入口也有部署范围。** 上游 vLLM 0.30 的 DeepSeek V4 同步文本入口面向 H200 的 Flash TP4、Pro TP8，具备 V4 的压缩与索引逻辑。1017 的新层计划和主机 Engram 由 Pro 专门实现。上游 Kimi K3 的完整请求示例覆盖 H200 的 TP1/PP1 数学测试和 PP16，前者采用测试容量假设。其 TP16 路径以权重与混合缓存容量核算为主。继承 K3 的层图之后，仍要验证 K3.1 Pro 在目标并行布局下的分片、装载和通信。[V4 原生范围](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/serving_system.md#L104) · [K3 原生范围](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/serving_system.md#L108)

### Qwen4 如何模拟循环状态、分块索引与主机 n-gram 嵌入

【已证实事实】35B-A3B 的 40 层由十组“3 层 Gated DeltaNet + 1 层 Qwen Sparse Attention”组成，均接 MoE，每 token 激活 256 个路由专家中的 8 个和 1 个共享专家。官方把 20B 的 n-gram 嵌入和 2B 的 MTP 单独列在主干 35B 参数之外。第 2 层使用二元和三元历史。门控残差有 4 条分支、瓶颈秩 256。配置名为 `full_attention` 的位置，vLLM 会进一步依据索引配置派发 QSA。若只看层型字符串，十层稀疏注意力会被误计成稠密注意力。[模型结构](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README.md) · [固定配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) · [运行时分派](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/nvidia/model.py#L306)

GDN 的状态更新随当前 token 推进，prefill 的分块扫描和 decode 的递推需分别定价。按 32 个 value head、128×128 的 FP32 状态矩阵计算，30 层每请求合计 **60 MiB**，此数只覆盖未分片的循环矩阵。短卷积、前缀检查点和临时工作区要另计。QSA 按 4 个历史 token 构成的块打分，在至多 512 个完整块与当前未满块上做主注意力。扫描的候选数随上下文增长，选中的主注意力规模趋于有界，必须分别计价。以 BF16 保存 10 层、每层 2 个 KV head、维度 256 的 K 与 V 时，逻辑主缓存每 token 为 20 KiB，1,048,576 token 即 **20 GiB**，尚需加索引等开销。vLLM 的 TP 路径每 rank 至少保留一个 KV head，TP 超过 2 后存在复制，不能简单把这 20 GiB 除以 TP。实际 NVFP4 存储还涉及 scale、对齐和解包。[配置维度](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) · [QSA 分片](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/nvidia/qsa.py#L769) · [vLLM 技术说明](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md)

【新版实现】`qwen4` 校验固定版本与纯文本约束，拒绝 MTP 和多模态输入。各个 GDN 层跨 chunk 读写 FP32 矩阵与卷积状态，按与递推等价的工作量计费，未模拟真实矩阵数值和各类融合 kernel。QSA 将每四个位置的完整索引块、开放尾部与 KV 分别计数。矩阵乘、块选择与稀疏注意力使用各自的工作量，选择只保留基数。n-gram 依据固定检查点哈希缓冲计算逻辑地址，记录 TP 词表分片归属。主机放置时提前读取，在消费层等待后归约。MoE 可用外部专家记录，缺省采用确定性合成路由。当前通过的是 TP4/8 的 CPU 结构测试，真实稀疏算子、主机命中率、融合边界和有效价格待测。[Qwen4 工作量与状态](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/qwen4_model.py) · [Qwen4 入口](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/qwen4_cli.py) · [边界测试](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/tests/test_qwen4_model.py)

### MiniMax M4 把 SSD 读的截止时刻写进依赖图

【厂商披露】M4 总参数 2.74T，每 token 激活 66B，68 层均用 MSA2。主注意力的 128 个查询头共享一个 256 维 KV 向量，V 取其中 192 个非旋转维度。索引压缩 4 倍，选中 128 个 16-token 块。8 位 KV 的一个块恰为 4 KiB。这里的共享发生在头和 K/V 表示之间。跨层发生的是索引提前计算。第 n 层使用自己的索引参数，取第 n−2 层的中间状态计算选块，前两层使用本层输入。MFlashKV 在 HBM 保留索引、固定的起始与局部块及热历史，完整历史可置于本地或远端 SSD。报告还给出 attention 与 FFN 分离部署，文本 token 在 384 个路由专家中选择 4 个。[官方报告 §§2.1、3.1、3.3，页 5–7、14、20–23](https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/docs/MiniMax_M4_Technical_Report.pdf) · [厂商架构说明](https://www.minimax.io/blog/m4)

【推导与适配建议】128 个互异的 4 KiB 选中块合计 **512 KiB/层**，表示所选内容的逻辑大小。SSD 实读量取决于常驻块、缓存命中与跨查询去重。执行计划应保护 HBM 槽位直到最后一次消费。先用给定块 ID 建立“索引完成 → 去重及命中判定 → 预留槽位 → 提交 I/O → 页面就绪 → 目标层消费”依赖。目标层暴露的等待为 `max(0, 最晚必需页就绪时间 − 目标层其余依赖就绪时间)`。独立模拟 SSD 排队、PCIe 或远端链路。并发请求共享实际队列与带宽。测试首两层启动、重复选块、热/冷切换和单页迟到，比较无预取与两层预取的 P99 暴露等待。针对分离 FFN 再加入 dispatch、专家执行和 combine。当前 Pro 的冷前缀升迁与单资源时间线可作基线，尚需按层触发异步页面请求。厂商的重叠结果对应其特定部署，Hopper 上需测分布。[官方时序图 11](https://github.com/MiniMax-AI/MiniMax-M4/blob/d9eb072eccf724f68ad96c53d0a57cd887d4843c/docs/MiniMax_M4_Technical_Report.pdf#page=21) · [Pro 冷恢复](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/integration.py#L33) · [资源时间线](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/fabric_timeline.py)

### Kimi K3.1 Pro 可从 K3 派生，需替换 24 层注意力

【已证实事实】官方公布 93 层，由 69 层 KDA 和 24 层 Gated DSA 组成。与 K3 比较，配置新增 `dsa_config`，按第一层为 1 计，层号为 4、8、…、92 和 93。索引有 32 个头，维度 128，top-k 为 2,048。模型保留块级 Attention Residuals，MoE 每 token 选 896 个专家中的 16 个，另有 2 个共享专家。vLLM 在模型构造时逐层判断是否派发 DSA。固定上游的 K3 专属工作图已有循环状态、多种 prefill 形态、残差与 MoE，现有的 Gated MLA 路径缺这 24 层的索引扫描与稀疏 gather。[官方参数](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md) · [K3.1 层号](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) · [K3 配置](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json) · [固定上游工作图](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/workload/kimi_k3.py) · [vLLM 分派](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/kimi_k3/nvidia/model.py#L818)

【适配建议】保留 69 层 KDA 和残差状态，给 DSA 建立索引写入、全可见历史打分、top-k、latent KV 收集和门控输出。长度超过 2,048 后，主注意力能限制选行数，索引扫描与历史存储继续增长。若启用 decode context parallel，还要记录各 rank 局部 top-k 及全局合并。首先在长度 2,047/2,048/2,049、分块边界和层 92/93 上核对选行与状态，再分别拟合 KDA、索引和稀疏主注意力。[vLLM 索引与跨 rank 合并](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/kimi_k3/nvidia/dsa.py#L241) · [门控输出](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/kimi_k3/nvidia/dsa.py#L765)

**容量会限制整模实验。** 逐项汇总官方 K3.1 Pro revision 的 96 个 safetensors 分片，得到 **1,561,293,160,568 B**，约 1.42 TiB。即使按 8×141 GiB 估计节点 HBM 原始上界，也低于这份磁盘权重体积，运行时还要为状态和工作区留空间。磁盘体积只作量级筛查，各 rank 驻留量以实际装载布局为准。建议先在 H20/H100 上验证算子及子图，整模另行评估多节点、权重卸载或更紧凑的权重格式。[官方文件大小清单](https://huggingface.co/api/models/moonshotai/Kimi-K3.1-Pro/revision/80aff651e9b2d2f5b9f70f92a0a7a77054418e16?blobs=true)

四个模型都涉及稀疏访问，计量单位各不相同。DeepSeek 要数跨层共享的压缩行，Qwen 要数四 token 的索引块与独立的循环状态，MiniMax 要数按截止时刻完成的 4 KiB 页面，Kimi 要数逐层选择的 latent token 行。**适配接口应显式携带粒度、生产层、消费层、分片与副本数、读写时刻和有效期。** 验证先对齐工作和状态，再对齐阶段时间，最后才比较端到端分位数与 SLO。这样可同时识别结构错误、设备定价误差和调度差异。

## 让新模型进入同一条服务时间线

【新版实现】在 `step_work` 和 `work_duration` 之间加入了可选的图构建回调。旧汇总路径继续支持原结果。启用新路径时，每个调度分支建一份 `StateTimeline`，批内组织计算、访存和消息，取最晚完成节点的时刻推进引擎。相邻批次排空后衔接。能力范围如下。[统一资源时间线](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/state_timeline.py) · [批次计价接口](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/text_replay.py)

### 一条依赖如何改变请求完成时刻

1. 状态身份由请求、名称、生产层和 rank 定义，rank 为 −1 表示 TP 组共享的逻辑版本。读必须匹配最近发布的版本，写必须严格前进。引擎自动建立读后写、写后读与连续写的依赖。跨批保留生产事件 ID，请求完成时回收状态，同批读者完成才能覆盖旧版本。汇总 FLOPs、HBM 字节、主机字节和 TP 发送字节与批账本核对后才提交。[统一资源时间线](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/state_timeline.py)
2. DeepSeek 的压缩行版号按已完成组数增长。第 2 层连续处理 2、1、1 个位置时，先发布版本 1，第二批只留下半组，第 3 层仍读取第一批发布的版本 1。第三批读回半组并发布版本 2。选择索引另以查询区间为版本，因此第二批能用旧 KV 和新选择。第 20 层发布的候选块约束后续重新评分层。[DeepSeek 依赖图](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/ds41_graph.py) · [跨批测试](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/tests/test_ds41_graph.py)
3. GPU 节点取计算和 HBM 估时的较大值，主机节点取全节点缺失字节除以共享带宽。每种资源一次执行一个节点，主机与 GPU 可并行。每条通信按输入分片字节独立估时，`--message-model` 可选择互连后端。旧消息队列、rank 间抖动、SM 与 DMA 争用尚未纳入。回放保存每个节点的开始、结束、前驱与资源顺序，能够区分资源总忙时和决定批次完成的关键路径时间。[统一资源时间线](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/state_timeline.py)
4. 服务调度使用同一份请求、token 与到达时刻。固定分支保留给定的批次，自由分支依当前虚拟时钟重新接纳请求。第一项组批差异说明两个时间线从何处开始分叉。比较真实误差还要提供独立会话，并核对两条路径的输出 token 是否一致。[批次计价接口](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/uni3sim_pro/text_replay.py)

### 同一条 CPU 轨迹能说明什么

下表使用三个合成请求、17 个输入和 8 个输出 token，TP8，主机表，无投机。每 rank 算力 100 TFLOP/s、HBM 1000 GB/s、互连 100 GB/s，整机主机通道 32 GB/s，每批启动 1 µs。按 InferenceX 口径在虚拟引擎端点计算。两个模型共用数值 ID 和长度以控制形状，未做跨词表语义对齐。参数和专家路由均未在设备上校准。[TP8 归档](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/evidence/state-timeline/tp8/summary.json)

| 模型 | 调度 | 批次数 | 消息数 | P90 TTFT，ms | P90 TPOT，ms | 输出 tok/s |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek-1017 | 固定 | 6 | 563 | 16.878 | 7.504 | 339.22 |
| DeepSeek-1017 | 自由 | 4 | 376 | 12.808 | 5.513 | 408.56 |
| Qwen4-35B-A3B | 固定 | 6 | 497 | 8.926 | 4.162 | 612.07 |
| Qwen4-35B-A3B | 自由 | 4 | 332 | 6.219 | 2.871 | 776.22 |

自由分支减少了两批，消息数也下降。结果反映这组到达和预算下的批次变化，仅能说明新增接口能够把结构差异传到服务时钟。样本不足以估计真实尾延迟，不能衡量 H20/H100 的性能或预测误差。可用下列命令分别复现，两条 smoke 入口共享请求字段和固定批计划。完整环境和输出说明见[DeepSeek 状态时间线](https://github.com/tohnee/Uni3Sim-pro/blob/v2026.12.05-state-timeline/docs/DeepSeek状态时间线.md)。

```bash
mkdir -p runs/review
python3 -m uni3sim_pro ds41 smoke --world-size 8 --resource-timeline \
  --out runs/review/ds.json
python3 -m uni3sim_pro qwen4 smoke --world-size 8 \
  --out runs/review/qwen4.json
```

### 后续扩展与验收

当前图把状态版本、层级工作量和逻辑消息放到同一时间轴。以下表格列出进一步适配物理器件与实测价格的要求。上游已有 KernelPlan、访存绑定和资源日历，可逐步映射。本轮独立介质、GPU 原生算子价格、通信的逐 rank 事件仍未共同进入两款新模型。若用实测子图总时间覆盖节点，要扣除内部已包含的搬运与消息费用，避免重复计价。

| 模块边界 | 适配器需要提供的最小信息 | 可先执行的正确性检验 |
|---|---|---|
| 层与算子 | 版本、层类型、phase、各序列 query/KV 长度、dtype、tile 或 kernel 选择、有效行数、专家分派。 | 改变 chunk 切分时检查最终语义状态相同。比较同均值不同长度、同专家覆盖不同负载、不同压缩边界的工作量。 |
| 状态与存储 | 对象种类、地址或块 ID、字节粒度、所有者、分片/复制、产生时刻、最后消费者、提交/失效时刻。 | owner 发布一次，消费者在就绪后读取。投机全拒/全收/跨页结束时核对游标和内容。记录逻辑占用、分配器保留与物理流量。 |
| 消息与资源 | 算法、参与 rank、端点字节、流、依赖、共享链路、实际派发。为预取标记消费截止时刻。 | 对每个 rank 检查字节守恒、同轮配对和时序。让一条链路或一个 rank 故意变慢，检查只有依赖它的消费者被推迟。 |
| 调度与观测 | KV/递归状态准入、未完成 token、采样和释放事件、客户端实际收到的输出分块。 | 容量只能容纳一个请求时验证排队与释放。固定批和自由批给定相同计划，定位首次分歧。核对对照与观察组同请求输出 ID。 |

### 如何区分结构、价格与调度的误差

**结构验证**先在 CPU 上用小张量或官方参考代码检查每层有效行、索引位置、专家 ID、状态形状与最小消息量。为共享、预取和投机各设计一个能证伪实现的小例子。改变未来层的访问位置，应改变它的 gather 费用。只减少 query，应保留 owner 仍需发布的压缩行。拒绝跨边界草稿，后续状态应和仅计算保留前缀的结果一致。通过后再作性能拟合，避免让校正系数吸收缺失的算子或重复流量。

**设备定价**分别在 H20 SXM 141 GB、H100 SXM 80 GB 上采同形状、同 dtype、同后端微基准。按修订后的探针重采 Engram，另复核 ring lane 的容量口径。用独立形状覆盖 prefill、decode、混批、工作集冷热和专家倾斜。按 rank 对齐 GPU 算子、HBM/L2、主机 NUMA 与 PCIe、通信实际派发及重叠区间。拿到整步误差后，还要核对分项误差的方向，防止相互抵消。对缺完整权重的模型保留条件化子图实验，对容量不足的模型先规划分布式装载。[双平台采集](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/SXM双平台校准.md) · [已复现的实现问题](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/架构存储互联代码审计-2026-12-04.md)

**服务验证**先用观测 batch 固定回放，定位价格偏差。再按相同到达计划进行自由调度，记录首个成员、宽度或释放时刻的差异。最后与无钩子客户端独立会话比较。需求相同而输出 token 已分歧时，应单列这种会话，因为后续路由和查表也可能变化。同计划的新会话检验重复性，另留未见过的到达率、长度与文本分布检验泛化。模型选择最终看联合 TTFT/TPOT 约束下的可行性误判，以及所选配置相对实测最优配置损失了多少每卡吞吐。[训练与留出](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/dspark_diagnosis.py#L343) · [选型损失](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/sxm_selection.py#L78)

**不同端点要分别评分。** 在 Pro 的 InferenceX 口径下，TTFT 从实际发起到首个 choices 回调，TPOT 为末次减首次 choices 时间再除以输出 token 数减一，仅对有效多 token 请求计算。吞吐按测试窗口计，P90 对请求分布作线性插值。MLPerf Server 的请求起点取计划发起时刻，TPOT 终点取完成回调，使用整数时间和对应分位规则。Server 的窗口终点取最后发出查询的完成时刻。Offline 采用同批到达与最大完成时延。虚拟引擎轨迹假设零交付延迟。数学计量对齐和正式基准测评各有验收流程，仓库评分标明 `official_result=false`。[逐请求评分](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/uni3sim_pro/metrics.py#L61) · [对齐原始计量代码的证据](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/设计与计量.md)

**研究顺序取决于要验证的问题。** Qwen4 已有可运行文本回放，下一步按 H20、H100 分别检查整模装载、精度与容量，再采算子和主机取数。若目标是验证跨层共享带来的成本变化，DeepSeek-1017 已有可运行对照。若目标是研究 HBM 与 SSD 的协同，MiniMax M4 的两层前瞻提供了明确的预取截止时刻，可先用给定访问序列测试。若目标是检验长上下文索引和多 rank 分区，Kimi K3.1 Pro 的 24 层 DSA 子图可以先独立验证。四条研究路径最终都要回到相同的请求级 SLO 与独立测试会话。

## 附录，复核基线审计实验

在 Pro 提交 `f6c7b0c` 的工程根目录，用 Python 3.11 按仓库说明准备固定上游。下例只调用 CPU 工作量模型，无需下载模型权重。打印各策略的解码器层与 token 配对数、owner 写入行数、不同层与专家组合数、FLOP、总纳秒和分项纳秒。可以替换 prompt 长度或内容，观察状态与费用如何变化。[准备环境](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/README.md) · [固定配置](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/config/deepseek-v4.1-flash-1017.json)

```bash
python3.11 scripts/bootstrap.py
.venv/bin/python - <<'PY'
from uni3sim_pro.ds41_model import step_work
from uni3sim_pro.ds41_cli import RATES
from uni3sim_pro.text_replay import work_duration

for n in (128, 512, 2048):
    requests = {"a": {"prompt_ids": [1] * n, "output_ids": [2, 3]}}
    batch = [dict(id="a", before=0, scheduled=n, phase="prefill", generated=1)]
    for policy in ("reference", "ced_bounded"):
        w = step_work(batch, 8, requests=requests, prefill_policy=policy)
        ns, parts = work_duration(w, 8, RATES)
        print(n, policy, w["phase"]["decoder_layer_tokens"],
              w["csa2"]["owner_rows_written"],
              w["routing"]["distinct_layer_experts"],
              sum(w["flops_by_op"].values()), ns, parts)
PY
```

下面复核 DSpark 的四种组合。基线审计在全新解压的发布包中运行了本附录两段命令，六行 CED 结果可重复，DSpark 的 TP8 输出与归档逐字节一致。输出写进新的临时目录，`cmp` 对照仓内的确定性 TP8 结果。原生 Qwen、存储与包级互连的命令及构建条件分别列在相应手册。基线审计在预先构建原生包级后端的环境完成全量回归，268 项测试耗时 145.081 秒。[DSpark 输入与输出](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/DSpark四组回放.md) · [原生 Qwen](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/验证结果.md) · [存储实验](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/存储模型.md) · [包级互连](https://github.com/tohnee/Uni3Sim-pro/blob/f6c7b0c276a97fa2fe2ef932be7fd7727c3cc14c/docs/互连实现与系统评估.md)

```bash
audit_out=$(mktemp -d)
.venv/bin/python -m uni3sim_pro dspark replay --world-size 8 \
  --trace evidence/dspark/arrivals-and-rounds.json \
  --budget 16 --cap 4 --engram-placement host --out "$audit_out/tp8.json"
cmp "$audit_out/tp8.json" evidence/dspark/tp8.json
```
