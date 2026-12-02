# Uni³Sim 如何做 LLM 推理服务的软硬件模拟（校订版）

> 校订日期为 2026-12-01。沿用原稿的 18 节结构与主要源码解读，直接修订统计口径、框架边界、P/D 端点、后续论文及可运行性证据。配套的[系统评估与研究方案](Uni3Sim-评估与研究方案.md)给出基准数据、可证伪假设、实验预算与验收方法。

## 核心结论

**Uni³Sim 的本质，是把真实推理框架的控制语义、不执行数值计算的模型执行图、白盒硬件性能模型，以及资源约束的离散虚拟时间线闭合成一个系统。**真实或适配后的 Scheduler 决定“这一刻哪些请求、多少 token、以什么 phase 执行”；Virtual forward 与 lowering 决定“这一步由哪些逻辑算子、通信和 KV 迁移构成”；Kernel／ProtoBridge／内存模型回答“每次调用需要多久、占用哪些资源”；ExecutionTimeline 再把完成时间、token、KV 和队列状态反馈给 Scheduler。由此得到的 TTFT、TPOT、吞吐和 SLO goodput，不是固定 batch 表的简单求和，而是调度与硬件执行相互影响后的结果（[Serving 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[单池时钟](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/single_pool_engine.py)）。

它既不是返回模拟文本的“mock LLM 服务”，也不是逐指令、逐周期的 GPU RTL／ISA 仿真器。项目不加载模型权重、不执行数值张量、不生成真实 token，而是使用请求长度、shape、dtype、layout、storage alias、KV 几何、路由和 rank placement 等元数据重建执行语义；其硬件层也不是只有 `max(FLOPs/算力, Bytes/带宽)`，而是进一步描述 launch、worker、tail wave、cache transaction、请求率、源端并发槽位、流水线、互连相位和共享资源争用（[Serving 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[Kernel 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

![Uni³Sim 总架构：控制平面、执行图、硬件性能平面与反馈时间线](原始附件/uni3sim-report-assets/01_uni3sim_architecture.png)

图 1 是概念架构。`conformance` 是合成控制器。原生调度语义、可用 launch、物理时延精度须沿每一层分别验证。

## 研究范围与证据口径

原稿以 2026-11-24 的 `52ffdb18aef705b03e27534ddd999312a9ec5ca2` 为源码基线。本次于 2026-12-01（北京时间）查到的上游 `main` 为 `ec4c797f3009f918b21df66555118e39430b8e46`。相隔一个提交，差异限于 README 新增通信论文引用，ProtoBridge 的 gitlink 仍为 `408d4703a86535dc6d2242a88fa64036b6ea92bd`。原有固定源码链接仍适用于对应代码。三组配图的 PNG 和 SVG 已分别核读。 [两版本差异](https://github.com/thu-nics/uni3sim/compare/52ffdb18aef705b03e27534ddd999312a9ec5ca2...ec4c797f3009f918b21df66555118e39430b8e46)

【已证实事实】本次核读论文全文，并在 macOS/arm64 运行了上游合成样例的内层 Serving CLI，核对了修改一个调度参数后的对照结果。真机精度取自作者实验和两个基准的公开实测，本次独立运行仅覆盖 CPU 控制流。实现、结构验证、机制微基准、端到端硬件验证各有适用域。 [实验摘要](基准证据/CPU控制流实验.json) · [系统评估与研究方案](Uni3Sim-评估与研究方案.md)

## 1. 项目定位：统一的是建模合同，不是强行统一所有硬件细节

官方将 Uni³Sim 概括为通过结合框架执行模型与计算、内存、互连的解析模型来预测 LLM 推理延迟和吞吐。官网进一步把研究分成 ArchPrism、ProtoBridge 和 HBFrame 三个方向：ArchPrism 连接算子、硬件资源与推理服务；ProtoBridge 把通信算子、协议参数、数据包依赖和共享执行机制连起来；HBFrame 则面向新型存储设备、容量／数据调度策略和推理引擎集成（[项目 README](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/README.md)，[官方网站](https://thu-nics.github.io/uni3sim-website/zh/)）。

“统一”并不意味着 NVIDIA、MetaX 和 Ascend 被假设为同一种机器，也不意味着所有模型共享一个粗略的 layer 时间。统一的是输入与输出合同：KernelSpec 描述逻辑算子和 launch 语义，HWSpec 描述目标硬件资源与服务能力，BackendStep 描述框架调度结果，ExecutionTimeline 描述依赖和资源占用。不同硬件可以拥有不同资源拓扑、launch selector、cache 路径和通信机制，只要最终满足同一预测与时间线接口；证据不足的组合则应返回明确的限制或拒绝，而不是静默套用另一硬件的经验值（[KernelSpec](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/kernel_spec.py)，[HWSpec](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/hardware_spec.py)，[Kernel 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

| 层次 | Uni³Sim 模拟什么 | 不做什么 |
|---|---|---|
| 请求与控制平面 | 到达、准入、continuous batching、prefix、preemption、MTP、P/D 路由和 Host 调度边界（[Backend 协议](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/backend_protocol.py)） | 不从性能 trace 反推一个未知部署，不让目标 TTFT／吞吐参与生产预测（[Serving 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)） |
| 模型执行语义 | virtual forward、shape／dtype／layout、storage 生命周期、rank 与依赖、KernelPlan（[Serving 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)） | 不加载权重、不计算张量数值、不运行真实 sampler 生成文本 |
| 硬件性能平面 | 计算工作量、物理流量、cache／队列、launch、worker、互连、KV 迁移与资源争用（[Kernel 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)） | 不是逐指令／逐周期微架构仿真，不用目标生产 kernel 时长反向拟合残差 |
| 系统观测 | 虚拟时间上的 TTFT、TPOT、E2E、吞吐、SLO、资源区间和瓶颈（[指标实现](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/metrics/serving_metrics.py)） | 不把模拟器自身 CPU wall-time 当成被模拟硬件时间，不把缺失数据填成零 |

这张边界表也解释了项目的适用问题：它适合回答“同一负载下，调度流水、并行划分、硬件资源、互连协议或 KV 层次改变后，系统瓶颈如何移动”，而不是验证模型回答是否正确、数值 kernel 是否逐位一致，或替代真实设备上的最终验收。其强项是跨层因果解释，其成本是每个目标组合都需要足够的框架、模型、launch 和硬件证据；缺少这些证据时，结果可能只能是 projected、partial 或 unsupported（[Serving 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[Kernel 证据规则](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

## 2. 输入如何进入模拟：Workload、Model、Deployment 与 HWSpec

Workload 提供请求到达时刻、输入／输出长度以及运行所需的显式 runtime inputs；根据需要还可以携带 prefix、token transcript、MTP acceptance、MoE routing 或其他控制信息。文档强调这些信息来自声明 workload、replay 或明确假设，而不是从目标性能数据反推。只有长度时，某些框架路径可以执行 length-only 控制模拟；需要 token 值来判断 prefix 或框架内部状态的路径，则必须提供 value-bearing transcript，不能把未知值伪造成真实 token（[Serving 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[SGLang backend](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/backend/sglang.py)）。

Model 配置描述层数、hidden size、attention head、KV head、head dimension、MoE expert、dtype 和缓存几何等结构信息；Deployment 则描述同置或 P/D 分离、实例／pool、TP／PP／DP／EP／CP、rank 映射和调度参数。二者共同决定每个 Scheduler step 应展开成哪些 rank-local 调用、哪些 collective、哪些 KV block 与多少逻辑字节。配置目录里出现某个模型或硬件文件，只表示有声明入口；完整 serving 仍取决于该模型 forward source、目标框架版本、并行组合、kernel launch 与硬件 predictor 是否同时闭合（[模型配置目录](https://github.com/thu-nics/uni3sim/tree/52ffdb18aef705b03e27534ddd999312a9ec5ca2/configs/model)，[Serving 模型覆盖说明](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

HWSpec 是硬件机制描述而非单一“峰值算力卡”。其配置可包含 clock domains、components、resource groups、memory subsystem、scheduling、interconnect 和 features；同一 resource group 内的需求可以共享容量，组间则按控制约束组合。Launch 配置进一步固定 variant、tile、grid／block、split、worker、workspace、occupancy 和 pipeline，因此同样形状在不同 kernel 实现或硬件上不会自动得到相同需求（[HWSpec loader](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/hardware_spec.py)，[Kernel 预测顺序](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

一个最小 CPU conformance 配置可以直观地看到这些输入如何组合：示例同时指定 Qwen3-4B 模型、A800 YAML、colocated 部署、conformance backend、Roofline、analytical launch、paged KV、调度深度、batch／KV 上限和 workload 文件。其 support marker 仍是 analytical launch 的受限路径，官方明确说它验证的是 scheduling、lowering、prediction 和 reporting 的执行链路，而不是 A800 硬件精度；这一点是阅读任何示例输出时都应保留的边界（[CPU conformance 配置](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/configs/evaluation/experiments/cpu_qwen3_conformance_example.json)，[Serving 快速开始说明](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

【补充】上游已包含 AgentX 语料解析和闭环会话控制，块级 hash 保留 prefix 关系。`replay_subagents` 默认关闭，CLI 显式开启后可并发发出子会话、按会话内间隔推进、在最后子会话结束后恢复父链。文件头描述主链默认行为，可执行分支还覆盖可选 fan-out。官方 AgentX 区分 join 与独立辅助请求，并有 primer、逐 lane warmup 和一小时计分协议，仍需逐事件对照。 [控制器](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/request_gen/agentx_sessions.py#L551-L640) · [语料转换](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/dataset_pipeline/serving_dataset/agentx_corpus.py) · [AgentX 方法](https://inferencex.semianalysis.com/infx/agentx/methodology)

## 3. 软件控制平面：真实 Scheduler 与统一 BackendStep

控制平面的中心抽象是 `SchedulerBackend`。`BackendConfig` 固定 pool、role、batch token／request 上限、KV block 数量与几何、每 token KV 字节和 scheduler pipeline depth；协议则统一为 `add_request`、`plan_step`、`complete_step`、`has_work` 和 `close`。其中 `plan_step(virtual_time_s)` 在当前虚拟时间产生一个 `BackendStep`，`complete_step(step, virtual_time_s)` 在预测完成后把结果写回框架控制状态，因此硬件性能模型不需要理解每种框架的内部类，而框架也不需要读取硬件公式（[Backend 协议](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/backend_protocol.py)）。

`BackendStep` 不只是一个 batch size。其 `ScheduleStep` 包含 step id、pool、请求行、完成与抢占请求、attention KV layout；每个 `ScheduledRequest` 记录 prefill／decode phase、input／output／computed／recomputed tokens、prefix replay／hit、MTP 提议／验证／接受和 DP rank。BackendStep 还可携带 KV cache events、generated tokens、scheduler plan CPU 时间、engine submit／wake Host 时间、embedding ids 和模型 source inputs。大量一致性检查确保 scheduled token、prefix、MTP 和 finished／preempted 状态不会彼此矛盾（[ScheduleStep 定义](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/schedule_step.py)）。

| 接口／数据 | 在闭环中的职责 | 为什么重要 |
|---|---|---|
| `add_request` | 在请求到达时把 RequestSpec 注入对应 pool（[协议](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/backend_protocol.py)） | 未到达的请求不能提前占用 batch 或 KV |
| `plan_step` | 让 Scheduler 在当前虚拟时间决定下一批工作 | 组批取决于之前预测的完成事件，而非固定离线 batch |
| `complete_step` | 写回 token、完成、preemption、KV 等状态 | 形成“硬件时间 → 软件决策”的反馈边 |
| `scheduler_plan_cpu_s` 等 | 描述 Host plan、submit、wake、output release | 使 CPU 准备与 Device 执行能够重叠或暴露空档 |
| `kv_cache_events` | 描述 HIT／MISS／ALLOCATE／RELEASE／LOAD／EVICT／STORE | 让逻辑缓存状态与物理传输时间分开但又保持因果一致 |

vLLM 路径是“框架无关 facade + 受保护的真实 Scheduler 控制平面”。默认 `from_model` 可创建独立 Scheduler 进程，在 CPU 环境运行并设置 device guard，防止 Scheduler 访问 accelerator；0.30 路径则绑定真实上游 Scheduler／AsyncScheduler，并检查 source identity、模型 config hash、CPU device、dtype、KV 几何和并行／MTP 支持范围。这里运行的是 vLLM 的调度语义，不是完整 vLLM worker、模型 runner 和 sampler；模型反馈仍是显式 length-only simulation（[vLLM backend](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/backend/vllm.py)）。

SGLang 有两条需要分别注明身份的入口。`SGLangBackend.from_scheduler` 包装已初始化的空闲 Scheduler，复用组批与缓存控制并短接模型执行。这个入口对 overlap scheduling 和 native disaggregation 有明确限制。`sglang_native.py` 另有带版本假设的适配。长度驱动、具有 token 值的 transcript、EAGLE 接受长度也有各自合同。复现实验应记录实际入口、版本和启动选项，再核对 batch 与 cache 事件。 [SGLang facade](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/backend/sglang.py) · [native 适配](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/backend/sglang_native.py)

Prefix cache 的建模也有明确语义：有效 prefix hit 按完整 KV block 对齐，并保留最后 prompt token 的重算以产生 logits。这样“声明命中率”不会直接等于少算相同比例的 prompt；实际 lowering 仍需处理 replay、重算、KV block 和首 token 产生条件。对 P/D 分离场景，路由看到的 queued tokens 也会扣除 Scheduler 认可的 prefix hit，而不是粗暴使用原始 input length（[Backend prefix 逻辑](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/backend_protocol.py)，[多池路由](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/simulation.py)）。

## 4. Virtual forward：不执行张量，怎样得到可信的算子图

Virtual forward 的关键不是“捏造一层公式”，而是尽可能保留官方／Transformers／框架 forward 的控制流和算子语义，同时替换权重初始化、权重加载和实际数值 primitive。执行过程中保留 shape、dtype、stride、storage、view、alias 和调用作用域；随后根据这些元数据推导读写依赖、调用边界和对象生命周期，再 lowering 为逻辑算子、通信与内存事件。由此得到的不是目标设备的指令 trace，而是面向性能建模的结构化执行图（[Serving virtual forward](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

这一路径使 activation memory 也能按语义而不是简单 tensor 求和来计算。文档将 activation peak 定义为同时存活的 independent storage 最大值：view／alias 不重复计数，caller 仍持有的 tensor 不能在子算子返回时提前释放；weights、persistent buffers 和 KV 则分开核算。它同时提醒，compiled release timing、异步完成和未知 library workspace 需要独立证据，所以“图结构完整”不自动意味着“真实显存峰值完整”（[Storage 生命周期](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

对 MoE 和稀疏注意力，仅知道总 token 数通常不够。MoE 的真实工作量取决于每个 expert 实际收到的 routed rows `{T_e}`，负载倾斜会改变 expert GEMM、all-to-all 和尾波；稀疏注意力则需要 indexer 选择、可见 key 集合和各 query 的实际 KV 长度。Uni³Sim 因而把 routing、acceptance、runtime lengths 和 selection source 作为显式输入或 source 语义，而不是一律用平均 tokens／expert 或完整矩形 attention 近似（[Kernel 工作量模型](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)，[模型特定 source 覆盖](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

这也揭示了 virtual forward 的维护成本：每类模型的复杂分支、quantization、graph capture、缓存布局和 sampler／provider 都可能有独立支持域。例如文档会对特定 GLM、DeepSeek、Kimi 路径逐项列出已绑定的 source、并行限制和未验证部分。阅读“支持某模型”时，正确问题不是仓库里有没有同名 JSON，而是**哪个框架版本、哪种精度、哪个并行与部署、哪些 request phase、哪种 launch／provider，以及 timing 是否已有独立证据**（[Serving 模型覆盖](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

## 5. Lowering：把一个调度步展开为计算、通信与迁移 DAG

`ServingExecutionContext.execute_step` 是模型执行与性能预测的组合点。它消费 BackendStep 和 runtime inputs，生成 workload、kernel plan、每次 invocation 的 predictions 以及 execution timeline；KV lifecycle 在正式 execute 前先 prepare，在时间线完成后再 complete。Serving 层不复制 GEMM 或 Attention 的内部定价公式，而是把统一调用交给 Kernel 层，并保留 Host segment、graph capture／replay、runtime prepare 和 source memory 等系统语义（[Serving execution](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/execution.py)，[Simulation 组合根](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/simulation.py)）。

`predict_kernel_plan` 按拓扑序遍历 plan 中的 call，为每次调用选择对应硬件并进入统一 `predict`。完全相同 KernelSpec／HWSpec 的结果可以 memoize 以降低模拟器自身运行成本，但 rank-local call 和 dependency 仍保留，因此“复用预测”不等于“删除通信参与者或依赖”。这种加速与被模拟虚拟时间是两件事：缓存让仿真更快完成，不会直接缩短被模拟 TTFT（[KernelPlan 预测](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/kernel_lowering/kernel_predict.py)，[Simulation 加速模式](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/simulation.py)）。

| KernelKind | 在 LLM serving 中的典型来源 | 主要定价输入 |
|---|---|---|
| GEMM | QKV／O projection、MLP、LM head、router | M／N／K、dtype、tile／split、typed work、物理 traffic（[KernelSpec](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/kernel_spec.py)） |
| FLASH_ATTN／EAGER_ATTN | prefill／decode attention、MLA 等 | query／KV lengths、heads、causal／visible keys、KV layout、launch |
| SPARSE_ATTN_INDEXER／SPARSE_ATTN | 稀疏索引和选中 KV attention | indexer 语义、top-k／可见集合、索引摘要与选择后流量 |
| FUSED_MOE／UNFUSED_MOE | fused expert 或分解 GEMM／activation | 每 expert routed rows、专家并行、routing、workspace |
| VECTOR／KV_CACHE | norm、activation、cache 写入及其他向量工作 | 元素数、dtype、读写、launch 与资源路径 |
| COMMUNICATION／MEMCPY | TP／PP／DP／EP collective、P2P、数据拷贝 | operation、participants、payload、algorithm、topology、link、rank |
| KV_OFFLOAD | HBM／Host 等层间 KV 传输 | block bytes、方向、源／目的 tier、PCIe／NVLink 与依赖 |

KernelSpec 文件头刻意排除 profiler truth，例如 runtime kernel name、measured duration 和 counters；生产预测所需的是逻辑与 launch 语义，而不是目标时长答案。对通信，`PhysicalTransferConfig` 则要求 algorithm、bytes、direction、link、topology、participants、operation、ring order、backend、resource id、NIC 和 traffic matrix 等信息，并执行参与者与 payload 守恒检查。这保证了 Serving 和 Kernel 之间传递的是可审计的物理工作描述，而非一个无法解释的“通信系数”（[KernelSpec 与 transfer](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/kernel_spec.py)）。

## 6. 计算定价：从逻辑工作量到有效硬件服务

Kernel 层的第一原则是把 **work demand** 与 **hardware service** 分开。单次预测先解析 shape、runtime lengths、dtype／layout，再固定 variant、tile、grid／block、split、worker、workspace 和 occupancy；之后推导 typed compute、逻辑／物理流量、并发与源端槽位，求解请求生命周期和完成率，最后组合 compute／memory／sync、worker／stage／buffer／dependency 以及 launch floor。经典 Roofline 是证据较少时的退化形式，而不是所有预测的统一上限公式（[Kernel 预测顺序](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

以 GEMM 为例，逻辑计算量可写成 `F = 2·B·M·N·K`，逻辑 tensor 读取／写入量可写成 `(BMK + BKN + BMN)·d`；但物理流量还受 tile、cache、swizzle、重复读取和 split reduction 影响。真正的时间还要考虑活跃计算单元、tail waves 和 worker makespan：如果 10 个任务分给 4 个计算单元，就不是理想化的 `10/4 = 2.5` 个波次，而是 3 个离散波次，最后一波只有一半单元活跃。由此，峰值 FLOP/s 会转化为与形状和调度相关的有效服务能力（[GEMM 模型](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)，[官方教学图解](https://thu-nics.github.io/uni3sim-website/zh/)）。

公式中的 B 是独立批维，三项使用同一字节宽度 d 且权重逐批独立。权重跨批共享、累加读取旧 C、混合精度及量化 scale 都会改变字节项。使用实测算术强度时另取对应存储层计数器的物理流量。

FlashAttention 的逻辑工作约与 `4·H_Q·d·Σ(L_Q·L_KV)` 成正比，causal 场景应按实际可见 key 数求和，而不是使用完整矩形。Decode 的最小逻辑 K／V 读取约为 `2·ΣL_KV·H_KV·d·d_t`，但真实物理流量仍要结合 paged layout、tile 和 cache 路径。MoE 则需要实际 `{T_e}`，因为平均分配会抹掉 expert 倾斜、尾波和通信不均；这些公式说明“算多少、搬多少”来自执行语义，而不是仅由模型参数量推断（[Attention 与 MoE 模型](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

Launch 也不是在所有 kernel 前固定加一段 overhead。文档给出的组合形式是 `max(T_empty, T_nonempty_min, t_dispatch + T_execution)`：空 kernel 下界、非空 kernel 最小间隔和 dispatch 后执行路径共同约束结果。对小 kernel，launch floor 可能比 FLOPs／带宽项更重要；对大 kernel，worker 关键路径、pipeline fill／drain 或 DRAM 服务可能占主导。因此把所有 launch 时间一律串行相加会高估，完全忽略又会低估短任务（[Launch 组合](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

`KernelPredictor` 提供 midlayer、roofline、oracle、pipeweave 等入口，并由注册表把 KernelKind 分派到具体 predictor。`roofline_only` 硬件会拒绝需要原生 launch／执行服务的 midlayer 预测；若某执行域不受支持，也不能静默退回旧公式，必须由对应 predictor 显式实现 analytical／roofline without launch，否则在边界报错。这种“fail loud”设计使结果的支持域可被检查，避免用户把一个看似有限的数值误认为完整验证（[KernelPredictor](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/kernel_base.py)）。

## 7. 显存与缓存：逻辑字节不等于物理事务

Uni³Sim 将 memory demand 分成几层：首先是逻辑 tensor bytes，其次是 source-issued requests，再往后是 L1／L2／DRAM 的物理事务和字节。条件 miss rate 决定请求是否进入下一级，路径延迟、排队、源端槽位、MSHR／miss queue／descriptor／credit 则决定这些请求能以多快速度完成。硬件服务不仅受 bytes/s 限制，也可能受 requests/s 限制，所以两个形状即使逻辑字节相同，只要访问粒度、stride、cache 命中或并发不同，时间就不同（[Kernel memory 模型](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

当请求服务率同时取决于在飞请求数和完成率时，模型利用 Little’s law 和固定点求解，而不是简单用总字节除以 DRAM 峰值带宽。证据不足时可以退化为 byte-only 下界，但必须保留限制说明；若缺少必要 shape／launch／硬件语义，则应拒绝，而不是补一个默认 cache miss ratio。这样一来，“物理守恒”和“证据成熟”可以同时成立：已验证 shape／rank／bytes 不代表延迟已验证，已验证某级 cache 路径也不代表所有 kernel 的 worker pipeline 都已验证（[Memory path solver](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/memory_path_solver.py)，[Kernel 证据规则](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

资源组合遵循依赖和独立性，而非统一求和或统一取最大。相互依赖的阶段串行，能够重叠的 compute／memory／communication 阶段取关键路径，共享同一资源的需求进入容量或日历约束；worker、stage、buffer 和 pipeline 的关系决定最终 makespan。到 Serving 层，ExecutionTimeline 再把不同 invocation 放到共享资源日历上，因此两个独立 kernel 在算法上可并行，并不表示它们在同一个 SM、NIC 或 fabric 上一定可以无竞争并行（[Kernel 组合模型](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)，[Serving execution](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/execution.py)）。

这一设计对 decode 尤其重要。Decode 常被概括为 memory-bound，但在小 batch、短上下文或 Host-bound 配置下，kernel launch、scheduler、输出处理和通信可能重新成为关键路径；大 batch、长上下文或 KV offload 又可能让 HBM transaction、NIC／PCIe 或 Host 队列占主导。Uni³Sim 的价值正在于不预先把“prefill 永远 compute-bound、decode 永远 HBM-bound”写死，而是让瓶颈由当前 shape、并发和资源服务共同产生（[Kernel 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)，[单池时钟](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/single_pool_engine.py)）。

## 8. 通信定价：解析后端与 ProtoBridge 二选一

通信 predictor 支持 `analytical_roofline_v1` 和 `protobridge` 两种显式后端，并在选择后分别返回结果，**不会把两者耗时相加**。解析后端按 operation 和参与者数计算网络字节：ring 类 AllReduce 常用 `2(N−1)/N × payload`，AllGather 为 `(N−1) × payload`，Send／Recv 为 payload，AllToAll 为 `(N−1)/N × payload`。对双侧 GPUDirect 路径，发送端、接收端和 fabric 的服务时间按 pipeline 取最大，而不是把同一 payload 的三段带宽时间全部串行求和；RoCE 还会考虑 NIC 共享和算法 round latency（[Communication predictor](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/predictors/communication.py)）。

这些量依赖 payload 的定义。必须区分每 rank shard、已聚合张量、单方向 NIC 字节与全网络字节，按算法及参与 rank 核对发送与接收守恒后再计算瓶颈。真实流量不均的 AllToAll 应使用目的 rank 流量矩阵。

对于 NVLink custom all-reduce 或 SGLang fused implementation，硬件配置可以提供有适用范围的独立机制服务项，并与带宽项按模型组合。这说明项目并非“完全不用查找表或实测参数”：它允许架构事实、源码／静态 lowering、独立机制微基准和非时长 launch 观察，也允许有版本、hash、payload 域和软件栈约束的机制服务表；禁止的是用**目标生产 kernel／Serving 时长**训练、回归、插值、选择阈值或修正残差（[Communication predictor](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/predictors/communication.py)，[Kernel 证据来源](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

ProtoBridge 的完整子项目是 ns-3 裸金属互连模拟器，分为 OTP 与 PEX 两层。OTP 将 collective 转成协议特定的 packet transfers、依赖和完成规则，覆盖 NCCL NVLink LL／LL128／SIMPLE、Huawei Unified Bus、MetaXLink MCCCL 等 wire format；PEX 共享 credit flow control、FEC、go-back-N／SACK、BER degradation、NVSwitch VOQ／crossbar／SHARP 等包执行机制。它没有 TCP／IP 栈，应用直接通过 NetDevice 和自定义 fabric header 收发（[ProtoBridge README](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/README.md)）。

但是，**Uni³Sim 每个 serving step 内接入的是 ProtoBridge 的 theory-derived surrogate，不是每次都完整运行 ns-3 包级仿真**。adapter 严格映射 operation、algorithm、topology、bytes semantics 和 reduction，将 AllGather 的单 rank shard 转成上游需要的 gathered tensor 大小，并选择 vendor protocol 与 startup。surrogate 再按 collective／algorithm 求相位步数、每相字节、链路传播、credit pressure 和拓扑 bisection cap；调用时 BER 为零、LLR 关闭、competing bandwidth 为零，因为端点与 fabric 的共享争用由 Uni³Sim ExecutionTimeline 统一预留，避免重复计费（[Uni³Sim ProtoBridge adapter](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/predictors/protobridge/adapter.py)，[Surrogate 公式](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/surrogate/theory/whitebox_surrogate_v2.py)）。

ProtoBridge profile 带硬件、来源、版本和配置摘要。作者在 2026-11-23 公开的通信论文报告，包级模型在 H200 NVLink4 和 C500 MetaXLink 上的平均时延误差分别为 17.8% 和 10.3%，surrogate 每个通信操作约 20.5 µs 仿真墙钟。固定子模块 README 给 H200 指明 1 KB–1 GB 的消息范围。主仓库适配器记录，A800、C500、910B 的若干协议映射仍为 development profile。将论文误差用于某一 Serving 组合，还须验证协议映射、消息分布及并发流量。 [协议论文](https://arxiv.org/abs/2611.30191) · [适配器来源说明](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/predictors/protobridge/PROVENANCE.md) · [子模块版本](https://github.com/Hazuyuki/ProtoBridge/tree/408d4703a86535dc6d2242a88fa64036b6ea92bd)

## 9. KV Cache 与分层迁移：先预留意图，后提交物理完成

KV 事件包括 HIT、MISS、ALLOCATE、RELEASE、LOAD、EVICT 和 STORE。对 LOAD／EVICT／STORE，事件必须给出不同源／目的 tier、正传输量和 ready event；`host_kv_transfer_attributes` 还会检查 HBM／Host 方向、block 对齐、bytes per token 和 scheduled request，再生成 DMA 属性。逻辑 Scheduler 可以先表达“准备加载／驱逐”的意图，但依赖该 KV 的计算必须等到物理传输完成，释放源块也要遵守相应生命周期（[KV event 定义](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/kv_cache/kv_cache_events.py)）。

`KVCacheTierManager` 管理 HBM／Host residency、容量预留、host replicas、在飞 block 和 transfer completion。一个逻辑 KV 完成事件可由多个 owner rank 的物理传输组成，开始取最早、完成取最晚；因此“多数 rank 已到”不能让整个逻辑 KV 提前就绪。当前通用 modeled Host offload 路径要求 HBM＋Host 两层、相同 block size 和 PCIe link，manager 也不声称实现生产系统完整 victim selection；其 LRU preparation API 是 modeled fixture helper（[KV tier manager](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/kv_cache/kv_cache_tier_manager.py)）。

通用 `KVOffloadPredictor` 的定价非常直接：从 transfer memory access program 得到逻辑 copy payload，然后计算 `链路固定延迟 + payload_bytes / 链路带宽`，支持 PCIe／NVLink；Roofline 入口不计固定 latency。它能回答通用层间 copy 的基本下界和资源占用，却不能被描述为 NAND page、FTL、GC、wear leveling 或 HBF 设备内部仿真。官网 HBFrame 的模块化 HBF 方向和 L1／L1E／L2 微型轨迹案例属于更宽的研究版图，主仓库这条通用 predictor 不是其完整实现（[KVOffloadPredictor](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/predictors/kv_offload.py)，[官方 HBFrame 案例](https://thu-nics.github.io/uni3sim-website/zh/)）。

这种区分对于解读 scale-up memory pool 案例同样重要。官网案例展示了 HBM、scale-up 池、Host DRAM、SSD 的容量路径，以及 KV read 与 collective 共享 fabric 的等待；其参数是当次仿真设定，且明确说明 surrogate 先扫全空间、ProtoBridge 再精化候选。它证明框架可以承载这种系统研究问题，不证明主仓库所有模型都能直接复现该案例，更不证明尚未面世的 HBF 硬件已经有实测精度（[官方 memory-pool 案例](https://thu-nics.github.io/uni3sim-website/zh/)）。

## 10. 闭环时间推进：为什么不是“固定 batch × 单步时间”

单池调度器维护 virtual time、CPU ready、Device ready、Worker ready、在飞 step、pending update 和闭环 successor。请求只有在 `arrival_time_s <= virtual_time` 时才注入 backend；`plan_step` 产生工作后，Device 执行开始取 Host 准备完成、Device／Worker 就绪和相关依赖的较晚者。执行完成后调用 `complete_step`，把 generated tokens、finished／preempted requests 和 KV 状态反馈给 Scheduler，然后再选择请求到达、CPU 边界、设备完成等下一事件中最早者（[单池调度循环](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/single_pool_engine.py)）。

![一个 Serving Step 的闭环时序](原始附件/uni3sim-report-assets/02_closed_loop_sequence.png)

图 2 描述一次反馈的因果顺序。Host 与 device 事件可以交错，MTP 一次完成可发出多个 token，PD 还要声明哪个池和哪个客户端事件使 token 可见。

Scheduler pipeline depth 为 1 时，前一批完成后再准备下一批，Host 时间更容易直接暴露在 Device 空档中；深度为 2 时，可以有两个在飞 step，后一个 step 的 Host plan／submit 有机会与前一个 Device step 重叠。代码还支持 async output release 的 self／successor 语义以及 device only、device plus launch、device plus launch plus scheduler 等 Host timing 模式，因此“CPU 是否成为瓶颈”由时间关系产生，而不是给 TTFT 添加一个固定百分比（[单池调度循环](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/single_pool_engine.py)，[官方 Host／Device 图解](https://thu-nics.github.io/uni3sim-website/zh/)）。

可以用一个概念例子理解闭环：假设初始有两个 decode 请求，Scheduler 给出 batch B1，Kernel 层预测其执行需要 8 ms，而 B2 的 Host 准备需要 3 ms。深度 2 下，B2 的准备可能与 B1 的 Device 执行重叠；若 B1 执行期间又到达一个长 prefill 请求，下一次 `plan_step` 会根据当前框架策略、batch token 上限和 KV 状态重新组批。若 B1 的预测时间改变，下一事件时刻、到达请求看到的队列、B2 的组成乃至后续 KV pressure 都可能改变，所以不能把各请求事先固定到一个 batch 表再求和（[单池调度循环](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/single_pool_engine.py)）。

Qwen3-4B 在 910B、4 req/s、128 条 ShareGPT 请求上，论文图 3 的 kernel-only 消融将均值 TTFT、TPOT 分别低估 58.8% 和 19.9%。逐项引入 graph replay、padding、Scheduler CPU 和异步深度后，作者报告该点两项误差为 1.5% 和 2.5%。该图展示一条配置的累积消融，各机制会改变后续组批，不能把相邻柱差解释成独立因果贡献。 [论文图 3](https://doi.org/10.1109/LCA.2026.3752142)

## 11. P/D 分离与多池路由：KV handoff 也进入同一时间线

`MultiSimulation` 组合多个 scheduler backend 和共享资源日历，处理 colocated、prefill-only、decode-only pool。入口路由可依据 queued tokens 等状态选择 P 实例；P 完成后，请求按真实完成顺序进入 pending handoff，而不是立刻无条件进入 D。若 D 的 KV 容量不足，P 源块继续持有，等待容量准入；选定 D 后才建立 route assignment 和传输（[MultiSimulation](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/simulation.py)）。

系统为不同 rank 的 P→D KV transfer 建立 lane，在共享日历上预留物理链路与端点，完成后再按状态机释放 P 侧持有并推进 D。首 token 在哪一次客户端回调发出取决于实际网关。按本版本终端池口径，TTFT 可包含 D 等待和首步。若生产前端已推送 P 的首 token，handoff 更可能体现在后续 token 间隔。对齐 P 产出、D 首产出、客户端首个可见 token 三个时间戳后才能比较。 [多池执行](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/simulation.py) · [端点实现](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/metrics/serving_metrics.py)

当前代码也对兼容域作了明确限制：vLLM 兼容的 P/D handoff 要求 P 恰好产生一个首 token，且不能跨 P/D 携带、验证、接受或保留 MTP draft 状态；native D 容量 backpressure 的某些路径还要求 device-only timing，因为 Host completion wakeup 尚未绑定。这些限制说明“有 P/D 代码”不等于所有 MTP、Host timing 和多池组合都已通用支持（[P/D handoff 限制](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/simulation.py)）。

官方 P/D 案例提供了一个观察资源瓶颈的正确方式：在 2 个 P 实例与 1 个 D 实例、每实例 TP8 的 24 GPU 配置中，45 秒窗口内 P 池平均 kernel busy 为 **27.3%**，D 池为 **82.7%**；P 池最忙的 0.5 秒桶却达到 **93.3%**。官网同时明确该数据包没有逐请求到达、TTFT 分布、SLO 阈值和不同 P 数量对照，因此不能据此宣布某个 P/D 配比最优；它只说明平均值会掩盖短时峰值，而尾部 SLO 需要容量余量（[官方 P/D busy 案例](https://thu-nics.github.io/uni3sim-website/zh/)）。

已核对官网原始数据文件，其窗口为虚拟 10–55 s，90 个 0.5 s 桶。仅凭 busy 桶无法得到每个请求是否同时满足两项 SLO。 [官网案例数据](https://github.com/thu-nics/uni3sim-website/blob/91c3ed45a53d2e4d23cab2de24f2814977adc187/data/prefill-slo.js)

## 12. 指标如何产生：端点、token 口径与资源区间都必须明确

`compute_serving_metrics` 处理完整 cohort，拒绝带 `observation_end_time_s` 的右删失轨迹。吞吐分母为虚拟原点到最晚客户端完成时刻，包含原点之后的初始空闲。Host 输出交付默认为零时报告 engine-visible 端点。流式稳态窗口须另行采用相应入口或适配器。输出为零时 TTFT 和 TPOT 均为空，终端池只产生一个 token 时本函数返回 TPOT=0。对跨基准实验保留这个原生列，再定义可比较样本及其分母。 [ServingMetrics](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/metrics/serving_metrics.py)

在 P/D 场景，此函数以发出最后一个 token 的池为 terminal pool，TTFT 记到该池首次产出并计入声明的 delivery，TPOT 按该池输出间隔数计算。对外部 benchmark，是否应采用这套端点取决于其 SUT/客户端何时收到 FirstTokenComplete 或流式响应。原始事件可以同时计算两套结果，并把首段跨池间隔单列。 [端点代码](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/metrics/serving_metrics.py#L125-L178)

| 指标 | 由哪些模拟事件共同决定 | 常见误读 |
|---|---|---|
| TTFT | 到达、准入、队列、prefix／pre-fill、P/D 路由、KV handoff、首个输出和 delivery | 只算 prefill kernel；忽略排队或 D 容量等待 |
| TPOT | terminal pool 连续 decode step、组批、Host overlap、KV／通信和资源争用 | 用 E2E÷全部输出，或把 P 首 token 与 D 后续输出随意混合 |
| E2E latency | 请求到达到全局最后完成及客户端输出端点 | 只看平均 kernel 时间，不看尾部队列 |
| Throughput | 完成请求／输出 token／总 token 与声明观察窗口 | 混淆 input＋output 与 output-only，或用模拟器 wall-time |
| SLO goodput | 仅统计满足 TTFT／TPOT 等阈值的合格请求或 token | 把原始吞吐全部当成有效服务能力 |
| Kernel busy | 资源执行区间的并集、窗口和多 GPU 加权 | 把 Host 等待算 Device busy，或把区间简单相加造成重叠重复计数 |

资源忙碌率同样来自时间线而不是一个静态利用率常数。单 GPU 可计算窗口内 kernel 执行区间的并集除以窗口长度，多 GPU 则以累计忙碌 GPU·s 除以分配 GPU·s；Host、通信、KV 和 Device 可以分别观察。缺失的事件应保持 unknown，不能填零后得到虚假的“空闲”或“无开销”。交互报告把各类区间放到同一模拟时间轴，使用户能够区分真正资源饱和、依赖等待、Host 空档和队列等待（[Serving 报告设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[官方指标口径](https://thu-nics.github.io/uni3sim-website/zh/)）。

Goodput 由评估层的 `slo_goodput_manifest` 计算。v1 采用 TTFT 与 TPOT 同时达标、正输出请求入组、单输出 TPOT 按 0、明示 token 口径和虚拟原点至最后完成的时长。省略 SLO 合同会报告 unavailable。运营 goodput 还需纳入拒绝、超时、失败和截止窗。 [SLO 实现](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/evaluation/serving/metrics/slo_goodput.py)

## 13. 精度证据：公开结果覆盖什么，又没有覆盖什么

【已证实事实】Yang 等在 2026 年 IEEE Computer Architecture Letters 论文中给出了以下验证。表 II 的 883 个形状案例在每个平台上评估，组成为 221 个 GEMM、334 个 Attention、176 个 MoE 和 152 个 Vector。A800、C500、910B 的 overall kernel MAPE 依次为 **7.5%、7.0%、13.0%**。表 III 的 15 个配置来自 5 模型 × 3 平台，每配置再跨 3 个 QPS 聚合。下列数值为作者的实验。 [论文表 II、III 与图 5](https://doi.org/10.1109/LCA.2026.3752142)

| 评价单元 | 结果 | 适用边界 |
|---|---|---|
| 表 II，同一套 883 个 kernel case | ArchPrism 7.5 / 7.0 / 13.0%，Roofline 48.2 / 56.7 / 47.9% | 依次为 A800 / C500 / 910B，不同算子误差不同 |
| 表 III，BF16、128 条 ShareGPT 请求的 serving | 吞吐 0.3%–5.2%，mean TTFT 0.6%–21.2%，mean TPOT 1.0%–9.4% | 每配置先跨三个 QPS 平均。Qwen3-8B TP1 在 910B 的 21.2% 是均值 TTFT 误差 |
| 图 5，DeepSeek-R1 FP8、8×H200 同置 TP、8K/1K | MTP 关 / 开的平均吞吐误差 9.4 / 2.8%，交互性误差 10.9 / 4.8% | 交互性为 1/P90(TPOT)。这是两个坐标、两组设置的四个平均误差 |
| 图 5，8 张 P 加 8 张 D，每卡按共 16 张折算 | 作者模拟了更高的总吞吐和该设置下更低的每卡吞吐 | 图例只给同置实测。该 P/D 曲线的真机验证须另做 |

原稿图 3 将不同实验的最小值至最大值并排展示，现以上表取代，保留 [原 PNG](原始附件/uni3sim-report-assets/03_validation_error_ranges.png) 与 [原 SVG](原始附件/uni3sim-report-assets/03_validation_error_ranges.svg) 以便复查。

原稿对“≤5.2%”作了审慎处理。论文全文确实报告 **0.3%–5.2%**，限定为表 III 跨三个负载点平均后的吞吐误差。4/16/64 req/s 适用于三种 TP1 模型，1/4/16 req/s 适用于 Qwen3-32B TP2 与 Qwen3-30B-A3B EP2。图 4 给 Qwen3-4B 的经验 CDF，128 条请求的最末 1% 约落在一至两个顺序统计量上，尚不足以估计跨运行的 P99 稳定性。图 2 的 LLC/HBM 流量 MAPE 分别为 1.3%–2.5% 和 4.9%–7.6%，可用作核对中间量的范式。 [论文全文](https://doi.org/10.1109/LCA.2026.3752142)

| 证据层级 | 能支持的结论 | 不能外推成什么 |
|---|---|---|
| Shape／rank／bytes 守恒 | 执行结构、参与者和逻辑流量符合声明语义 | 目标硬件时间已经准确 |
| Kernel 公开验证 | 特定硬件与 883 case 的 kernel 时间有公开 MAPE 证据 | 所有 serving 配置、排队与 SLO 都有同等级精度 |
| 15 配置 serving 验证 | 声明配置和 QPS 范围内，平均 TTFT／TPOT 有端到端证据 | 所有尾部延迟、所有框架版本和所有模型均验证 |
| ProtoBridge 通信验证 | 子项目声明的 H200 NVLink4 范围与通信协议模型 | Uni³Sim 全系统或其他互连硬件精度 |
| 官网设计案例 | 在显式假设、参数和方法下可做系统设计分析 | 真实硬件实测、普遍最优配比或主仓库一键复现能力 |
| CPU synthetic conformance | CPU 上调度、lowering、预测、报告链路可运行 | A800 或任何目标硬件的性能准确度 |

项目自身的支持语义也要求这种克制：supported 指声明域内结构合法可执行，validated 指有独立语义／物理证据，projected 指缺目标 truth，unsupported 则必须显式拒绝。一个 case 可以验证 shape／ranks／bytes 而保留 projected timing；真实 native Scheduler 控制也不自动验证 Device timing。官方建议先验证 shape／launch／worker，再验证运算与流量守恒，之后是依赖／pipeline，最后才验证时长和瓶颈（[Serving 支持等级](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[Kernel 验证顺序](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

## 14. 与 Vidur、LLMServingSim 的方法差异

Vidur 用算子 profiling、运行时间估计器和离散事件调度来评估部署。MLSys 2024 作者报告其测试域内的请求级延迟预测误差低于 9%。在自有选型实验里应让 Vidur 使用合理的 profile 预算，另计采样 GPU·h，保存失配和不支持的点。各论文摘要中的误差值涉及不同模型、硬件和负载。 [Vidur 原文](https://proceedings.mlsys.org/paper_files/paper/2024/file/b74a8de47d2b3c928360e0a011f48351-Paper-Conference.pdf)

LLMServingSim 以 iteration 粒度模拟 LLM serving，复用 decoder block 和先前 iteration 的仿真结果，并提供可插拔的 accelerator compiler-and-simulation stack，以便研究异构 NPU／PIM。其公开摘要报告真实 GPU 对照误差低于 14.7%、相对既有 accelerator simulator 加速 91.5×。与这种“连接较细粒度设备模拟器并复用计算”的路线相比，Uni³Sim 更强调白盒解析模型的速度、真实框架控制语义和计算／互连／存储的统一系统时间线（[LLMServingSim 论文信息](https://arxiv.org/abs/2408.05499)，[Uni³Sim README](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/README.md)）。

| 维度 | Uni³Sim | Vidur | LLMServingSim |
|---|---|---|---|
| Kernel／设备时间来源 | launch＋work demand＋有效硬件服务的白盒解析，另有受限机制表 | 离线 profile＋随机森林等 runtime estimator | 可插拔 accelerator compiler／simulator |
| 控制平面 | 真实 vLLM Scheduler 或 SGLang 适配，统一 BackendStep | 多种调度策略的模拟实现与离散事件 runtime | iteration 级 serving 流程 |
| 主要优势 | 跨层可解释、机制假设显式、计算／互连／KV 统一反馈 | profiling 成本与精度折中、基准和配置搜索 | 异构设备栈接入、计算复用和较细设备模拟 |
| 主要成本 | 每模型／框架／launch／硬件组合需要较多语义与机制证据 | 目标域变化通常需要 profile 与 estimator 支持 | 底层设备模拟集成和计算成本较高 |
| 更适合的问题 | 为什么瓶颈移动、机制改变如何影响闭环 serving | 大规模部署配置与 SLO／成本搜索 | 异构加速器及 NPU／PIM 设计研究 |

这些路线不是简单的“谁替代谁”。若目标是最快比较大量已有硬件上的常规部署，profile＋估计器可能更直接；若目标是新型加速器微架构或 NPU／PIM 细节，可插拔设备模拟更有吸引力；若问题是“某种 launch、cache 路径、互连协议、KV 供给与真实组批如何共同造成尾部延迟”，Uni³Sim 的白盒闭环更有针对性。选择时应比较待研究变量是否落在模型可观察、可解释的范围内，而不是只比较摘要中的一个平均误差数字（[Vidur 论文](https://arxiv.org/html/2405.05465v2)，[LLMServingSim 论文信息](https://arxiv.org/abs/2408.05499)，[Uni³Sim 官方网站](https://thu-nics.github.io/uni3sim-website/zh/)）。

补充当代对照。原表的 LLMServingSim 数据属于早期版本。2.0 已处理异构硬件、分离式执行及运行期资源交互。rLLM 是框架感知仿真的直接先例。部署决策还应对照 NVIDIA AIConfigurator 或同预算枚举，Agentic P/D 容量规划可加入 SARA 的排队模型。当前这些方法的相对精度仍需同一台架盲测。 [LLMServingSim 2.0](https://arxiv.org/abs/2602.23036) · [rLLM](https://doi.org/10.1145/3845814.3850087) · [AIConfigurator](https://github.com/ai-dynamo/aiconfigurator) · [SARA](https://arxiv.org/abs/2609.26763)

## 15. 关键源码导航：按一次请求的生命周期阅读

如果要继续深入源码，最有效的顺序不是从某个硬件 YAML 的常数开始，而是跟踪一次请求从到达到完成的状态转换。先看 `backend_protocol.py` 和 `schedule_step.py` 理解控制合同，再看 `single_pool_engine.py` 理解虚拟时间；随后进入 `execution.py` 和 `kernel_lowering/kernel_predict.py` 看执行图与预测如何连接，最后阅读具体 predictor、KV manager 和 metrics。这样能避免把框架控制、逻辑执行、硬件价格和统计报告混成一层（[Backend 协议](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/backend_protocol.py)，[单池调度](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/single_pool_engine.py)）。

| 阅读顺序 | 文件 | 重点问题 |
|---|---|---|
| 1 | `src/serving/schedule/backend_protocol.py` | Scheduler 与模拟器之间的最小合同是什么（[源码](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/backend_protocol.py)） |
| 2 | `src/serving/schedule/schedule_step.py` | 一个 step 如何描述 token、phase、prefix、MTP、KV 与 Host 元数据（[源码](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/schedule_step.py)） |
| 3 | `src/serving/backend/vllm.py`、`sglang.py` | 真实框架控制语义怎样接入，哪些模型反馈仍是 length-only（[vLLM](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/backend/vllm.py)，[SGLang](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/backend/sglang.py)） |
| 4 | `src/serving/schedule/single_pool_engine.py` | 请求到达、Host ready、Device ready、完成反馈和下一事件如何推进（[源码](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/schedule/single_pool_engine.py)） |
| 5 | `src/serving/execution.py`、`simulation.py` | BackendStep 怎样变成 workload、KernelPlan、timeline 和指标（[Execution](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/execution.py)，[Simulation](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/simulation.py)） |
| 6 | `src/kernel/kernel_spec.py`、`hardware_spec.py` | 逻辑工作与硬件服务如何分离（[KernelSpec](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/kernel_spec.py)，[HWSpec](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/hardware_spec.py)） |
| 7 | `src/kernel/predictors/` | 各 kernel、通信、memcpy、KV offload 的需求与服务如何求解（[目录](https://github.com/thu-nics/uni3sim/tree/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/predictors)） |
| 8 | `src/serving/kv_cache/`、`metrics/serving_metrics.py` | KV intent／completion 与最终客户端指标如何闭合（[KV](https://github.com/thu-nics/uni3sim/tree/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/kv_cache)，[Metrics](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/metrics/serving_metrics.py)） |

两份设计文档则应作为“语义字典”配合源码阅读。`docs/serving_system.md` 说明 runtime inputs、框架版本、模型特定 source、Host／Device、P/D、KV 和报告口径；`docs/kernel_performance_model.md` 说明 work demand、hardware service、launch、memory path、证据成熟度和验证顺序。由于文档中大量段落专门列出不支持或 projected 的组合，跳过这些限制而只读类名，会系统性高估当前可用范围（[Serving 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[Kernel 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

## 16. 实际使用与二次验证：建议怎样跑、怎样审结果

首次使用可以先运行官方 CPU-only Quickstart，确认请求流、conformance backend、lowering、Roofline 和报告链路能够执行；这一阶段不需要模型权重或 GPU。随后若研究真实 vLLM 控制行为，应安装与 0.11.0／0.30.0 合同匹配的独立运行时和固定源码，并提供文档要求的 SDK Python、source root 与 cache layout；若研究真实硬件时间，则还必须准备相应 launch manifest、硬件 profile 和独立机制证据。CPU 示例跑通只能证明软件链路，不是硬件精度结论（[README Quickstart](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/README.md)，[Serving 环境要求](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

本次结果可复核。两条同时到达的请求各有 4 个输入和 4 个输出 token。`max-requests=2` 时为 4 步，改成 1 后为 8 步，第二请求首次被调度的虚拟时间由 0 推迟到 18.017 ms。两次内层进程均返回 0，状态均为 `unsupported_a800_analytical_launch`。macOS 缺少外层实验管理器所读取的 `/proc/<pid>/stat`，实跑使用同一 manifest 生成的内层 CLI。本次仅取合成输入，真机数据复现另需 LFS 对象与固定 SDK。 [实验记录](基准证据/CPU控制流实验.json)

一次可信实验应把研究变量限制在明确范围内。例如比较 scheduler depth 1／2 时，应固定请求到达、模型、部署、KV、launch 和硬件，只改变 Host pipeline；比较 A800 与 C500 时，则必须同时替换相应硬件能力和 launch 证据，而不能只改峰值算力。结果审查应依次检查：请求与 token 是否守恒，Scheduler batch／prefix／preemption 是否符合预期，shape／rank／bytes 是否守恒，哪些 invocation 是 validated／projected，时间线上到底是 Host、Device、通信、KV 还是队列在等待，最后再读 TTFT／TPOT 和吞吐（[Kernel 验证顺序](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)，[Serving 报告设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

若要与真实系统对照，观测数据只能进入 evaluation 路径。生产 Forward 不应读取实测 latency、TTFT、throughput 等结果列，也不能用这些结果选择调度策略、算子价格或系统参数。可先独立验证 shape、launch、worker、操作数和流量，再对齐 batch 组成和 step 边界，最后比较时长和瓶颈；如果直接以目标 serving trace 反调硬件常数，即使最终 MAPE 更低，也违背了项目的证据设计并削弱跨形状外推可信度（[Serving 观测隔离](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[Kernel 反拟合禁令](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

对设计空间探索，还应避免“只报告最优点”。正确交付物应包括所有候选的合法域和假设、被淘汰原因、关键中间量、资源区间、SLO 口径以及敏感性分析；对于 ProtoBridge 的 coarse-to-fine 流程，要说明哪些点只经 surrogate、哪些点经过包级精化。对于 HBFrame／HBF 等尚无广泛实物验证的目标，应把结果称为基于声明设备参数的投影，而非实测性能（[ProtoBridge](https://github.com/Hazuyuki/ProtoBridge/blob/408d4703a86535dc6d2242a88fa64036b6ea92bd/README.md)，[官方案例口径](https://thu-nics.github.io/uni3sim-website/zh/)）。

【校订】仓库区分预测器与评估工作流。线上决策可以使用独立微基准、架构事实、预测值和单列的历史训练域。锁定的盲测域不得参与调参、选择阈值或挑候选。若新增经验残差模型，另列模型标识、训练域和获取成本，与上游纯机制模型做消融。

## 17. 主要局限与风险：能力边界本身就是架构的一部分

第一类局限是**覆盖碎片化**。真实 Scheduler、virtual forward、模型特定分支、launch selector、硬件资源和 runtime provider 必须共同闭合，因此“支持 vLLM”“支持 Qwen”“支持 H200”三个标签不能简单相乘。某些复杂模型只对特定 phase、并行、dtype 和 eager／graph 模式有完整 source；当 workspace、release、routing 或 provider 语义未知时，完整模型时间可能保持 null 或退出，而不是给出无依据的数值（[Serving 模型覆盖](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

第二类局限是**证据不等于精度，精度也不等于证据**。独立机制参数可以有充分物理依据，却在某个新形状上误差较大；反过来，用目标时长拟合出的公式可能误差很小，却不具备可信外推能力。项目明确把 evidence maturity 与 prediction accuracy 分开，因此评估时不仅要看 MAPE，还要看中位数、P90、最大误差、瓶颈分类、shape／launch coverage 和限制说明，避免平均误差掩盖尾部或中间量相互抵消（[Kernel 证据与评估](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)）。

第三类局限是**抽象粒度带来的不可见性**。Uni³Sim 不逐指令模拟 GPU，也不执行数值张量，因此无法自然发现数值错误、数据相关分支中未声明的控制流、真实 sampler 输出变化、硬件故障或所有微架构瞬态。其 cache、queue、worker 和 launch 模型依赖已声明机制；如果实际系统存在未建模的 runtime serialization、驱动行为、thermal throttling 或共享机器干扰，预测不会凭空恢复这些影响。P/D、MTP 和 Host wakeup 的代码限制也表明系统组合仍需逐项验证（[Serving 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)，[多池限制](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/simulation.py)）。

第四类局限是**研究模块与主仓库通用路径容易被混淆**。ProtoBridge 完整包级模拟、Uni³Sim 内部 surrogate、官网 scale-up pool 案例、通用 KV offload predictor 和 HBFrame 新型设备模型不是同一层级；把官网案例中的 HBF 带宽或拓扑参数直接当成主仓库默认能力，会得到错误预期。使用前应确认实际调用的 backend、profile source kind、配置 hash、支持标记和案例 artifact，而不是只看模块名称（[ProtoBridge adapter](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/predictors/protobridge/adapter.py)，[KVOffloadPredictor](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/kernel/predictors/kv_offload.py)，[官方网站](https://thu-nics.github.io/uni3sim-website/zh/)）。

第五类局限是**模拟速度与模拟时间容易混淆**。Kernel memoization、并行 projection、streaming aggregate 和 tail drain 可以降低模拟器自身 wall-time 或内存占用，但如果聚合过程中丢失完整 step 细节，某些逐请求或逐 invocation 分析就只能保持 summary。评估“运行得快”时应报告模拟器 wall-time、被模拟虚拟时间、请求规模和保留细节；评估“系统跑得快”时才使用 TTFT、TPOT 和吞吐，两者不能写成一个没有单位的 speedup（[Simulation 与报告设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/src/serving/simulation.py)，[Serving 报告设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

## 18. 总结与研究定位

Uni³Sim 可复用的核心是完成事件驱动的控制与性能闭环。Scheduler 输出工作，virtual forward 与 lowering 构造依赖图，资源模型给出服务时间，完成事件触发新的组批。Vidur、LLMServingSim 和 rLLM 都是相关先例。上游明确致谢 rLLM 对真实框架集成的启发。研究贡献应落在你新增的预测能力与真机决策证据上。 [上游致谢](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/README.md) · [rLLM](https://doi.org/10.1145/3845814.3850087)

这条路线最有价值的地方，是能把“为什么慢”拆成可检查的因果链：请求为什么没进 batch，prefix 为什么没有按原始比例减少工作，Host 是否暴露空档，小 kernel 是否受 launch floor 限制，cache transaction 是否比 DRAM bytes 更关键，collective 的哪一相或共享 fabric 是否排队，KV 是否因 D 容量或多 rank 最晚传输而等待。最终指标是这些事件的结果，瓶颈也能回到具体资源与依赖，而不是只留下一个不可解释的时间数字（[Kernel 设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/kernel_performance_model.md)，[Serving 报告设计](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。

相应地，正确使用 Uni³Sim 的态度应是“证据驱动的系统建模”，而不是“无需 GPU 就能得到任意配置的准确答案”。公开论文已经为特定 kernel 与 serving 配置提供了有范围的精度证据，源码则提供了广泛的模型、框架和硬件抽象；但每扩展到一个新组合，仍需重新确认执行语义、launch、硬件参数、runtime inputs 和验证等级。只有把这些边界与结果一起交付，Uni³Sim 的可解释性才会真正转化为可信的架构和部署判断（[IEEE 论文摘要](https://doi.org/10.1109/LCA.2026.3752142)，[Serving 支持等级](https://github.com/thu-nics/uni3sim/blob/52ffdb18aef705b03e27534ddd999312a9ec5ca2/docs/serving_system.md)）。
