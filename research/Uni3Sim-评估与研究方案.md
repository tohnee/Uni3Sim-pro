# 基于 Uni³Sim 的推理服务仿真与部署选型

研究评估与实验设计 · 2026-12-01（北京时间）  
核验基线为 Uni³Sim `ec4c797f`、InferenceX 的指定日期与 GitHub Actions 运行，以及 MLPerf Inference v6.1 结果库 `6623c6c8`。文中的“实测”均指明测量方。百分比目标是拟议验收标准。

## 一、核心结论

**建议研究如何在固定 GPU 数量、模型质量和客户端 SLO 下，用少量真机数据选对未测负载下的同置或 P/D 分离配置。** 第一阶段选择一种已有硬件描述的设备、一种引擎和一个 dense 模型。先验证调度、KV 交接与客户端时间戳，再扩展到 MoE、多轮 Agent 和第二种硬件。这个顺序能让每次预测失准都有可定位的原因。

| 判断层级 | 对课题的影响 |
|---|---|
| 【已证实事实】 | Uni³Sim 已有完成事件驱动的调度、算子与通信预测、资源日历、P/D 回压、版本化 SLO 报告和可选 AgentX 子会话回放。ArchPrism 还用过 InferenceX 的 H200 曲线。重复实现这些模块对研究贡献有限。 [源码](https://github.com/thu-nics/uni3sim/tree/ec4c797f3009f918b21df66555118e39430b8e46) · [ArchPrism](https://doi.org/10.1109/LCA.2026.3752142) |
| 【行业共识】 | 在线服务的容量取决于负载、质量和延迟约束。不同到达过程、分位数或 token 分母会改变配置选择。DistServe、ServeGen 和 MLPerf 分别从系统、负载和标准评测给出依据。 [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [ServeGen](https://www.usenix.org/conference/nsdi26/presentation/xiang-servegen) · [MLPerf 规则](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) |
| 【推测性观点】 | 最有希望的增量是预测“部署排序何时翻转”。例如相同平均 QPS 下，把集中到达的长 prompt 分配给同一池，会同时改变 P 排队、D 的 KV 准入和下一轮 Agent 请求到达。若加入这些机制仍不能在盲测中胜过简单插值、排队模型或原版 Uni³Sim，应缩小创新主张。 |

**“超越”的两项可交付成果应分别验收。** 对仿真系统，比较在未测配置上选错的损失，以及为做出同等质量决策花掉的 GPU·h。对你最后选出的服务配置，在相同设备预算、工作负载和质量约束下跑真实引擎，与可复现的强配置比较 SLO goodput、成本或延迟。MLPerf 提供计量与合规参照，InferenceX 提供实测前沿与部署配方。本次已完成代码、数据和合成控制流核验，硬件侧的胜出需要新的真机盲测。

## 二、支撑证据

### 2.1 Uni³Sim 的可信范围

原压缩包共有一篇 18 节 Markdown 和三组图，每组一份 PNG、一份 SVG。已解压、校验 ZIP 成员并核读。文章原定版 `52ffdb18` 到本次核验的上游 `ec4c797f` 仅一项 README 变更，ProtoBridge 子模块仍在 `408d4703`。校订版保留原稿结构，修订或增补处直接写入对应章节。 [校订全文](Uni3Sim-技术调研校订版.md) · [原始文章](原始附件/Uni3Sim_LLM推理服务软硬件模拟深度解析.md) · [提交差异](https://github.com/thu-nics/uni3sim/compare/52ffdb18aef705b03e27534ddd999312a9ec5ca2...ec4c797f3009f918b21df66555118e39430b8e46)

| 已核对的机制或实验 | 可以据以做什么 | 证据边界 |
|---|---|---|
| Scheduler 发出 `BackendStep`，virtual forward/lowering 形成有依赖的 kernel、collective 与 KV 调用，资源日历安排执行，完成事件写回 Scheduler | 改变时间或容量后重新得到 batch 和请求排队，是做部署反事实实验的基础 | 固定调度轨迹回放适合定位 kernel 误差。研究新策略须让 Scheduler 重新作决策。 [Serving 设计 §§3–7](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/serving_system.md) |
| ArchPrism 表 II，在 A800、C500、910B 上分别评估同一套 883 个 kernel case | 三平台 overall latency MAPE 分别为 7.5%、7.0%、13.0%。图 2 还给出 LLC / HBM 流量误差，可核对性能误差是否由中间量抵消 | PipeWeave 在 C500/910B 使用 NVIDIA 预训练预测器迁移，未为目标平台重训。另设同等校准预算才能判断在目标域谁更准。 [论文表 II、图 2](https://doi.org/10.1109/LCA.2026.3752142) |
| 表 III，5 模型 × 3 平台，BF16，每配置 3 个 QPS，回放 128 条 ShareGPT 请求 | 作者报告配置级平均误差范围，吞吐 0.3%–5.2%，mean TTFT 0.6%–21.2%，mean TPOT 1.0%–9.4% | 一项配置的 3 个负载先聚合。128 条请求的经验分布无法支撑生产 P99 精度保证。 [论文表 III、图 4](https://doi.org/10.1109/LCA.2026.3752142) |
| 图 5，DeepSeek-R1、FP8、同置 8×H200、8K/1K，对照 InferenceX | MTP 关 / 开的平均吞吐误差分别为 9.4 / 2.8%，交互性误差为 10.9 / 4.8% | 交互性是 1/P90(TPOT)。8 张 P＋8 张 D 的比较曲线是模拟投影。作者图中仅同置曲线有实测点。本报告另找到了可用的公开 PD 运行。 [论文图 5](https://doi.org/10.1109/LCA.2026.3752142) |
| ProtoBridge 完整包级模型与 Serving 内部 surrogate；Host KV 迁移与官网 HBFrame 案例 | 以事件和字节核对链路、端点及排队，用包级精化争议最大的消息形状 | 通信论文报告 H200 NVLink4 / C500 MetaXLink 平均误差 17.8% / 10.3%。集成版本仍有 development 映射。通用 KV copy 不给出 HBF 控制器内部时延。 [通信论文](https://arxiv.org/abs/2611.30191) · [适配器来源](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/kernel/predictors/protobridge/PROVENANCE.md) |
| AgentX 会话控制器、语料解析、`--replay-subagents` | 默认主链之外可开启子会话并发，在最后子会话完成后恢复父链，块级身份支持 prefix 复用 | 须对照 AIPerf 的独立辅助请求、join、primer、warmup 与窗口。相同标签不能证明两个驱动发出相同的请求与时间序列。 [Uni³Sim 控制器](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/request_gen/agentx_sessions.py#L551-L640) · [AgentX 方法](https://inferencex.semianalysis.com/infx/agentx/methodology) |

**本地控制流对照。** macOS arm64、Python 3.11.7。采用官方 Qwen3-4B、A800 YAML、合成 conformance backend、analytical launch、Roofline、同置、depth=1。两条请求同时到达，每条 4 输入＋4 输出。只改 `max-requests`，两次内层进程均正常退出，源码记录的改动路径数均为 0。

| 每批最大请求数 | 调度步数 | Kernel 调用数 | 请求 b 首次调度（虚拟 ms） | 请求 b 的 TTFT（虚拟 ms） | 两请求输出 |
|---:|---:|---:|---:|---:|---:|
| 2，官方值 | 4 | 2,052 | 0 | 4.542 | 8 token |
| 1，对照 | 8 | 3,672 | 18.017 | 22.534 | 8 token |

两行的上游时间标签均为 `unsupported_a800_analytical_launch`，只验证组批、等待与计数守恒。官方外层运行器在此主机读取 Linux `/proc/<pid>/stat` 失败，实际执行的是同一 manifest 经上游函数生成的内层 CLI。没有独立真机测速。 [CPU 实验记录](基准证据/CPU控制流实验.json) · [官方样例](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/configs/evaluation/experiments/cpu_qwen3_conformance_example.json)

### 2.2 两套基准分别提供什么

| 维度 | InferenceX | MLPerf Inference v6.1 |
|---|---|---|
| 产生负载 | 固定长度单轮扫描并发、并行与引擎。AgentX 以活跃会话数驱动闭环图，计时由上游回答完成和依赖共同决定 | Datacenter Server 由 LoadGen 按目标率发出随机到达的请求；Offline 以整批样本压测。Interactive 按指定模型的更紧阈值运行。v6.1 已有 End-to-End RAG 和 Edge Agentic |
| 公开观测 | recipe、硬件与镜像、每个运行的吞吐/交互性、分位数，以及部分运行的功率和遥测。可重建取舍曲线 | 固定模型与质量目标、提交分类、SUT、LoadGen 日志、有效性与准确性。能复核一次提交在给定场景的合格性能 |
| 接入仿真 | 以真实并发控制与前缀复用驱动请求。冻结记录 ID、日期、镜像、运行 SHA、硬件拓扑，保留原生字段与全机折算字段 | 从指定 round/model/scenario 的规则与日志建计量对照。记录 QSL、随机种子、输出长度处理、计时边界与 quality gate。只有实际引擎能输出任务准确率 |
| 适合比较的对象 | 同一协议同一软件域的实测点、前沿及相邻引擎版本的漂移 | 同一规则、场景、质量等级和硬件预算下的实测系统。Closed、Open、available/preview、inferred 以及有无实测功耗须分别标明 |

数据与规则来自维护方。MLPerf 公告日期为 2026-09-16。AgentX v1.0 的 393 个 opt-in 编程会话含 175 个有子 Agent 的会话、1,697 个子 Agent 组；公开内容保存结构和长度。发表用方法描述有 prefix primer、每 lane 10 个 warmup 请求及一小时测量窗口，应固定对应 harness 配方。合成内容下的 speculative acceptance 有专门的外部参考与 forced-acceptance 机制。 [InferenceX 项目](https://github.com/SemiAnalysisAI/InferenceX) · [AgentX v1.0 方法](https://inferencex.semianalysis.com/infx/agentx/methodology) · [MLPerf v6.1 发布](https://mlcommons.org/2026/09/mlperf-inference-v6-1-results/) · [LoadGen 与模型规则](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)

### 2.3 可复算的实测切片

**InferenceX 固定负载。** 同置 8×H200、DeepSeek-R1-0528、SGLang v0.5.22-cu130、FP8、TP8/EP1，名义 ISL/OSL 为 8192/1024。原始镜像摘要相同，MTP 开、关属于不同运行。以下是输出 token/s/全部分配 GPU，交互性是每用户 token/s。CSV 保留所有十个点、精度与出处。 [10 月 22 日关闭组](https://inferencex.semianalysis.com/api/v1/benchmarks?model=DeepSeek-R1-0528&date=2026-10-22&exact=true) · [10 月 20 日开启组](https://inferencex.semianalysis.com/api/v1/benchmarks?model=DeepSeek-R1-0528&date=2026-10-20&exact=true)

| 最大并发 | 每卡输出（MTP 关） | P90 交互性（关） | P90 TTFT（关，s） | 每卡输出（MTP 开） | P90 交互性（开） | P90 TTFT（开，s） |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 43.19 | 89.41 | 0.528 | 61.11 | 114.25 | 0.645 |
| 8 | 68.87 | 70.65 | 0.716 | 87.71 | 81.97 | 0.679 |
| 16 | 95.43 | 48.45 | 0.695 | 117.37 | 55.27 | 0.886 |
| 32 | 123.69 | 30.48 | 0.896 | 153.35 | 34.83 | 0.980 |
| 64 | 149.84 | 19.14 | 9.161 | 180.89 | 23.28 | 7.925 |

![H200 实测并发、每卡输出吞吐及 P90 首 token 延迟](基准证据/H200并发曲线.png)

**一次隐藏点复算。** 隐藏 MTP 关闭组的并发 32，用并发 16、64 两点沿 `log2(并发)` 对指标值线性插值。每卡输出预测 122.64、实测 123.69，误差 −0.86%。P90 TTFT 预测 4.928 s、实测 0.896 s，误差 +449.77%。若预先以 P90 TTFT ≤1 s 且 P90 TPOT ≤35 ms 选点，实测并发 32 在五个候选中给出最高可行输出吞吐，插值会错误淘汰它。例子只检验了一个点和一种简单估计器，无法说明 Uni³Sim 在该点更准，也不能从两个边际分位数反推逐请求联合 goodput。 [快照](基准证据/InferenceX-16.csv) · [复核程序](基准证据/复核.py)

**P/D 的分母改变结论。** 2026-02-07，DeepSeek-R1-0528、Dynamo-SGLang、FP8、关闭 MTP、1P1D、每池 8×H200。并发 64 的记录 `94044` 报 `output_tput_per_gpu=209.886`。当次代码用 Decode 卡数除输出、Prefill 卡数除输入、P+D 总卡数除总 token。全机输出为 1,679.09 tok/s，每张已分配 GPU 为 **104.943**。并发 128、256 按相同办法为 173.011、205.137。这些记录缺 P90 TPOT，保留空值。二月与十月的引擎及配方不同，不能拿两组数估算 P/D 的因果收益。 [当次取数代码第 88–92 行](https://github.com/SemiAnalysisAI/InferenceX/blob/fcc04aaa2eeb5bf038209f36fb5b6d71de8e2db8/utils/process_result.py#L88-L92) · [二月实测](https://inferencex.semianalysis.com/api/v1/benchmarks?model=DeepSeek-R1-0528&date=2026-02-07&exact=true)

**AgentX 已有真实负载对照。** 2026-10-12 同次运行，GLM-5.2、8×B300、SGLang、FP4、MTP、offload 开。活跃会话从 1 到 16，输出从 18.69 到 83.94 tok/s/GPU，P90 TTFT 从 1.333 到 1.737 s。两点的输入和输出长度字段为空，正好体现会话轨迹与固定长度的区别。跨系统应同时报告完成会话数、完成轮次与进度，快系统在定长窗口内看到的后续请求组合可能不同。 [AgentX 运行](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/38021505485/attempts/1) · [按日期的公开数据](https://inferencex.semianalysis.com/api/v1/benchmarks?model=GLM-5.2&date=2026-10-12&exact=true)

**MLPerf 的计量对照。** 下列均为 v6.1 Datacenter、Closed、Available 的公开记录，系统吞吐取 `mlperf_log_summary.txt`，P99 由日志 ns 换算。三份 PerformanceOnly 日志均为 VALID。准确性来自相应提交的独立准确性字段。 [版本固定的结果表](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/summary.csv) · [数据摘录](基准证据/MLPerf-v6.1-3.csv)

| 提交与场景 | 系统输出 tok/s | 完成样本/s | P99 TTFT / TPOT | 该 Server 的 TTFT / TPOT 上限 | exact_match |
|---|---:|---:|---|---|---:|
| Lambda，GPT-OSS-120B，4×GB300 NVL4，Server | 58,195.83 | 47.31 | 740.516 / 50.796 ms | 3,000 / 80 ms | 83.079 |
| 同一系统，Offline | 65,511.90 | 53.2349 | 此场景未给这两项 | 不适用 | 82.738 |
| CoreWeave，DeepSeek-R1，8×B200，Server | 56,121.33 | 14.71 | 805.524 / 63.346 ms | 2,000 / 80 ms | 81.609 |

Lambda 用 4 个单 GPU 副本运行 GPT-OSS，TensorRT-LLM 1.3.0rc14，权重为 MXFP4。Server 的 target 为 48 QPS，scheduled 为 48.17 样本/s，completed 为 47.31 样本/s。离线分数比在线高约 12.57%，不能用它推算服务的尾延迟余量。该提交的 Server 日志列 6,396 个 performance samples、4,395 个 accuracy samples，验收须保留 LoadGen early stopping 与独立质量测试。 [Lambda Server 日志](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/Lambda/results/GB300-NVL4_GB300-288GB_aarch64x4/gpt-oss-120b/Server/performance/run_1/mlperf_log_summary.txt) · [Offline 日志](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/Lambda/results/GB300-NVL4_GB300-288GB_aarch64x4/gpt-oss-120b/Offline/performance/run_1/mlperf_log_summary.txt)

同为 8×B200，InferenceX 的固定长度 R1-0528、TRT、FP4、TP8、并发 4 记录 `412548` 为 69.34 输出 tok/s/GPU。MLPerf 的 DeepSeek-R1 参考 checkpoint 为 `56d4cbbb…`，CoreWeave 这行平均输出 3,816.35 token/sample，使用不同数据、软件和发压协议。只凭模型家族、FP4 和卡数联表，会制造一个没有解释力的“倍数”。目前主仓库硬件配置也没有 B200/GB300 的对应 YAML，且未见 GPT-OSS + TRT-LLM 的完整目标合同，这三条 MLPerf 行应先用来验证适配层与评分器。 [InferenceX 运行](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/26016880548/attempts/2) · [MLPerf checkpoint](https://github.com/mlcommons/inference/blob/3fbc329939999c13d0a7b5e67fb2092287e06047/language/deepseek-r1/README.md) · [CoreWeave 日志](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/CoreWeave/results/B200-SXM-180GBx8_TRT/deepseek-r1/Server/performance/run_1/mlperf_log_summary.txt) · [硬件目录](https://github.com/thu-nics/uni3sim/tree/ec4c797f3009f918b21df66555118e39430b8e46/configs/hardware)

### 2.4 本地 15 份 PDF 如何改变实验

目录共有 15 份 PDF，合计 1,537 页。本次抽取各文件文本，以论文方法、原表、图注和相关书籍章节核验。下表的页码为 PDF 物理页。三本长篇资料按相关章节使用。中文分享与相应论文共用同一证据来源。

| 本地材料 | 核对结果与用途 |
|---|---|
| [When Kernel Meets System，4 页](<papers/When_Kernel_Meets_System_Chip-to-System_Modeling_across_AI_Hardware_for_LLM_Serving.pdf>) | pp. 3–4，表 II/III、图 3/5。把 kernel 时间、流量、Serving 均值、同置实测曲线和分离投影设成不同验证项。 |
| [ServeGen，16 页](<papers/nsdi26-xiang-servegen.pdf>)；[中文负载生成解读，4 页](<papers/面向生产环境大语言模型服务的负载特征刻画与生成.pdf>) | NSDI 2026，4 个月、12 个模型、35.4 亿请求是研究覆盖规模。论文图 20 的一个门槛组合中，ServeGen 估 25 实例（多约 4%），朴素负载估 12（少 50%）。中文稿的“准确率 96%”不应当作整体成功率。图 21 三种 SLO 中有两种由 ServeGen 得出 2P6D 为优，而朴素负载会错判。使用按客户、时段配对的负载，并保留输入/输出长、到达的联合关系。 [NSDI 原文](https://www.usenix.org/conference/nsdi26/presentation/xiang-servegen) |
| [SLO-Aware Compute Resource Allocation，10 页](<papers/SLO-Aware Compute Resource Allocation for Prefill-Decode Disaggregated LLM Inference .pdf>)；[P/D 配比中文解读，4 页](<papers/PD分离场景中PD实例比例的计算方法.pdf>) | pp. 5–7。Kingsoft 的 M/M/1 prefill 估计与实测 decode 曲线可作廉价搜索基线。DeepSeek-V3.1-Terminus，6144/512 平均长度，TTFT 2 s、TPOT 20 ms，作者 3P4D 约 4.8M 总 tok/min，3P3D 约 3.6M。节点数也变了。作为搜索初值，并补固定总卡数、突发和动态 handoff 对照。 [作者预印本](https://arxiv.org/abs/2603.04716) |
| [SCBench 论文，31 页](<papers/SCBENCH- A KV CACHE-CENTRIC ANALYSIS OF LONG-CONTEXT METHODS.pdf>)；[SCBench 中文解读，14 页](<papers/SCBench A KV Cache-Centric Analysis of Long-Context Methods.pdf>) | ICLR 2025，pp. 1–5、9–10，12 项任务与两种共享上下文模式。把 KV 生成、压缩、检索、加载分开计量。驱逐后无损重算与有损剪枝分别做性能验证和真实模型质量复测。 [论文](https://arxiv.org/abs/2412.10319) |
| [调度综述，42 页](<papers/LLM Inference Scheduling- A Survey of Techniques, Frameworks, and Trade-offs.pdf>)；[调度综述中文分享，8 页](<papers/大模型推理调度综述分享.pdf>)；[Pan 与 Li 的系统综述，25 页](<papers/A Survey of LLM Inference Systems.pdf>) | 控制面分配、数据面组批、缓存放置与 kernel 优化对应不同实验变量。按干预层设计消融，先固定实例内策略再比较实例间路由。综述用作分类与查原文的入口。 [调度综述](https://doi.org/10.36227/techrxiv.176238087.79673350/v1) · [系统综述](https://arxiv.org/abs/2506.21901) |
| [Inference Engineering，259 页](<papers/Inference Engineering.pdf>)；[深入理解 AI Infra，536 页](<papers/AI-Infra-Book.pdf>) | 前者 §4.5、§7.5 对应发压、客户端与流式计时；后者 PDF pp. 357–369 对应到达、取消、资源配比与 KV 字节。用于制定记录字段、手算容量和链路下界。 |
| [SGLang 峰会整理，11 页](<papers/SGLang 峰会：推理引擎的技术路线与未来.pdf>)；[MoE 通信与计算 SM 分区解读，13 页](<papers/DeepSeek v4.1 flash 推理优化： MoE 通信挪出计算 SM：解码快 1.pdf>) | 峰会材料 pp. 3–4 对缓存层级与版本差异给出工程线索。GC-MoE 原文的 1.188× 是指定 8×H20、专家算子 decode 套件的平均加速。验证方式是采集 expert 行数、SM 分区和通信重叠，最后检验整机 goodput 增幅。 [GC-MoE 原文](https://arxiv.org/abs/2611.04222) |
| [zero2Agent 绿皮书，560 页](<papers/zero2Agent-绿皮书-Agent面试500问.pdf>) | PDF p. 231 区分串行链、并行扇出、层级委托。适合作为小型调度测试用例的来源。Agent 调用频率、等待时间、前缀长度取自版本化运行轨迹。 |

## 三、反面观点与风险

1. **论文新意可能已被覆盖。** Vidur 已做 SLO 配置搜索，rLLM 已接入真实框架，LLMServingSim 2.0 已研究异构和分离式执行，AIConfigurator 已给出离线部署优化工具。2026 年 9 月预印本 SARA 还把 prefill、KV 传输与 decode 分别建模，在分位数 SLO 和成本约束下做 Agentic 分配。论文须与相同预算、相同支持域上的这些决策方法相比。若完整方法只优于 roofline，优先解释新增观测数据到底贡献了多少。 [Vidur](https://proceedings.mlsys.org/paper_files/paper/2024/file/b74a8de47d2b3c928360e0a011f48351-Paper-Conference.pdf) · [rLLM](https://doi.org/10.1145/3845814.3850087) · [LLMServingSim 2.0](https://arxiv.org/abs/2602.23036) · [AIConfigurator](https://github.com/ai-dynamo/aiconfigurator) · [SARA](https://arxiv.org/abs/2609.26763)
2. **公开曲线有选择偏差。** 外部平台通常展示已经调优且成功完成的运行，缺少同预算下的大量失败、OOM、取消和严重超时。在不同引擎版本、网络或请求组合间观测到的差异只能提出机制假设。缺失 P90、功耗、机型映射或容器版本应保留为空。历史 H200 点还可能与原论文有重合，列为复核/开发资料；把随后独立采集、预先封存的运行用作最终盲测。 [InferenceX 方法与来源](https://inferencex.semianalysis.com/about) · [Uni³Sim 负载边界](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/docs/serving_system.md#3-workloads-models-and-evidence)
3. **尾部、端点和质量会改变胜负。** 现有 complete-cohort 指标拒绝右删失窗口，原点到最后完成的分母可包含初始空闲。P/D 的 terminal-pool 首输出可能晚于网关真正推送的首 token。MTP 一次打包发出多个 token 时，流式 chunk 间隔、token ITL 与每请求 TPOT 含义不同。length-only 模式和 AgentX 合成文本也无法判定压缩后回答的准确率。应同时核对输出回调、LoadGen 日志与真实模型任务分数。 [指标实现](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/metrics/serving_metrics.py) · [AgentX 合成负载约束](https://inferencex.semianalysis.com/infx/agentx/methodology)
4. **同一 TTFT 可以对应不同瓶颈。** Host 准备变慢、P 队列变长、D 容量不足或 PCIe/NIC 争用均可推迟输出。只用排行榜的 TTFT 拟合若干系数，机制参数不可辨识。用独立机制微基准、事件边界和硬件计数器约束每一层，报告仍解释不了的残差。对新硬件或观察不到的专家分布给出区间和支持域，必要时让求解器请求下一次最能区分假设的测量。
5. **快仿真也有开销。** 新增每 token 事件与层级资源后，事件量、内存和搜索墙钟可能超过直接测若干候选的成本。记录每秒处理的请求/事件、仿真虚拟秒/墙钟秒、峰值 RSS、依赖捕获和校准 GPU·h。在相同负载、相同输出细节下评估 memoization、流式汇总和关键候选包级精化的精度与代价。

## 四、务实建议

### 4.1 系统如何搭建

把上游作为固定依赖，在旁边建立负载适配、观测、校准和候选评估。只有需要改变状态转移或资源竞争时才修改核心。每个结果保留模型 revision、tokenizer、精度/KV dtype、镜像 digest、引擎版本、卡数/节点/拓扑、TP/EP/PP/DP、缓存与 MTP 策略、trace、种子、运行窗口和 SLO 版本。每次候选选择都能回到一份配置与一组证据。

```mermaid
flowchart LR
  A["版本化负载与部署"] --> B["请求或会话到达"]
  B --> C["框架调度与 KV 准入"]
  C --> D["执行图、kernel 与通信预测"]
  D --> E["Host / Device / 链路日历"]
  E -->|"完成、释放、下一轮"| C
  E --> F["客户端事件与计量"]
  F --> G["预测区间与候选排序"]
  G --> H["真机复跑候选、记录损失"]
  I["封存的真机观测"] --> H
```

| 优先级与责任 | 上游复用处 | 具体补强 | 首个可验收结果 |
|---|---|---|---|
| P0　负载与指标适配 | `request_gen/request_stream.py`、`agentx_sessions.py`、`dataset_pipeline/serving_dataset`、`evaluation/serving/metrics/slo_goodput.py` | 三类驱动分别实现固定并发、LoadGen Server/Offline、会话依赖。保存原始发出/接收时戳。输出配置、指标与单位独立版本化。 | 用同一固定事件日志重算原生指标和基准指标，验证样本数、token 总数、窗口边界和分母。历史 PD 行得到 104.943，缺 P90 保持空。 |
| P0　对照真机调度 | `schedule/backend_protocol.py`、`backend/vllm.py`、`backend/sglang.py`、`schedule/single_pool_engine.py` | 先选一个固定引擎版本。采集准入、step、request IDs、chunk、prefix hit、preemption、首末输出。区分实际客户端到达与引擎内部到达。 | 同一轨迹分两次实验，强制观测 batch 只验证执行耗时，自由调度独立验证 batch、排队与客户端时延。输出第一次分歧的 step 及原因。 |
| P0　物理校准与证据管理 | `kernel/hardware_spec.py`、`kernel/memory_path_solver.py`、`serving/kernel_lowering/kernel_predict.py`、`execution_timeline.py` | 基于独立微基准锁定 HBM sustained BW、消息分段/启动、Host enqueue/wake、KV copy 与重叠。按 shape、dtype、rank、设备记录有效域。 | 单独验证 GEMM/Attention 时长、HBM bytes、collective bytes、launch 数；对 phase 分解和轨迹报告误差。外部 serving 目标列仅进评估。 |
| P1　PD 与共享链路 | `schedule/multi_pool_engine.py`、`simulation.py` 的 MultiSimulation、`kv_cache/kv_cache_tier_manager.py`、`kernel_lowering/execution_timeline.py` | 保留 least-queued-tokens 作为基线。新增候选策略使用当下可见的 D 空闲块、P 已持有 KV、待传字节与链路预留来估最早可见输出。明确 P 首 token 是否透传。 | 固定总 GPU，变长 prompt、缩小 D 容量或增加共享链路负载，预报哪一步发生排序翻转。对真实 P 阻塞、D 准入、最晚 rank 完成和等待时间做逐项核对。 |
| P1　尾部、会话和失败 | `agentx_workload.py`、`AgentxSessionController.successors_of`、既有 Host timing 和报告器 | 对齐 AIPerf 的 branch/join、独立辅助请求、think time、prefix primer、warmup 与 steady window，加入取消/超时/重试和租户隔离。保留真实已完成任务与给定请求条件下两种分析。 | 小型确定性 DAG 对事件顺序，大语料对窗口内轮数、活跃会话和 prefix hit 分布。取消释放 KV；重试计为新的 attempt 并关联原请求。 |
| P2　MoE、MTP、能耗及搜索 | `workload/runtime_inputs.py`、`kernel/predictors/fused_moe.py`、通信 backend 与 execution calendar | 加入每层 expert 行数/流量矩阵与接受长度条件分布，测试计算/通信部分重叠。功率按设备遥测积分，主机与设施边界另列。搜索只精化可能改变决策的候选。 | 报告 P/D 竞争和 MoE 倾斜消融、接收长度敏感性、J/合格输出 token 与实测区间。没有功率测量时只发布有单位的情景估计。 |

上述路径分别位于 `src/serving`、`src/kernel` 及评估目录。多实例默认排他占卡，共卡多租户需单独实现资源归属。部分 native D 目标回压只支持 device-only，vLLM 兼容 handoff 要求 P 恰好产出一个首 token。第一阶段若这些限制会掩盖研究变量，应先完成该路径的事件观测与校验。 [核心源码](https://github.com/thu-nics/uni3sim/tree/ec4c797f3009f918b21df66555118e39430b8e46/src) · [P/D 回压](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/simulation.py#L4834-L4847) · [P/D 交接](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/src/serving/simulation.py#L5022-L5046)

**一个能快速排错的量纲检查。** 对完整驻留的常规 GQA KV，一份逻辑副本的字节数为 `2 × 层数 × KV heads × head_dim × KV 元素字节 × tokens`。取 Qwen3-8B 的 36 层、8 个 KV head、head_dim 128、BF16，得到 144 KiB/token。8,192 个 token 是 1.125 GiB。若这份数据完整经过一条有效 50 GB/s 的链路，纯传输下界约 24.16 ms，再叠加依赖暴露出来的等待。真实 TP 分片、重复的 KV head、prefix 命中、MLA 压缩及并发 lane 均会改变每条链路的字节数。先核对 rank 账，再解时间。 [模型配置](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/configs/model/qwen3-8b.json)

### 4.2 把比较写成可计算的指标

在每次运行保留 `session_id / request_id / attempt_id / parent_id`、到达、首调度、P 首产、KV reserve/start/complete、D 首产、客户端首/末 token、完成状态、输入/输出长度、可用时的逐 chunk 时间与 token 计数。每项字段注明观测位置、时钟域、单位、误差及缺失原因。host 与 device 异时钟用关联事件校准，逐请求因果关系要能审计。

| 指标 | 建议定义与比较规则 |
|---|---|
| 客户端 TTFT / TPOT / ITL | `TTFT=t_first_client−t_arrival`。对实际可见输出数 O≥2，`TPOT=(t_last_client−t_first_client)/(O−1)`。保留单输出计数，另报不适用的 TPOT，与上游原生零值分列。ITL 仅在有逐 token 到达证据时计算，否则报告 chunk 间隔与每 chunk token 数。用 1/Q90(TPOT) 对齐本报告的 InferenceX 交互性。 |
| 请求 goodput 与 token goodput | 预先定义窗口 W 与 cohort。对到达窗口内的请求跟踪到截止/排空，记录 Iᵢ 为执行成功且满足适用 TTFT、TPOT 及任务级门槛的指标量。请求 goodput 为 ΣIᵢ/W，合格输出吞吐为 Σ(OᵢIᵢ)/W，同时给 offered rate、完成率、超时率和联合 SLO 达标率。若研究稳态计数，分子只数窗口内的事件，再单列跨窗请求与积压变化。 |
| 容量与资源 | 给出系统输出 tok/s、每张实际占用 GPU 的输出 tok/s、输入＋输出 tok/s、GPU·s、Host/DMA/NIC busy、在飞 KV 字节。联合逐请求达标与“两个边际 P99 均过线”须各自公布。LoadGen 使用官方的规则、early stopping、样本集与合规检查。 |
| 选型损失与覆盖 | 在相同卡时与质量约束下，令 `G*` 为盲测候选中实测最优的可行 goodput，`G_pick` 为所选配置的实测 goodput。当 `G*>0` 时，`regret=(G*−G_pick)/G*`。选中违反硬性门槛的配置单记为误判可行，其效用按零计。整组候选均不可行时，单列仿真器能否正确识别。另报最优可行配置是否进入推荐前 3、拒绝预测的比例与候选总数。 |
| 准确率、能耗与成本 | 相同 checkpoint/tokenizer/dtype 的真实模型跑相应 MLPerf Accuracy、SCBench 或真实业务任务。功率计量范围写明 GPU 板卡或整机，`J/合格输出token=∫P(t)dt / Σ(OᵢIᵢ)`。成本按分配时长计入整套 P+D、主机与网络，公布单价日期与利用率。分母为零则指标未定义。 |

**防止未来信息泄漏。** 发压器可以知道 trace 中的输出长度以决定何时结束，调度策略只读现实中当时能读到的字段。离线拥有的真实输出长度、后来发生的专家路由、缓存是否命中和子会话是否出现，须显式区分“实际当时已知”“事后用于回放”“通过独立模型预测”。真实 token 改变的量化、剪枝或采样策略应重新取得质量和输出长度分布。保持输出长度不变的实验回答的是条件性能问题。

### 4.3 第一轮真机实验

**资源假设。** 为使计划可排期，假设可连续使用 4 张同型、互连已知、能运行所选 dense 模型的 GPU。优先从实验室可取得且上游已有硬件合同的 A800 或 H200 选一种。具体机器、可用卡时与租价尚未给定。16×H200 的外部记录可供离线核查，在借到对应机器前仅作为外部参照。

1. **先固定一个可比的台架。** 从 Qwen3-4B BF16、TP1、同一引擎/模型 revision 开始。基线为 4 个同置副本，对照为 1P3D、2P2D、3P1D，每个实例占 1 卡。核验同样四卡的实际映射、可用 HBM、block size、max tokens、首 token 透传、缓存初态和调度开销。先固定实例内参数隔离 P/D 效应，再给各方案相同调优预算，分别报告最佳可达到值。先做单卡结构/时延验证，只有跨池路径和真机引擎均可运行的组合才进入有胜负的比较。
2. **分两步加压。** 用独立预实验测同置基线的服务拐点，正式实验固定相同的 offered QPS（例如该拐点的 0.50、0.85、1.05 倍）用于全部候选。过载档记录窗口、积压斜率、拒绝和超时。再取两条同均值 QPS 与相近长度直方图的流，一条打散，另一条保留 ServeGen 的客户/时间相关性和会话前缀。比较排序是否翻转。固定到达的 open-loop 用于观察供给约束，固定会话数的 closed-loop 另做一组，避免客户端反压掩盖排队。
3. **校准数据与答案隔离。** Round A 是显存、通信、Host、step 的独立微基准。Round B 是开发工作负载，用于查漏和建立预测区间，再冻结代码、参数、收益函数和筛选规则。Round C 按完整 run、客户/会话、时间段和部署配置做盲测。将相同 run 的相邻并发点、同一 session 的多个 turn、论文已有对照归入同一来源组；跨硬件/版本迁移单列。每次修改参数后更换最终留出组。
4. **同时记录两个反事实。** 第一组在真机轨迹上锁定调度，仅替换 kernel/通信时间，用来归因。第二组从相同外生到达、初始 KV 状态和随机种子出发，放开调度、传输及完成反馈。对比最先失配的 batch、P/D 队列、destination slot、字节数、请求时延，再看 aggregate。若换成真实 service time 的诊断版本能消除误差，优先修物理模型；若仍错，优先查调度、到达和指标窗。写明诊断版本使用了哪些真值。
5. **重复、封存、核价。** 每档至少 3 个独立运行，随机化配置顺序并保留相同外生流以做配对，尾部不稳定时增加种子或时长。每个负载族的试点为 4 布局 × 3 负载 × 3 次 × 0.5 h × 4 GPU = **72 GPU·h**；两种负载族为 144 GPU·h。预算另外计入 warmup、校准、准确率和无效运行。该半小时预算针对自定义实验；正式 AgentX 与 MLPerf 分别遵循其测量窗口和 LoadGen 要求。10,000 个请求约有 100 个观测落在最慢 1%，仍应按 run/会话或时间块 bootstrap，而非把相关 token 当作独立样本。

**首个值得实现的调度改动。** 将上游 `least_queued_tokens` 与感知 D 端 KV 余量和链路预留的路由进行配对。候选 destination 先算可预留块数和最早可接收时刻，再以各 rank 实际待传字节、端点/链路竞争估 handoff 完成时刻。D 首步满足 `t_D_start ≥ max(t_KV_ready, t_D_compute_ready)`，之后按真实客户端首 token 策略计算 TTFT。预测窗口跨过 SLO 边界时，可测最难区分的两个候选再选型。固定策略下分别改变 D 容量与链路争用，观察是否命中预测的排队位置。这个实验既能判定策略有无价值，也能在收益为零时区分模型失准和干预本身无效。

### 4.4 验收、基线与否证

以下门槛为研究者建议值，适用于已声明支持的设备和负载，需在看盲测结果前冻结。首批 4 布局试点提供方向，跨场景泛化与节省 GPU·h 的结论留给扩大候选集后的试验。

| 研究问题 | 必跑基线与消融 | 拟议验收门槛 |
|---|---|---|
| RQ1：新负载下能否预测拐点？ | 用同一开发数据比较最近邻、对数并发轴上的分段插值、原版 Uni³Sim、profile 型模拟器（如 Vidur）。对齐时钟和窗口后，依次关闭 Host overlap、真实 arrival/prefix 相关性、共享链路竞争 | 按负载族公布输出吞吐的绝对相对误差中位数 ≤10%，P99 TTFT/TPOT 的误差中位数 ≤20%，以及每族最坏值与误差方向。对接近零或无定义的量报告绝对误差或 N/A。 |
| RQ2：能否选对部署？ | 在同一预算下对比静态 P/D 配比、排队模型、AIConfigurator（支持域重合时）、原版 Uni³Sim 和所提策略；全测小网格得到真机最优可行点 | 封存独立场景中推荐配置的 regret 中位数 ≤5%、P90 ≤10%；单列误判可行。拟以其单侧 95% 置信上界 ≤5% 为发布门槛。样本不足时公布区间。以独立场景近似，0 次误判仍需至少 59 个可评价的预测可行场景才满足该上界。 |
| RQ3：是否节省真机搜索成本？ | 扩到至少 24 个合法候选，比较全枚举、随机/主动采样、校准后仿真推荐，再实测各法选中配置。各法使用相同历史记录和真机查询预算，另做预算曲线 | 在 RQ2 同等选型损失下，累计 GPU·h（含校准与确认）目标 ≤全枚举的 1/4，并优于同预算经验方法。对首次使用成本和多工作负载摊销成本分别核算。 |
| 服务系统是否真正更好？ | 同样硬件、质量门槛与引擎能力下，与真机可复现的最佳已知配置及原生策略配对。发布启动命令、样本与冷/热缓存状态 | 预注册一个主终点，例如同预算联合 SLO goodput 提升 ≥10%，同时配对 95% 置信区间下界 >0，质量达标。另报成本、延迟尾部、各租户退化。若拟宣称 MLPerf 成绩，走实际合规与提交程序。 |

除绝对误差外，再报预测区间的经验覆盖率与宽度、可支持比例、误判不可行比例、排序相关性和两种 regret 分位数。预注册支持域及预测覆盖门槛，例如对域内至少 90% 的盲测场景给出部署选择或“全部不可行”的判定。逐一披露弃权和域外场景，防止仅在容易的样本上报告低损失。用独立 run 或会话块估区间，对候选排序差异给配对区间。对区间重叠的候选保留并列，区间过宽时返回“需追加测量”并计入该方法成本。SLO 门槛变化时画出配置排序翻转图，避免只选择对自己有利的一组阈值。

**否证条件。** 若在锁定的第二种负载上，简单插值或队列模型以相近校准预算取得同等 regret，研究主张应收缩到已定位的机制和适用区间。若新增策略的 GPU goodput 优势来自质量下降、漏计 P 卡、丢掉超时请求或改变计分窗口，该次实验作废。若仅能在同一引擎/同一硬件达标，应明确结论限于该域。规模扩张前，先看一次模型推荐是否在真机上改变了正确决策。

### 4.5 实施顺序与复核入口

| 周期（建议） | 交付件 | 进入下一阶段的条件 |
|---|---|---|
| 第 1–2 周 | 固定两仓提交与容器；重跑 CPU 样例及 0/1 输出、初始空闲、P 首 token 透传、跨窗、MTP 多输出的小轨迹；实现原生与目标两套计量 | 同一批事件能重算两套统计，逐字段解释差异；从发布日志恢复三条 MLPerf 结果，从日期快照恢复 16 条 InferenceX 结果。 |
| 第 3–4 周 | 一种硬件/引擎的微基准；1 卡 dense 的调度与 kernel 对齐；采集真实客户端首/末 token | 已锁定 Host、HBM、链路参数；结构守恒；给出第一处分歧及误差方向。若只有单卡，先完成这一阶段并报告单卡范围。 |
| 第 5–8 周 | 四卡固定预算的同置/P-D 实验，公开去标识事件、完整候选面、错误选型案例 | 在预留负载上评估实际 regret；先证明一次容量或链路干预确实改变排序。若始终为同一布局最优，应调整假设或研究域。 |
| 第 9–12 周 | 加入 AgentX 或 ServeGen 新租户、第二个引擎版本、主动选点、独立盲评 | 分别报告机制收益与测量预算收益。借到足够硬件后再做 DeepSeek-R1/MTP/多机归因；新芯片需补硬件、launch、精度与引擎证据。 |

可在当前目录运行以下离线复算。输入是公开 API 和 MLCommons 提交的已选记录，表内保存来源、分母、版本与运行链接。空字段代表来源未提供或该场景不适用。

```bash
python3 基准证据/复核.py
```

对上游 CPU 样例，Linux 环境按 README 安装声明的依赖、构建 C helper、同步 gitlink 与所需 LFS 数据，然后运行以下入口。复做本报告的配对试验时，第二份 manifest 只把 `max-requests` 从 2 改为 1，使用独立输出目录。本报告两个虚拟时间结果的关键字段、支持级别与输出摘要均留在本地记录。 [上游 Quickstart](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/README.md#quickstart) · [CPU 实验记录](基准证据/CPU控制流实验.json)

```bash
python scripts/experiments/run_serving_experiments.py \
  --manifest configs/evaluation/experiments/cpu_qwen3_conformance_example.json \
  --run-dir experiment_logs/serving/study-default --cpu-run
```

在 macOS 上可从已构建的同一提交根目录运行下面的合成对照。先激活装好上游 Python 依赖的环境，让 `git-lfs` 在 PATH 中可见。每次运行会新建结果目录，子目录各保存 `result.json` 与 `settings.md`。

```bash
PYTHONPATH="$PWD" python - <<'PY'
from dataclasses import replace
from pathlib import Path
from subprocess import run
from tempfile import mkdtemp

from evaluation.serving.experiments.experiment_manifest import load_experiment_manifest
from evaluation.serving.experiments.experiment_plan import materialize_cpu_simulation_plan

root = Path.cwd()
manifest = root / "configs/evaluation/experiments/cpu_qwen3_conformance_example.json"
cell = load_experiment_manifest(manifest, project_root=root).cells[0]
logs = root / "experiment_logs"
logs.mkdir(exist_ok=True)
study = Path(mkdtemp(prefix="study-inner-", dir=logs))
for limit in (2, 1):
    case = replace(cell, options={**cell.options, "max-requests": limit})
    output = study / f"cap-{limit}"
    output.mkdir()
    plan = materialize_cpu_simulation_plan(case, output)
    run(plan["command"], check=True)
print(study)
PY
```

第一篇论文可以用三张图回答这些问题。同卡数下部署排序随突发性或 KV 余量翻转的区域图检验选型。逐机制消融后的 P99 与 regret 变化检验解释。达到同等实测 goodput 所消耗的 GPU·h 曲线检验测量成本。三组实验在选策略前封存。
