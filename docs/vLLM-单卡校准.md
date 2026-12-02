# Qwen3-4B 单卡 vLLM 校准与调度误差归因

## 核心结论

【已证实事实】截至 2026-12-01，工程已具备一条从 vLLM HTTP 客户端、V1 Scheduler 和 GPU worker 到 Uni³Sim 自由调度报告的采集与回放路径。本地验收环境为 Apple M1 Pro、macOS 26.5.1、CPython 3.11。已运行真实本机 HTTP 通信、原版 vLLM 的 EngineCore 单步调度和 offload 提交函数的隔离测试、Uni³Sim 事件循环，以及可手算的确定性回放。所有随包校准轨迹均标记为 `synthetic_fixture`。NVIDIA 单卡上的权重执行、CUDA 事件与实测误差列在文末。[测试日志](../evidence/tdd/calibration-full.log) · [本机 HTTP 采集](../evidence/calibration/loopback-capture.json)

工程采用 Qwen/Qwen3-4B 的固定 revision、BF16、TP1、PP1、单池、同步调度、eager、单请求一条 completion。CUDA 运行和 Uni³Sim 控制面均选择上游 Qwen 配方对应的 vLLM 0.11.0。计算流的计时和 KV 搬运计时都保留原始事件。在同一评估轨迹上，先冻结真机批成员和顺序，再让原生调度器逐步决定下一批，两种模式消费相同的请求抵达时间、输入和输出 token 序列。[Qwen 权重提交](https://huggingface.co/Qwen/Qwen3-4B/commit/1cfa9a7208912126459214e8b04321603b3df60c) · [vLLM 源码](https://github.com/vllm-project/vllm/tree/b8b302cde434df8c9289a2b465406b47ebab1c2d) · [回放代码](../uni3sim_pro/calibration.py)

## 支撑证据

### 从原始事件到指标

| 对象 | 保存的字段或观测点 | 可以回答的问题 |
|---|---|---|
| 客户端请求 | 计划抵达、实际 HTTP 发出、首末有 choices 的 SSE 帧、每个含 token 的帧及完整 ID、usage、收到 `[DONE]`，均有单调时钟时间 | 第一个实际 token 与第一个 choices 是否同时到达，是否有空帧、合并 token 或迟发请求 |
| 调度器 | `schedule` 前的时刻、`SchedulerOutput` 中新增及缓存请求、步前上下文、每个请求被分配的 token 数、`update_from_output` 返回的新 token 与输出释放时刻 | 这一步做了哪些请求，是否出现分块 prefill，哪一步产生首 token、末 token |
| GPU runner | worker 执行的主机起止时间，同一 CUDA 计算流上成对的 Event，实际 attention backend | 固定批次的设备区间有多长，和 scheduler 端到端步时相差多少 |
| KV offload | 原版 OffloadingConnector 的请求与 job ID、提交步骤、H2D/D2H、原生 swap 的 payload 字节、拷贝流上的 CUDA 起止和耗时 | 哪个请求触发搬运，拷贝区间和计算流区间有多少重叠 |
| 运行配置 | 权重 revision、vLLM 源文件指纹、GPU 名称与 UUID、Torch/CUDA/驱动、块数与大小、batch 上限、实际 attention 类、启动参数、安装包版本、`nvidia-smi -q` | 训练、验证和观测开销对照是否在相同设备和配方上执行 |

客户端把整数 prompt IDs 发给 `/v1/completions`，请求返回整数 token IDs。通过 `X-Request-Id` 和 vLLM 的 completion 子请求规则对接 scheduler，逐个核对输出 token 的身份、顺序和释放先后。一个 SSE 帧包含多个 token 时，它们共享该帧的接收时刻。主机两端使用同一 boot 下的单调时钟，回放取每个请求的实际发出时刻。CUDA 事件共用设备侧起点，CUDA 横轴与主机绝对纳秒各自保存。[HTTP 采集代码](../uni3sim_pro/vllm_client.py) · [官方 streaming completion](https://github.com/vllm-project/vllm/blob/b8b302cde434df8c9289a2b465406b47ebab1c2d/vllm/entrypoints/openai/serving_completion.py) · [PyTorch CUDA Event](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.Event.html)

计算步使用同进程 uni executor 观察，正常步通过 Event.query 回收完成事件。初始锚点在预热前同步，用新请求作结束标记后再同步排空已提交的事件。计算流区间可含等待、流水空隙和 CPU 提交间隔。KV 只计算原生 offload 的 `swap_blocks`，每次增加映射行数 × 源张量第 0 维 stride × element_size，覆盖对齐填充以及分开的 K、V 和各层。每个 job 的成对事件覆盖首次 copy 提交至末次 copy 后的流位置，另行求拷贝区间的并集和与 runner 的交集。后台提交保留 request 和原始 step ID。[采集钩子](../uni3sim_pro/vllm_hooks.py) · [原版 offload worker](https://github.com/vllm-project/vllm/blob/b8b302cde434df8c9289a2b465406b47ebab1c2d/vllm/v1/kv_offload/worker/cpu_gpu.py)

### 同一轨迹上的六组分数

下表为 2 个请求、4 个输出 token 的确定性测试。第一个请求的客户端首末 token 分别出现在 4.5 和 6.5 ms，第二个在 9.5 和 11.5 ms。两个请求同时发出，观测窗口长 12 ms。每个数字均可由随包原始事件重新算出。[原始轨迹](../evidence/calibration/fixture.json) · [完整结果](../evidence/calibration/fixture-report.json)

| 报告字段 | 怎样得到这组结果 | P90 TTFT（ms） | P90 TPOT（ms） | 输出 token/s |
|---|---|---:|---:|---:|
| client | 客户端 choices 与完整计量窗口 | 9.00 | 2.00 | 333.33 |
| locked_host | 固定批成员，使用真实形态的主机步起止与释放事件 | 8.50 | 2.00 | 363.64 |
| locked_gpu | 固定批成员及观测空闲，使用评估轨迹逐步的设备耗时 | 5.70 | 1.00 | 571.43 |
| locked_profile | 同样的批成员和空闲，用拟合出的批次耗时 | 5.70 | 1.00 | 571.43 |
| locked_no_idle | 仍固定批成员，移除额外空闲，保留请求抵达约束 | 4.70 | 1.00 | 666.67 |
| free | Uni³Sim 根据抵达时间、容量和当前时钟重新组批 | 2.00 | 1.00 | 1,333.33 |

以“回放减客户端”为误差方向，P90 TTFT 的总差为 −7.00 ms。顺序替换端点、主机步时、拟合步时、额外空闲和组批策略，分别贡献 −0.50、−2.80、0、−1.00、−2.70 ms。自由调度的第 0 批把两个请求一起调度，两步均使用近邻形状，固定批的四步均精确命中。这个例子同时暴露了组批变化和校准样本缺口。各差值是给定替换顺序的数值分解。特别是最后一项会受到未覆盖形状的估时影响，不能单独解释为调度算法的性能收益。[误差分量和首个分歧批](../evidence/calibration/fixture-report.json)

GPU 步时模型用每个成员的阶段、步前上下文和调度 token 数建立批次签名，精确签名取训练样本中位数。未覆盖时依次匹配阶段构成、成员数、调度工作量和上下文，报告记录所选来源。自由调度在 Uni³Sim 单池事件循环内调用步时模型，返回值会改变随后的队列与准入。报告保存 `replay_input_sha256`、每步匹配、首个批成员与形状分歧、每个请求的 TTFT/TPOT 差和 P90/P99，以及逐步预测残差。仅提供一份 capture 时报告标为 `same_run_diagnostic`。独立运行训练和评估且配置一致时标为 `separate_run`。集群脚本默认执行后者。[回放与校准](../uni3sim_pro/calibration.py)

InferenceX 口径使用实际发出时间到首个 choices 的 TTFT，TPOT 为首末 choices 时间差除以输出 token 数减一，输出吞吐以完整客户端窗口为分母。仿真端使用窗口开始到末次虚拟输出释放，端点差单列，分位数用线性插值。逐请求诊断还保留首末实际 token 的时延。MLPerf Server 的首 token 和完成回调、计划发出时间及吞吐终点有独立语义。此次 HTTP 采集缺少 LoadGen 回调，报告仅核算 InferenceX 口径及实际 token 指标。已有 LoadGen C++ 对照和原始 InferenceX 评分差分仍随包提供。[计量定义](设计与计量.md) · [固定版本 InferenceX 评分代码](https://github.com/SemiAnalysisAI/InferenceX/blob/d17e64670ea106a198b2e821ccf63bc4fc5505da/inferencex-e2e/infx/bench_serving/benchmark_serving.py) · [原版评分差分](../evidence/native-score-parity.json)

### 发行包源代码核验

对 PyPI 的 vLLM 0.11.0 Linux x86_64 wheel 完整校验了 438,217,982 字节和 SHA-256，并读取 945 份 Python 文件逐一与其 RECORD 对比。用 Uni³Sim 的算法计算出的包散列为 `bbdb44417f74916986eb0ab4e24998bb6a222c6c2ef57db8a662d77bb14d7aea`，与其原先登记的发行物散列不同。Uni³Sim 固定的 27 个源文件以及采集钩子涉及的 13 个源文件均匹配。校准路径显式选择这个 PyPI 散列。测试以 sdist 和 6 份随包 wheel 差异文件重构完整 Python 树，修改其中一个字节即触发拒绝。运行时返回实际包指纹。[wheel 验证数据](../evidence/calibration/wheel-audit.json) · [适配补丁](../patches/vllm-pypi-wheel.patch) · [官方发行文件](https://pypi.org/project/vllm/0.11.0/#files)

## 真机验证边界

| 项目 | 已执行 | 待测或限制 |
|---|---|---|
| 采集协议 | 本机独立 HTTP 服务，3 个请求、12 个 token、12 条工作步。另测空 choices、合并 token、缺帧、ID 错配和跨时钟拒绝 | 实机 vLLM 权重加载、实际 stream 分帧、服务端与客户端延迟 |
| 调度及设备时间 | vLLM 原版 EngineCore.step 的调用顺序、Qwen 配置、CUDA 事件测试替身、Uni³Sim conformance 自由调度 | Linux 原生 vLLM Scheduler 的完整依赖执行、实际批序、CUDA 步时、计时代价；Nsight Systems 可复核 runner 和 DMA 区间 |
| KV 搬运 | 运行原版 offload 提交函数，用可控计时替身核对多层 payload 及归属；另测两条方向的字节公式与重叠并集 | resident、D2H 和 H2D 的实测次数、有效带宽、异步重叠及尾延迟。offload 作业要求两方向均出现正字节，缺少方向会留下原始 capture 并报失败 |
| 外推 | 同运行拟合、跨运行拟合、形状覆盖与首个偏差步均可复查 | 内置 3 或 4 个请求用于通路验收；重复同配方测量只能检验重复性，持续负载和长度分布需要独立留出工作负载 |
| 存储层次 | 真实采集路径限于 vLLM GPU KV 与 CPU offload 的逻辑 payload | 自由调度的 v0.11 控制面可按 token ID 重建 GPU 前缀缓存，CPU offload 的异步状态机和争用尚待建模。HBF、SSD 和 HBM 片上流量需要相应硬件计数器或设备实验 |

此版未输出硬件误差率或相对 InferenceX、MLPerf 的排名。在有实测之后，建议先对照 `observed_steps` 和 `coverage` 检查逐批耗时，再看 `first_shape_difference` 定位首个调度差异，最后解释客户端尾延迟。若压测重复性或插桩开销接近目标误差，应先取得多次配对运行的区间，再归因给模型或调度器。

## 复现与下一次单卡实验

### 本地 CPU 验收

从工程根目录运行，选择新的结果目录。需要 CPython 3.11、Git、Git LFS 及 C/C++ 编译器。bootstrap 使用随包源与 wheels。

```bash
python3.11 scripts/bootstrap.py
.venv/bin/python -m unittest discover -v
bash scripts/calibrate-vllm.slurm smoke runs/smoke-01
bash scripts/calibrate-vllm.sh plan runs/smoke-01/offload-plan.json --kv cpu-offload --cap 1 --blocks 10 --port 8201
```

`deterministic.json` 应复现上表。真实的本机 HTTP 发出与接收存在运行抖动，`wire/capture.json` 和 `wire-report.json` 核验请求 ID、token、调度与时序约束。GPU 观察由本机测试服务提供合成事件。TDD 红绿记录从 13 到 20，旧版回归一并运行。[TDD 记录](../evidence/tdd) · [工作流入口](../scripts/calibrate-vllm.slurm)

### Linux x86_64 NVIDIA 单卡

选用支持 BF16 和锁定 FlashAttention 后端的 GPU，并安装与锁定 CUDA wheel 兼容的驱动。先在集群共享工程目录准备环境。在计算节点禁网时，权重缓存和两个虚拟环境需要位于节点可见的共享存储。

```bash
python3.11 scripts/bootstrap.py
python3.11 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install -r config/vllm-calibration-requirements.txt
.venv-vllm/bin/python -m pip check
.venv-vllm/bin/hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
export HF_HUB_OFFLINE=1
sbatch scripts/calibrate-vllm.slurm live runs/qwen-resident-01
sbatch scripts/calibrate-vllm.slurm offload runs/qwen-offload-01
```

Slurm 脚本申请 1 节点、1 GPU，按站点添加分区和账号参数。提交时位于工程根目录即可，其他位置可设 `UNI3SIM_PROJECT` 为工程绝对路径。已分配单卡的交互会话可用 `bash scripts/calibrate-vllm.slurm live runs/qwen-resident-02`。resident 使用 16-token block、64 个 GPU 块、最多 2 条序列、每步 64 tokens。offload 设 10 个 GPU 块、64 个 CPU 块、最多 1 条序列，依次发送长度为 96 的 A/B/C/A 前缀以触发换出和取回。实际双向流量由采集器判定。GPU 虚拟环境独立于工程 CPU 仿真环境，pip 将校验下载的 GPU wheel。其他运行时依赖版本随每次采集写入 packages.txt。[resident 轨迹](../config/qwen-vllm-plan.json) · [offload 轨迹](../config/qwen-vllm-eviction.json) · [GPU 依赖](../config/vllm-calibration-requirements.txt)

每个作业依次启动三次独立服务，在同一张卡和相同配置上运行未插桩 control、training 和 evaluation，每次先完成一个排除在计量窗口之外的预热请求。然后在独立进程中以 Uni³Sim 的 vLLM CPU 控制面自由回放，写出 `report.json` 和 `observer-overhead.json`。后者为插桩相对对照的有符号差，单对运行仍包含运行间噪声。采集目录保留 `client.json`、`worker.jsonl`、`capture.json`、`run.json`、启动日志、GPU 信息和版本清单，control 只保存客户端与运行元数据。需要更大训练集或负载留出时，可分别指定 workload，并按如下方法分析已有结果。

```bash
bash scripts/calibrate-vllm.sh report runs/qwen-resident-01/analysis-repeat.json \
  --capture runs/qwen-resident-01/evaluation/capture.json \
  --train runs/qwen-resident-01/training/capture.json
bash scripts/calibrate-vllm.sh report runs/qwen-offload-01/analysis-repeat.json \
  --capture runs/qwen-offload-01/evaluation/capture.json \
  --train runs/qwen-offload-01/training/capture.json --require-copy D2H --require-copy H2D
```
