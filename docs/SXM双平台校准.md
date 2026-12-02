# H20 SXM 141GB 与 H100 SXM 80GB 校准手册

2026-12-03，固定 Qwen/Qwen3-4B、BF16、vLLM 0.11.0 V1、TP2、PP1、同步 eager。每次作业占用同一台 Linux 服务器上的两张同型号物理卡。日期标记本工程验核日。

## 核心结论

【已证实事实】两种目标都有独立的实体识别、算子采集、独立形状验证、服务回放和新负载预测入口。每个目标运行 303 个训练形状及 166 个不相交的留出形状。成本表仅消费训练集。四份服务轨迹按 custom AllReduce 的开关与训练/评估角色组合，另采两份关闭观察钩子的客户端对照。CPU 验证已覆盖这些数据路径。本版本两种目标的真机测量次数均为零。[型号清单](../config/sxm-targets.json) · [两种卡的离线对照](../evidence/sxm/fixture-comparison.json)

| 目标 | 实体与容量识别 | 可用于解释、待采集的量 |
|---|---|---|
| H20 SXM5 141GB | 驱动产品表 H20-3e，PCI vendor:device `10de:232c`，NVIDIA 文档列出 HGX H20 141GB HBM3e | 逐 rank 采 SM、CUDA 可见容量、可用 L2 字段、时钟、温度和实际服务时间。厂商带宽字段留空 |
| H100 SXM5 80GB | 驱动产品表 H100 80GB HBM3，`10de:2330`，SXM5 | NVIDIA HGX 表列出单 GPU HBM3 峰值 3.35 TB/s。校准表使用本节点采得的时间 |

两种卡均校验计算能力 9.0、名称与 PCI 产品 ID，并按物理总线把驱动信息对应到 rank。容量采用宽容差，涵盖十进制标称、二进制显示以及驱动保留。产品 ID 独立区分 H20 96GB、H100 PCIe、NVL 和 H200。记录 GPU UUID 和双向 peer access，具体链路由节点拓扑与 NCCL 路径确定。[NVIDIA SXM 型号表](https://docs.nvidia.com/ai-enterprise/release-4/latest/infra-software/vgpu/features.html) · [NVIDIA 驱动 PCI 表](https://download.nvidia.com/XFree86/Linux-x86_64/595.84/README/supportedchips.html) · [NVIDIA H20 141GB 说明](https://docs.nvidia.com/590trd1-trusted-computing-solutions-release-notes.pdf) · [NVIDIA HGX 组件规格](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html)

## 计算架构

| 可执行的测量与模型 | 解释边界及验收 |
|---|---|
| 按实际 TP2 权重分片定价 QKV、O、gate/up、down、LM head 的 BF16 GEMM。短 decode 从 M=1 起，长 prefill 覆盖到 4096。用目标 wheel 的 Q/K RMSNorm、残差加归一化、RoPE、SwiGLU、KV 写入和 paged FlashAttention | 保存每 rank 的原始 CUDA 样本和 host submit。主机窗口含 Python 调用与流依赖提交；GPU 事件覆盖带依赖的执行区间。两段可能重叠，不能直接相加。train/holdout 各起独立的两进程组 |
| Qwen 单步遍历 36 层。每层 16 个本地 Q heads、4 个本地 KV heads、head dim 128。首层独立归一化和余下含最终归一化的 fused add/RMS 均按实际调度 token 数定价。最后按选中的行估计 LM head | 混批逐请求保留 Q、可见 KV 和阶段，报告 exact、layout_interpolate 和 layout_work_scaled。只有其余长度一致时才沿一条 KV 轴插值；其余形状按因果注意力对数缩放。与旧平均模型用同一份留出计时比较。单阶段批次仍使用工程原有近似。模型未逐条模拟 SM 发射、寄存器或 L1 |
| 基础模型逐 rank 累加，再选关键 rank。增强模型使用同一个 arm 独立训练轨迹的服务内通信与分相位残差。支持给全新到达流定价 | 两个模型都在另一条服务轨迹上评估。基础模型近似串行执行；launch 抖动、embedding、采样、库内部算法、未覆盖的融合及并发都会进入剩余误差。服务残差可能抵消算子误差，两个结果并列保留 |

基础模型运行在固定 Uni³Sim 的原生单池事件循环中，设备价格来自本工程的逐算子表。原版硬件 YAML 和 kernel dataset 目录保留各自来源。部署后生成的 `profile.json` 才包含该节点实际价格。位置相同的 H200 价格不能为这两种卡的预测提供实测依据。[算子模型](../uni3sim_pro/sxm_model.py) · [GPU 实验实现](../uni3sim_pro/sxm_probe.py) · [vLLM 固定源码](https://github.com/vllm-project/vllm/tree/b8b302cde434df8c9289a2b465406b47ebab1c2d)

## 存储

| 对象 | 本轮实现与解释 |
|---|---|
| HBM 与 L2 | GPU SM kernel 在两档工作集上读写，每个向量有独立缓冲区。计时路径输出逻辑读/写字节与有效 GB/s。可选 Nsight Compute 诊断在每个 rank 单独对热工作集、流式工作集、decode、prefill 和 O 投影采集 DRAM 读写字节、L2 hit/miss sectors。跨 kernel 的命中率按总 sector 加权 |
| CPU 与 GPU KV | 每 token、每 rank 的逻辑字节为 2 × 36 × 4 × 128 × 2 = 73,728，16-token 块为 1,179,648 字节。测 pinned H2D、D2H、并发双向，以及 D2H 加 GEMM。单项和并行项比较同一 rank、同一传输大小；保留负收益 |
| TP2 服务 offload | 单独的淘汰/前缀复用负载使用 vLLM OffloadingConnector，监听实际 swap 调用与 copy stream。用请求、rank、job 与字节关联，核对两片数据；每个 rank 的 copy 与 runner 共用该设备的时间原点。逐 rank 交集是 runner 时间窗重叠量，包含等待，不直接解释为遮蔽的纯计算时间。跨 rank 的汇总单位为 rank·ns |
| 八类介质 | 此次双卡直接约束 HBM 以及主机 DMA 链路。DDR/LPDDR 的颗粒和 NUMA 控制器、SRAM 宏、3D DRAM 封装与热、HBF 器件参数、NAND 读重试和 SSD FTL/GC 尾部仍依赖对应平台的独立数据。工程保留八类参数化事务模型与来源 |

Nsight 是单独的 profiling 作业，保存原始 CSV、版本和 UUID。计数器可用性和权限由计算节点决定。当前计数器作用域是选定的孤立 kernel；真实服务每个 token 的全设备 HBM 流量、采样窗口的其他 CUDA 客户端和后台内存活动仍需独立剖析。[计数器采集](../uni3sim_pro/sxm_counters.py) · [NVIDIA Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) · [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [八类介质及依据](存储模型.md)

## 互连

【已证实事实】集群路径先单测原图三种 BF16 消息，服务内再对训练阶段出现的其他通信大小补测。每个留出步骤记录各 rank 的输入、输出、dtype、外层区间、内层区间、实际 dispatch。三种原图消息、外层布局余量、独立微基准和 H200 包级参考分别保留来源。在 H20/H100 结果中 H200 包级真机误差字段为空。[三消息与布局审计](TP2校准与H20迁移.md) · [通信归因](../uni3sim_pro/tp2_analysis.py)

诊断 AllGather 时，先核对每 rank 输入字节和两倍的输出字节、axis、contiguous、调用次数和后端。看 `allgather[].service_inner_minus_micro_pct` 判断服务内核相对于独立 NCCL 的变化，再看同一慢 rank 的 `outer_minus_inner_same_rank_p50_ns`。root gather 有单独字段。服务实际命中 custom 的调用数在 `arms.{on,off}.dispatch`；使能开关只允许对应派发。额外微基准比较 logits AG 与固定 M=16 的 O 投影并发，以及双 rank 同时发送/接收 KV 块。并发的有效收益为同 rank 两项孤立时间的和减去并行窗口。跨节点 P/D、NVSwitch 多跳、PP/EP 和多流大规模拥塞仍需独立拓扑实验。

## 在两个集群节点依次复现

在两套集群都可访问的工程根目录运行。CPU 环境的离线依赖随包提供，Linux GPU 环境的 NVIDIA 驱动、CUDA 版 vLLM wheel 与固定模型权重需在集群准备。Slurm 的分区名依站点配置填写。

```bash
python3.11 scripts/bootstrap.py
python3.11 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install -r config/vllm-calibration-requirements.txt
.venv-vllm/bin/python -m pip check
.venv-vllm/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")'
```

先核对目标配置和 CPU 数据链。每次选择新的输出路径。

```bash
bash scripts/calibrate-sxm.slurm plan h20-sxm-141gb runs/plan-h20.json
bash scripts/calibrate-sxm.slurm plan h100-sxm-80gb runs/plan-h100.json
bash scripts/calibrate-sxm.slurm smoke h20-sxm-141gb runs/cpu-h20
bash scripts/calibrate-sxm.slurm smoke h100-sxm-80gb runs/cpu-h100
.venv/bin/python -m uni3sim_pro sxm compare --h20 runs/cpu-h20/sxm-report.json --h100 runs/cpu-h100/sxm-report.json --out runs/cpu-pair.json
```

单节点两卡、每种 SKU 各一轮。分别在对应集群提交；若须指定 GPU feature 或 GRES 型号，按站点配置在 `sbatch` 增加选项。无 Slurm 的双卡专用节点可将 `sbatch --wait --partition=...` 改为 `bash`，保持同一脚本、参数和双卡可见性。

```bash
sbatch --wait --partition="$H20_PARTITION" scripts/calibrate-sxm.slurm live h20-sxm-141gb runs/h20-01 --with-offload
sbatch --wait --partition="$H100_PARTITION" scripts/calibrate-sxm.slurm live h100-sxm-80gb runs/h100-01 --with-offload
.venv/bin/python -m uni3sim_pro sxm compare --h20 runs/h20-01/sxm-report.json --h100 runs/h100-01/sxm-report.json --out runs/sxm-01.json
```

具备 `ncu` 和 GPU performance-counter 权限时，在上述两次提交各追加 `--with-counters`。它在同一节点同一对 UUID 上执行，保存十份原始 CSV 和 `counters/counters.json`。额外诊断成功后输出 `sxm-report-with-diagnostics.json`。基础实验先落盘；收集特定 DMA 方向失败时保留 `eviction/capture.json` 与失败原因。默认 warmup=5、repeats=20。默认到达流为 8 个不同长度、不同到达时刻的请求，最长输入 2048、输出 8–24 token。峰值压力、长文本服务 SLO 与 P99 需要相应流量实验。

独立重算和新负载预测可直接读取训练数据与封存轨迹。

```bash
.venv/bin/python -m uni3sim_pro sxm fit --train runs/h20-01/train.json --holdout runs/h20-01/holdout.json --out runs/h20-refit.json
CUDA_VISIBLE_DEVICES='' .venv-vllm/bin/python -m uni3sim_pro sxm replay --profile runs/h20-refit.json --run runs/h20-01/serving --backend vllm --out runs/h20-replay.json
.venv/bin/python -m uni3sim_pro sxm predict --profile runs/h100-01/profile.json --workload config/qwen-tp2-plan.json --backend conformance --out runs/h100-new.json
```

`predict` 接受显式 prompt token IDs、到达时间和指定输出长度，以确定性占位 token 驱动 resident 调度。返回虚拟引擎端点、逐请求 token/步骤、逐算子分项及可用的 InferenceX、MLPerf 口径。没有执行文本生成或质量测试。服务回放的输入取自真实评估轨迹，可对照实际 token 序列。

## 读结果并决定下一步

本版的固定输入、Linux 离线 wheel 和模型准备、三种消息归因、无钩子误差及选型命令见[离线对照手册](离线双卡对照.md)。[本版完整测试](../evidence/tdd/paired-full-tests.log) · [最新 CPU 证据](../evidence/sxm/README.md)

【已证实事实】12 月 2 日版在 macOS arm64 工作区运行了 140 个测试，全部通过。另用 PyTorch 2.8.0/Gloo 在两个本地进程执行 5 类数值检查。将上述默认 8 请求到达流交给 CPU ConformanceBackend 与 H20 夹具价格表，得到 56 个调度步骤和 128 个输出 token。分散到达的负载保留 MLPerf Offline 的场景不适用标志。两套完整示例已随包提供。[本地完整测试](../evidence/tdd/sxm-full.log) · [双平台逐 rank 示例与数字说明](../evidence/sxm/README.md)

| 输出 | 优先检查 |
|---|---|
| `train.json`、`holdout.json`、`profile.json` | 物理 GPU、boot ID、CUDA/NCCL/torch、SM 数、时钟、rank 样本。查看 holdout 每个算子的有符号偏差与 MAPE，按形状区分内插和外推 |
| `serving/{on,off}-{train,eval}/` | 客户端首末 token、实际 issue、两个 rank 的批成员、CUDA 段、collective 序列。归因异常时从第一个偏离步骤回查原始记录 |
| `sxm-report.json` | `arms.*.cost_models.{operators,service_adjusted}` 分别输出固定批次 locked_profile 与自由调度 free 相对独立客户端的误差。TTFT/TPOT 的单位为 ns，吞吐为系统 output tok/s，并报告每张分配 GPU 的 tok/s；比较百分数以观测端点为分母 |
| `eviction/kv.json` 与 `counters/` | 逐 rank 核对 D2H、H2D 非零、逻辑页数以及实际 copy 时间。按需对照热/流式工作集的 DRAM 读写和 L2 比例。没有捕获的物理指标留空 |
| 两机的 `sxm-01.json` | 只比较匹配模型、精度、调度参数和逻辑请求计划的两次实验。记录实际 issue 的差异、逐请求输出一致性、驱动、拓扑、NCCL 环境等差异。H100/H20 原始比值为整个平台比值，延迟和吞吐方向相反 |

【行业共识】小样本 P99 对请求构成和抖动敏感。建议在每个平台重复至少 5 个独立成对作业，另设未参与调参的服务负载，按作业而非 token 估计不确定性。算子微基准的 warmup 和 repeats 不等于独立服务重复。

【推测性观点／建议验收线】可先将主要算子、可比消息与固定回放的目标误差设为 10%，自由调度设为 15%；这些是待验证的研究目标。若短消息超线，先看启动和派发。若基础模型差而服务残差校正后合格，保留两个结果，继续定位代偿。若 fixed 已准而 free 偏离，优先检查首个分批分歧、调度准入、KV 容量、真实到达抖动及排队。若两卡服务结论矛盾，先看时钟、拓扑与实际 custom 命中率。只有在新的服务形状和并发上仍通过验证后，再将此节点 profile 用于设计空间搜索。官方 MLPerf 提交另需 LoadGen、规定场景、数据集和质量验证。[指标实现与参考](../uni3sim_pro/metrics.py) · [源与第三方材料](../THIRD_PARTY.md)
