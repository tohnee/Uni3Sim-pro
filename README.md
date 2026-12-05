# Uni3Sim-pro

**2026-12-05 TP8 三档采集扰动与独立验证。** 对 DeepSeek-1017 和 Qwen4 以同一计划轮换无钩子、轻量调度采集和完整逐 rank 采集。新增首批队列与预算快照、通信定价样本排除审计、训练期参数选择与独立无钩子留出。36 个 CPU 会话已运行，修正了旧回环两组 worker 工作不对称的问题。Qwen4 轻量参数改善延迟预测，吞吐误差仍扩大。真实 GPU 扰动待测。[一键运行](docs/三档采集复现.md) · [回归归因](docs/采集扰动与留出误差.md) · [首批队列](docs/首批队列与预算.md) · [通信审计](docs/消息定价样本审计.md) · [CPU 结果与日志](evidence/tp8-perturbation/README.md) · [公开下载](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.05-tp8-perturbation)

**2026-12-05 TP8 一键校准与独立留出。** 一个作业在同一 SKU 上顺序采 DeepSeek-1017 和 Qwen4，记录服务端请求接纳，验收小消息派发、独立内核轨迹和长提示选块与路由。按模型和 custom AllReduce 开关分别训练，参数冻结后才启动留出，用无钩子客户端比较原始与校准后的 TTFT、TPOT、吞吐误差。已验证 CPU 八进程全流程与两种 SKU 的启动计划，真实 GPU 精度待测。[一键集群命令](docs/一键校准.md) · [接纳与分歧](docs/请求接纳与分歧.md) · [观测验收](docs/观测验收.md) · [拟合方法](docs/拟合与独立留出.md) · [原始日志和结果](evidence/tp8-calibration/README.md) · [完整下载](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.05-tp8-calibration)

**2026-12-05 八卡逐 rank 服务观测。** DeepSeek-1017 与 Qwen4-35B-A3B 的纯文本 TP8 路径关闭投机，可采小消息实际派发、主机查表与计算的流区间，选批采集内核轨迹。Qwen 增加逐 token 选块与专家 ID，支持在覆盖完整时进行条件回放。报告区分固定逐批误差、自由首个分歧和独立无钩子客户端。八进程 CPU 回环、Gloo 和源码测试已通过，两款卡的实际派发与性能待测。[H20×8/H100×8 命令](docs/逐rank集群复现.md) · [采集点](docs/逐rank采集.md) · [QSA 与 MoE](docs/Qwen4选块与路由.md) · [诊断口径](docs/逐rank回放诊断.md) · [原始记录与结果](evidence/rank-observation/README.md) · [下载](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.05-rank-observation)

**2026-12-05 统一状态与依赖时间线。** DeepSeek-V4.1-Flash-1017 的 CSA2 共享 KV、主机 Engram 和逐条通信，以及 Qwen4-35B-A3B 的 GDN、QSA、主机 n-gram 和 MoE 已接入同一资源调度器。纯文本，关闭投机解码。CPU 已验证 TP4/TP8 固定与自由回放、长提示、主机压力和 TP8 包级通信。H20/H100 真机校准待执行。[架构综述 PDF](docs/Uni3Sim-pro技术架构综述.pdf) · [可检索原文](docs/Uni3Sim-pro技术架构综述.md) · [接口与同轨迹结果](docs/统一状态与依赖时间线.md) · [集群命令](docs/统一时间线离线复现.md) · [完整下载](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.05-state-timeline)

**2026-12-04 三项代码审计。** 报告给出 H20/H100 上机前应修的 Engram 每 rank 查表量、控制组输出配对和 TP2 时间校验，并复现八卡 AllGather 的候选排序反转。[审计结果、CPU 反例与验收顺序](docs/架构存储互联代码审计-2026-12-04.md)

**H20×8 / H100×8 的 DSpark 主机 Engram 校准**已提供离线一键作业，按 rank 记录目标计算、采样与草稿阶段，并把逐轮逻辑 KV 游标与客户端收到的 token 对齐。两款卡分别做训练和独立留出，保留无观察钩子客户端对照。CPU 合成与回环证据已归档，GPU 性能待测。[请求级 TPOT 分解与一键命令](docs/Hopper八卡DSpark校准.md) · [工程下载](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.03-dspark-hopper)

**DeepSeek-V4.1-Flash-1017 已支持 DSpark 投机解码对照。** 固定到达、prompt 和输出预算，在每个开关下分别执行固定回放和按 token 预算的自由调度。逐请求保留 drafter 回报、实际送验、接受前缀、首拒、bonus／补偿、最终交付及回滚游标。CPU 已运行 TP4/TP8、独立 HTTP 对照和概率验证器。GPU 上的接受率、物理 KV 状态及服务性能留待校准。[四组 CPU 结果](docs/DSpark四组回放.md) · [验证与回滚](docs/DSpark验证与回滚.md) · [四卡／八卡离线作业](docs/DSpark集群校准.md) · [完整工程下载](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.03-dspark)

2026-12-03，**DeepSeek-V4.1-Flash-1017** 已接入 TP4/TP8 纯文本、无投机解码回放。固定与自由调度共用逐请求 token 和到达时间，分别核算 prefill、decode、CSA2 共享状态、Engram 主机读取与 MoE 路由。在 CPU 验证了 4/8 进程微基准、跨 chunk 长提示和独立 HTTP 会话。H20/H100 的完整模型容量条件和待测性能列在集群手册中。[CPU 结果与复现](docs/DeepSeek-1017复现与评估.md) · [H20/H100 作业命令](docs/DeepSeek集群环境.md) · [整包下载](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.03-deepseek-1017)

2026-12-03，新增 **GLM-5.3-Flash 纯文本、无投机解码** 的 TP4/TP8 固定回放与自由调度，分别建模 KDA、稀疏 MLA、MoE 专家路由。CPU 已验证四/八进程数值通信及 HTTP 请求到调度回放的完整链路。H20 141GB ×4/×8、H100 80GB ×8 提供完整模型作业，H100 ×4 提供微基准。H20/H100 的实际性能待测。[集群命令与判读](docs/GLM-5.3-Flash校准.md) · [CPU 验证证据](evidence/glm) · [导入实测专家路由](docs/GLM路由导入.md) · [DeepSeek-V4.1-Flash 第二阶段](docs/DeepSeek-V4.1-Flash二阶段.md)

## Qwen3-4B 双卡校准

Uni3Sim-pro 为 Qwen3-4B BF16 服务建立可复现的计算、KV 存储与互连实验。当前版本支持 **NVIDIA H20 SXM5 141GB** 和 **NVIDIA H100 SXM5 80GB** 独立校准。2026-12-03 版为每种卡提供 303 个训练形状和 166 个独立留出形状。混批按每个请求的 Q/KV 长度定价；冷 KV 按 rank 恢复。两卡在相同到达轨迹上比较新旧模型、固定与自由调度、custom AllReduce 开关及无钩子客户端的 SLO 选型损失。当前两种 SKU 的 CUDA 实测会话数均为零。[离线双卡运行与选型验收](docs/离线双卡对照.md) · [两款硬件的校准对象](docs/SXM双平台校准.md) · [公开版本和完整下载包](https://github.com/tohnee/Uni3Sim-pro/releases)

```bash
python3.11 scripts/bootstrap.py
bash scripts/calibrate-sxm.slurm smoke h20-sxm-141gb runs/cpu-h20
bash scripts/calibrate-sxm.slurm smoke h100-sxm-80gb runs/cpu-h100
.venv/bin/python -m uni3sim_pro sxm compare --h20 runs/cpu-h20/sxm-report.json --h100 runs/cpu-h100/sxm-report.json --out runs/cpu-pair.json
```

按离线手册准备 GPU 环境和固定权重后，用同一个全 token 到达文件在两组队列依次执行。可在有 Nsight Compute 权限时追加 `--with-counters`。

```bash
cp evidence/sxm/paired-workload.json runs/paired-arrivals.json
sbatch --wait --partition="$H20_PARTITION" scripts/calibrate-sxm.slurm live h20-sxm-141gb runs/h20-01 --workload "$PWD/runs/paired-arrivals.json" --with-offload
sbatch --wait --partition="$H100_PARTITION" scripts/calibrate-sxm.slurm live h100-sxm-80gb runs/h100-01 --workload "$PWD/runs/paired-arrivals.json" --with-offload
.venv/bin/python -m uni3sim_pro sxm select --session runs/h20-01/sxm-report.json runs/h100-01/sxm-report.json --quantile 90 --ttft-ms "${TTFT_MS:?}" --tpot-ms "${TPOT_MS:?}" --out runs/slo-01.json
```

## 既有 TP2、存储与包级实验

2026-12-02 发布的调度、存储与互连实验也随包提供。固定版本的 Uni³Sim 在 CPU 上执行 Qwen3-4B 的原生模型图，输出逐请求事件与 InferenceX、MLPerf 口径的指标。工程包含冷 KV 升迁、vLLM 单卡采集、H200 TP2 通信替换与超节点包级仿真。

基础 TP2 实验包括三种参考通信消息、动态形状补测和 custom AllReduce 成对实验。已验证两进程 rank 日志、HTTP 流式 token、固定回放与自由调度。按模块给出的完成度、测量缺口和下一步见[架构、存储和互连审计](docs/架构存储互连审计.md)。Linux GPU 环境安装、留出实验及输出字段见[TP2 校准与 H20 迁移](docs/TP2校准与H20迁移.md)。

```bash
python3.11 scripts/bootstrap.py
bash scripts/calibrate-tp2.slurm smoke h200 runs/tp2-fixture
.venv/bin/python -m uni3sim_pro tp2 transport-smoke --target h20 --out runs/tp2-http
bash scripts/calibrate-tp2.slurm plan h20 runs/h20-plan.json
# 准备好手册中的 GPU 环境和固定权重后，在 H20 队列提交
sbatch scripts/calibrate-tp2.slurm live h20 runs/h20-pair-01
```

此前的互连实现包含消息级误差归因、38,880 个设计点的代理搜索及候选复核。单卡 A800 的历史实验及原始研究资料仍可独立复现。[互连实验](docs/互连实现与系统评估.md) · [调度与存储实验](docs/验证结果.md) · [研究设计](research/Uni3Sim-评估与研究方案.md)

## Qwen3-4B TP2 与 ProtoBridge 互连

在解压后的工程根目录运行。构建要求 CMake ≥3.20 和 C++ 编译器。若环境尚无 CMake，安装依赖的命令见[互连复现说明](docs/互连实现与系统评估.md)。

```bash
python3.11 scripts/bootstrap.py
export PATH="$PWD/.venv/bin:$PATH"
python scripts/build_interconnect.py --jobs 6
python -m uni3sim_pro simulate --interconnect config/interconnect-h200.json --network-backend packet --out runs/qwen-tp2
python -m uni3sim_pro fabric sweep --run evidence/interconnect/qwen-roofline --grid config/interconnect-grid-small.json --scope all --out runs/fabric-small
```

## vLLM 单卡校准

本版增加 Qwen3-4B BF16 的 vLLM 0.11.0 采集器。它将客户端首末 token、调度器批次、CUDA 计算流计时和 CPU↔GPU KV 搬运按请求及步骤关联。报告使用同一条轨迹比较固定批次与自由调度，输出逐请求误差、P90/P99、吞吐差值、首个分歧 batch 和校准形状覆盖率。macOS 上已跑通本地 HTTP 采集、Uni³Sim 回放及测试，Linux NVIDIA 真机数据待采。集群依赖、实验设计和已知边界见[单卡校准手册](docs/vLLM-单卡校准.md)，可直接检查[可手算轨迹的报告](evidence/calibration/fixture-report.json)和[本地采集样例](evidence/calibration/loopback-capture.json)。

```bash
python3.11 scripts/bootstrap.py
bash scripts/calibrate-vllm.slurm smoke runs/first-smoke
```

## 从源码启动复现实验

在解压出的 `Uni3Sim-pro` 目录运行。需要 CPython 3.11、Git、Git LFS、C 编译器，以及用于 LoadGen 复核的 C++17 编译器。随包提供 macOS 14+ arm64 和 Linux x86_64（glibc 2.27+）的 Python wheels；本次执行环境为 macOS arm64。所有下列实验使用本地文件。

```bash
python3.11 scripts/bootstrap.py
.venv/bin/python -m uni3sim_pro simulate --cap 2 --out runs/cap2
.venv/bin/python -m uni3sim_pro simulate --cap 1 --out runs/cap1 --keep-raw
.venv/bin/python -m uni3sim_pro simulate --cap 1 --storage HBF --policy once --out runs/hbf-once
.venv/bin/python -m uni3sim_pro simulate --cap 1 --storage HBF --policy each-decode --out runs/hbf-each
.venv/bin/python -m unittest discover -v
```

bootstrap 校验并恢复两个锁定的 Git 树、324 个 LFS 路径，登记子模块，构建上游的 `lru_sim.so`，应用小范围调度补丁。Git LFS 在非标准路径时可传 `--git-lfs /absolute/path/to/git-lfs`。其他平台可在自行验证的 Python 3.11 环境中安装 [requirements.txt](requirements.txt)，再执行 `python scripts/prepare.py`。四条 simulate 命令的输出路径必须是新目录，便于保留前次实验。

每个运行目录有 `trace.json`（请求、各步、输出 chunk）、`scores.json`（三套计量）、`workload.json` 和 `run.json`（提交、模型、计时状态、步数和内核调用数）。带存储的运行还写入介质参数及逐笔读写日志。加 `--keep-raw` 可保留 `upstream-result/` 下的 Uni³Sim 原始产物。

## 定位调度与计量差异

以下命令直接使用随包实验，可在新运行完成前执行。原始基准对照会编译随包 LoadGen 源文件，调用其计量路径。

```bash
.venv/bin/python -m uni3sim_pro replay --trace evidence/qwen-cap1/trace.json --out runs/rescore.json
.venv/bin/python -m uni3sim_pro compare --left evidence/qwen-cap2/trace.json --right evidence/qwen-cap1/trace.json --out runs/difference.json
.venv/bin/python -m uni3sim_pro locked --trace evidence/qwen-cap2/trace.json --costs config/locked-costs.json --out runs/locked.json
.venv/bin/python -m uni3sim_pro replay --trace runs/locked.json --out runs/locked-scores.json
.venv/bin/python scripts/check_upstream_scores.py --trace evidence/qwen-cap1/trace.json --out runs/native-parity.json
.venv/bin/python -m uni3sim_pro reference --out runs/public-reference.json
```

自由调度重建批成员，固定回放保留批成员和 token 序列，仅替换指定步的耗时。真实引擎或客户端可生成相同的纳秒级 trace，显式区分发出请求、首个 choices、最后 choices、LoadGen 首 token 回调与最终完成。[接口、分位数和吞吐分母](docs/设计与计量.md)

## 运行存储事务

```bash
.venv/bin/python -m uni3sim_pro memory --medium HBF --input config/read-trace.json --out runs/hbf-reads.json
.venv/bin/python -m uni3sim_pro supply --medium HBF --mode joint --topology cascade --bytes 8192 --hot-bytes 4096 --out runs/joint.json
```

可选介质名见[八类配置](config/media.json)。`memory` 可给定地址、时间、大小与操作。`supply` 支持直接读取、升迁至 HBM、从 DDR backing 恢复及热冷字节联合供给，支持 peer/cascade。原生调度集成的受测模式是单池、深度 1 的冷 KV 升迁。每个参数的物理含义、案例基线、适用域和器件验证路径见[存储模型](docs/存储模型.md)。

## 工程索引

| 路径 | 内容 |
|---|---|
| [uni3sim_pro](uni3sim_pro) · [patches](patches) | 逐请求调度回放、基准评分、设备与多层存储实现，以及进入上游调度循环的补丁 |
| [scripts](scripts) · [tests](tests) · [config](config) | 准备源码、启动真实上游 CLI、原生评分差分、构建下载包、TDD 测试、设备和实验配置 |
| [sources](sources) · [wheels](wheels) | 两个固定提交的 Git 对象包、去重的 LFS 有效载荷、版本/散列锁、两种平台的依赖及原始评分代码。bootstrap 后可在 `upstream/uni3sim/` 编辑源码，在 `third_party/protobridge/` 检查对应子模块 |
| [evidence](evidence) | 四次 Qwen 原生运行的请求轨迹与分数、存储事务、官方基准复核、固定回放、官网 HBFrame 微轨迹，以及[红绿测试过程](evidence/tdd) |
| [研究方案](research/Uni3Sim-评估与研究方案.md) · [校订后的调研文章](research/Uni3Sim-技术调研校订版.md) | 公开证据、原文逐项修订、竞争基线、误差归因、分阶段研究与拟议论文验收条件 |
| [research/原始附件](research/原始附件) · [论文清单](research/papers.json) | 用户压缩包原文和 6 份图件的逐字节副本，以及给定目录 15 个 PDF 的原件、大小和 SHA-256 |
| [research/基准证据](research/基准证据) · [原始 API](research/inferencex-api) · [原始日志](research/official-logs) | InferenceX 的 16 行数据、5 份有日期的 API 响应、MLPerf 的 3 个正式案例、历史 CPU 对照与图 |
| [互连实现与系统评估](docs/互连实现与系统评估.md) · [运行证据](evidence/interconnect) · [第三方来源](THIRD_PARTY.md) | 原生包级后端、白盒代理、H200 TP2、跨协议执行、介质共享链路与两阶段选型 |

本地修改后用 `python3.11 scripts/package.py --out ../Uni3Sim-pro-local.zip` 重新封装已纳入工程的文件。如在上游工作树改代码，应先将差异纳入 `patches/`，同步准备脚本和测试，或更新源码包及锁。下载包根部的 `MANIFEST.sha256` 列出每份发布文件；在解压后的项目根目录可执行 `shasum -a 256 -c MANIFEST.sha256`。旁置的 `.zip.sha256` 校验整个压缩包。
