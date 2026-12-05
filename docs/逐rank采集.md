# 逐 rank 采集边界与 GPU 重叠判读

2026-12-05。**CPU 已验证采集点、数据协议和离线分析。H20×8、H100×8 的真实派发与重叠量仍待测。** 在[离线环境](统一时间线离线复现.md)下向 `scripts/unified-hopper.slurm` 添加 `--rank-capture`。每个模型采用独立会话，纯文本、同步 eager TP8、主机表，关闭投机与前缀缓存。观察组启用 [RankWorker](../uni3sim_pro/rank_worker.py)，控制组启动独立进程，使用原生 worker。

## 时钟和批次

[采集器](../uni3sim_pro/rank_capture.py)在每个 rank 第一次非空 `execute_model` 前查找已注册的进程组、模型与查表模块，安装局部包装函数。若缺少 TP 通信器、受支持的查表位置或计算位置则报错。每个非空执行序号从 0 开始，包括服务预热请求。Worker 与调度器另行按 session、批次序号和请求成员核对。每个 rank 独立创建 `observed/rank-N.jsonl`。异常退出可能留下不完整文件，应由合并校验拒绝。启动路径依据 [vLLM Worker](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py) 与 [V2 runner](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/model_runner.py)。观察器要求先执行 `execute_model` 再执行 `sample_tokens`。

| 字段 | 用途 |
|---|---|
| `session_id, model, revision, world_size, rank, device_uuid, batch_index` | 校验 rank 与批次身份 |
| `engine_version, torch_version, cuda_version, runner_class, engine_sources` | 记录当前实际版本和关键已装载 Python 模块源文件 SHA-256，可核对镜像是否漂移 |
| `members, runner_members` | 前者为调度顺序，后者为 V2 `InputBatch.req_ids` 执行顺序。逐请求核验 token 数，再按 runner 顺序关联 QSA 与专家记录 |
| `clock_domain, duration_ns` | 当前 rank 在当前批次的设备时钟，起点为调用 worker 前的 CUDA event，终点为采样返回后的 CUDA event。区间包含提交空洞、排队与钩子开销。成员映射、设备区间等不能替代主机调度与客户端收包时间 |
| `coverage` | 已安装的查表与计算位置，权重设备、锁页标志、初始 UVA 视图、启用融合 mHC 的层。权重锁页与视图可能由外部内存注册或惰性创建，空值表示此项无法由当前模块读取 |
| `events` | 每条含 kind、层、流、相对开始与结束 ns。接口未能定位层时为 null。事件在实际执行流上记录。复用计时对象，批末只同步终点，再解析设备时间。单位换算成 ns 后，精度仍受 CUDA event 分辨率约束 |

仅在相同 rank、同一批次的设备时钟内求交。跨 rank 可比较持续时间、最慢 rank 和消息序列。不要直接将不同 GPU 的时间戳相减，也不能将 CUDA 相对时间减去主机 monotonic 时间。回放和客户端比较以各自定义的起止点求持续时间。

## AR、AG 与主机取行

通信参考 [组协调器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/parallel_state.py)和 [CudaCommunicator](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/cuda_communicator.py)。在进程组 registry 中查找所有有效的多 rank 设备通信器，包括 TP 和可能独立的嵌入并行组。对 AR、AG、gather、reduce-scatter 分别记录调用名、组、参与 rank、dtype、形状、维度、输入和输出字节。每 rank 的输入为 `numel × element_size`，不会乘 world size。外层一次调用生成一条事件，内部成功调用提供后端与核心区间，返回 None 的 custom 试探不会新增消息。后端包括 custom、PyNccl、torch distributed、FlashInfer 等。在采集不到后端时记录 `unknown`。核心字段为空代表未可靠计时。同步 Torch NCCL 的核心区间为调用流的边界，内部 NCCL 流独立执行。检查小消息时，应按实际后端、dtype、输入字节分组，并拆分 `end_ns-start_ns` 和 `core_end_ns-core_start_ns`。AG 的输出布局变换、启动与排队都可落在外层。两者之差仍包含计时开销。

- [DeepSeek Engram](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/common/engram.py) 在 `_start_prefetch` 内按阈值选择当前流或侧流。钩子包住 `ParallelEngramEmbedding.lookup`，记录实际流、background 标志和本地逻辑行槽数。要求主机卸载且无 peer rows。计时包含排序或转换。行槽数来自实际 token 数与本 rank 的列数，缓存与 PCIe 物理流量需另测。
- [Qwen4 PLE](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/common/ngram_embedding.py) 在切换到预取流后进入 pinned/shared host 的 `_lookup`。使用 staged host 表时记录 `stage_rows`，该区间含 CPU 发起与复制。Qwen4 的 OCI 镜像另按其实际源文件摘要核对。没有可用位置会报错。
- 计算窗口取每层 attention/GDN 与 FFN/MLP 的 `forward`。内部可能含通信、中间等待及间接调度。默认重叠量表示 **API 区间的交集**。若融合算子绕过标准模块、通信器或 Python 派发点，事件覆盖会不完整。零条记录不能证明没有通信。检查 `coverage`，并对照下节 kernel 证据。模型执行 TP-only，当前不支持异步流水、多节点和图捕获。

## 选批核验实际 GPU kernel 重叠

先用未启用 profiler 的观察会话定位待查的批次，再独立重跑短轨迹。选择的是包含预热的原始 `batch_index`。新会话的组批可能改变，须再核对成员。仅在诊断作业启用，结束后移除该环境变量。profiler 启停和写文件会扰动组批及延迟，吞吐验收应采用独立无钩子会话。八个 rank 各产生一份每批 trace，目录需留足空间。先在单批试采。

```bash
card=h20-sxm-141gb
model=ds41
dir="$PWD/runs/profile-$model-$card-$(date +%s)"
export UNI3SIM_RANK_PROFILE_BATCHES=0
sbatch --partition="$PARTITION" --gpus=8 --exclusive --mem=0 \
  scripts/unified-hopper.slurm "$model" "$card" 8 "$dir" --rank-capture
unset UNI3SIM_RANK_PROFILE_BATCHES
# 等待作业结束后，对单卡、单批进行分析
.venv/bin/python -m uni3sim_pro.rank_profile "$dir/observed/kernels-rank-0-batch-0.json"
```

对 H100 选择 `h100-sxm-80gb` 和对应分区，对 Qwen4 选择 `qwen4` 并准备其环境。多批可以设置 `UNI3SIM_RANK_PROFILE_BATCHES=0,5`。默认不启用。原始数据由 [torch.profiler](https://docs.pytorch.org/docs/stable/profiler.html) 的 CPU 和 CUDA activity 导出，包含 CPU 注释、CUDA runtime/driver launch 与 GPU kernel。GPU 容器需支持 CUPTI。逐批记录对应文件名。建议将其作为本地诊断附件，审核路径和其他元数据后再分享。

[解析器](../uni3sim_pro/rank_profile.py)给每次 host launch 寻找同线程最内层的采集注释，再按 CUPTI correlation ID 关联该 launch 的 GPU kernel。单文件只允许一个设备，归并同类 kernel 的时间区间，仅统计不同流上的取行与计算 kernel 同时执行的时间。识别到的通信作用域与 NCCL 等命名的 kernel 单列，保留 kernel 名称计数供复核。缺失关联或无法消歧时记作未分类。缺少任一类 kernel 时重叠值为 null，部分可归因时带 `partial`。UVA lookup 中的准备 kernel 也计入查表，staged H2D memcpy 未计入 kernel 交集，融合通信可能无法完全识别。输出回答“归属查表与计算的 kernel 在设备上同时运行多久”。实际内存事务、有效带宽、物理链路忙碌时间和消除等待的收益仍需独立 profiler/counter 或干预实验。

## CPU 合同测试与源代码复核

```bash
.venv/bin/python -m unittest tests.test_rank_capture tests.test_rank_profile -v
```

测试运行正式 recorder、worker 调用链、实际注册方式和日志写入，底层 CUDA 时钟、模型、通信器用 CPU 替身。覆盖多流时序、缺失等待、custom 回退、按组隔离、独立核心计时、无重复计数、未知后端、真实执行顺序、源文件指纹和 profiler 导出。构造的 Chrome trace 包含 5 μs 取行 kernel，跨流重叠为 2.5 μs，包含通信和孤立 kernel 的反例。说明解析逻辑在已知答案的样本上成立。

[额外源代码测试](../tests/check_rank_sources.py)从指定目录读取固定 SHA-256 的 3 组 vLLM 源文件，提取选定函数体，移除依赖完整运行时的装饰器，在 CPU 上执行 GroupCoordinator → 注册的 custom op 的 Python 实现 → 通信器及主机查表的流分支。PyTorch 输入张量为真，CUDA、设备后端及底层算子使用测试替身。它核对源码兼容性，无法证明整模可装载。以下联网步骤只在准备环境执行，离线集群可直接拷贝整理后的目录。镜像按[准备手册](统一时间线离线复现.md)固定，先设置可执行的 `QWEN4_PYTHON`。

```bash
export RANK_SOURCE_DIR="$PWD/runs/rank-sources"
q=0905896b6656eb0669771b5ef999c44a6e74a77b
for rev in v0.34.0 "$q"; do
  mkdir -p "$RANK_SOURCE_DIR/$rev"
  src=models/deepseek_v41/common/engram.py
  if [ "$rev" = "$q" ]; then src=models/qwen4_exp/common/ngram_embedding.py; fi
  for f in distributed/parallel_state.py distributed/device_communicators/cuda_communicator.py "$src"; do
    curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/$rev/vllm/$f" \
      -o "$RANK_SOURCE_DIR/$rev/$(basename "$f")"
  done
done
"$QWEN4_PYTHON" - <<'PY'
import os, importlib.util, shutil
from pathlib import Path
root = Path(importlib.util.find_spec('vllm').origin).parent
dest = Path(os.environ['RANK_SOURCE_DIR']) / 'f247de72ba79b767ef778ec3b8ae042f77f56c13'
dest.mkdir(exist_ok=True, parents=True)
for rel in ('distributed/parallel_state.py','distributed/device_communicators/cuda_communicator.py','models/qwen4_exp/common/ngram_embedding.py'):
    shutil.copy(root / rel, dest)
PY
# 使用带 PyTorch 的 Python
python3 -m unittest tests.check_rank_sources -v
```

CPU 已执行该源代码测试，三组检查均通过。DeepSeek v0.34.0 与 Qwen 的公开参考版本、固定 OCI 镜像均可沿实际 Python 调用链到达采集位置。DeepSeek 根据测试阈值在侧流与当前流间切换，Qwen 在侧流取行。镜像的源码来自固定 OCI 层，未能从同标签的公开 GitHub 提交取到文件。上机应优先核对实际 `engine_sources` 和 `coverage`，再对照小消息派发、预取流 ID 与 kernel 关联成功比例。
