# DeepSeek-V4.1-Flash-1017 的 Hopper 校准

本轮校准固定 2026-10-17 版检查点、纯文本、单节点 TP、同步 eager、一个输出位置一次采样。GPU 服务的比较基线执行参考 prefill，关闭 SWA bounded replay、prefix cache 与投机解码。时间口径取客户端逐 token 观测，以独立无钩子会话评估观察开销。微基准可在四种配置上运行。下表区分发布配方、本工程的容量推断和本工程 GPU 实验进度。核查日期为 2026-12-03。[vLLM 0.34.0 部署配方](https://github.com/vllm-project/vllm/blob/v0.34.0/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml) · [固定模型与实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)

| GPU 与 TP | 标称显存之和 | 本工程的完整模型路径 | 真机证据 |
|---|---:|---|---|
| H20 SXM 141 GB ×4 | 564 GB | 实验性。把 Engram 放到主机 pinned DRAM，KV 在 GPU，先试 4096 上下文和 512 batched tokens | H20 实际装载、工作区、算子支持、KV 余量及性能待测 |
| H20 SXM 141 GB ×8 | 1128 GB | 实验性。默认 Engram 放 GPU，可显式切 host 做同节点对照 | H20 上两种 placement 均待测 |
| H100 SXM 80 GB ×4 | 320 GB | 运行微基准；本工程未提供已验证能容纳整模的配置 | 若需移出额外专家，需另建卸载方案 |
| H100 SXM 80 GB ×8 | 640 GB | vLLM 发布配方支持 TP8＋host Engram。本工程固定 1017、无 DSpark、eager，默认预算 512、可到 4096 | 该组合是完整模型首选基准，本工程仍待独立 GPU 实测 |

**已证实事实。** 官方检查点 48 个 safetensors 文件共 510,296,708,312 字节。配方给出 614 GB 容量预算，并要求 H100 TP8 将 Engram 表移到主机、使用 V2 runner 和 CUDA expandable segments。约 183 GiB 是两张表的 FP8 值载荷，按 256 个数据字节加 8 个 scale 字节计算约 188.8 GiB，另需加载器、页映射及其他主机内存。GPU 资源申请应包括足够的节点 DRAM、pinned memory 权限和本地暂存空间。历史 InferenceX H100 记录采用 0909 和 DSpark，其显存处理可作参考，性能数值与本轮任务口径不同。该 H100 脚本保留设备端 KV，未强制替换原生 attention backend。这里采用相同的后端自动选择，由离线节点日志核对实际 kernel。[权重清单与 LFS 哈希](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) · [vLLM Engram UVA 实现](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/common/engram.py) · [InferenceX H100 配置](https://github.com/SemiAnalysisAI/InferenceX/pull/2974) · [其验证镜像](https://github.com/SemiAnalysisAI/InferenceX/pull/3135)

**运行时核对。** vLLM 0.34.0 的 CUDA Worker 直接构造 `vllm.v1.worker.gpu.model_runner.GPUModelRunner`。历史 H100 脚本设置的 `VLLM_USE_V2_MODEL_RUNNER` 已不在该版本的环境变量注册表，本工程在清单中记录实际 runner 类。`--engram-config` 显式控制 `cpu_offload`，DP1 时默认不跨 DP 共享 host 页；host 路径依赖 UVA。`--no-swa-bounded-replay` 关闭默认启用的尾窗 prefill 优化，便于和逐层参考回放对照。`--scheduler-cls` 仅在观察作业加载，程序按点分路径解析这个同步 V1 scheduler。实机启动时再核对加载日志。[CUDA Worker](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py) · [环境变量注册表](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/envs.py) · [Engram 配置](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/engram.py) · [SWA 配置](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py) · [调度器解析](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/scheduler.py)

**容量推断。** H20 ×4 的总容量低于 614 GB；若移出两张 Engram 表，余下权重加上实际 KV、工作区能否装入每个 rank，取决于运行时布局。两种 H20 均先检查 GPU 名称、PCI ID、容量、CUDA 能力及拓扑。设备名或卡数复核失败时保存诊断并更正资源申请。若只采微基准，可以跳过权重准备。

## 准备离线运行时

在与集群匹配的 Linux x86_64、glibc ≥ 2.28、CPython 3.11 联网主机构建 wheelhouse。项目沿用 GLM 的 Hopper 运行环境锁。复用已有 wheelhouse 时核对其中三枚主 wheel 的 SHA-256，安装后存档 `pip freeze`、驱动、CUDA、NCCL 和 GPU 拓扑。[wheel 哈希与平台条件](GLM集群环境.md) · [vLLM 0.34.0](https://pypi.org/project/vllm/0.34.0/#files) · [PyTorch 2.14.0](https://pypi.org/project/torch/2.14.0/#files)

```bash
set -eu
export DS41_ASSETS="$PWD/runs/ds41-assets"
mkdir -p "$DS41_ASSETS/wheels"
python3.11 -m venv runs/ds41-stage
stage="$PWD/runs/ds41-stage/bin/python"
"$stage" -m pip wheel --wheel-dir "$DS41_ASSETS/wheels" -r config/glm-hopper-requirements.txt
"$stage" -m pip install --no-index --find-links "$DS41_ASSETS/wheels" huggingface_hub
"$stage" - <<'PY'
import os
from huggingface_hub import snapshot_download
print(snapshot_download("deepseek-ai/DeepSeek-V4.1-Flash-1017",
                        revision="08c8657f02291e11b6f6b63e0e16014f8e748518",
                        cache_dir=os.path.join(os.environ["DS41_ASSETS"], "hf")))
PY
(cd "$DS41_ASSETS" && sha256sum wheels/*.whl > WHEELS.sha256)
```

复制工程和全部资产到离线集群，HF 缓存的 `blobs` 和 `snapshots` 目录应一起复制并保留相对软链接。服务预检核对 tokenizer、config、权重索引的 Git 对象和 48 个分片的大小与内容寻址 ID。展平为普通文件的副本会在启动前重算分片 SHA-256，额外读取约 510 GB。标准 HF 缓存快速路径信任本地不可变 blob；若需要验证源存储介质本身，可对 blob 再做逐文件校验。

```bash
export DS41_ASSETS=/shared/ds41-assets
export DS41_MODEL_DIR="$DS41_ASSETS/hf/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/08c8657f02291e11b6f6b63e0e16014f8e748518"
(cd "$DS41_ASSETS" && sha256sum -c WHEELS.sha256)
python3.11 scripts/bootstrap.py
python3.11 -m venv runs/ds41-runtime
export DS41_PYTHON="$PWD/runs/ds41-runtime/bin/python"
export SIM_PYTHON="$PWD/.venv/bin/python"
export UNI3SIM_PROJECT="$PWD"
"$DS41_PYTHON" -m pip install --no-index --find-links "$DS41_ASSETS/wheels" -r config/glm-hopper-requirements.txt
"$DS41_PYTHON" -m pip freeze > runs/ds41-runtime.freeze.txt
"$DS41_PYTHON" -m unittest -v tests.ds41_torch_checks
```

## CPU 与 GPU 微基准

CPU 验证可用 PyTorch 的 Gloo 后端，不需要权重或 CUDA wheel。真实跑过 TP4 prefill 和 TP8 decode，各有 10 个参考片段。CPU 缩窄矩阵，保持头数、因果位置、top-k、TP 集合通信与校验条件，输出中 GPU 时间序列为空。Mac Gloo 显式指定 `GLOO_SOCKET_IFNAME=lo0`，Linux 本地回环使用 `lo`。

```bash
export DS41_PYTHON=/path/to/python-with-torch
MASTER_PORT=29941 bash scripts/ds41-cluster.slurm cpu h20-sxm-141gb 4 runs/ds41-cpu4.json --phase prefill --queries 4 --context 1031
MASTER_PORT=29942 bash scripts/ds41-cluster.slurm cpu h100-sxm-80gb 8 runs/ds41-cpu8.json --phase decode --context 1031
```

以下在 Slurm 提交节点执行。将 `H20_QUEUE` 和 `H100_QUEUE` 设成实际分区，将 `DS41_PYTHON` 指回 GPU 运行时。每个 GPU 操作记录 warmup 后 20 次 CUDA event 样本，各轮先求最慢 rank 再求中位数。先保留相同上下文，后续可扫 `--context`、`--queries`、`--rows`、`--table-rows` 与 `--lookup-pattern hot|uniform`。每个输出路径只能创建一次。

```bash
export H20_QUEUE=h20 H100_QUEUE=h100
export DS41_PYTHON="$PWD/runs/ds41-runtime/bin/python"
run_dir="$PWD/runs/ds41-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
for sku in h20-sxm-141gb h100-sxm-80gb; do
  queue="$H20_QUEUE"
  if [ "$sku" = h100-sxm-80gb ]; then queue="$H100_QUEUE"; fi
  for tp in 4 8; do
    for phase in prefill decode; do
      sbatch -p "$queue" --gpus="$tp" --exclusive --mem=0 scripts/ds41-cluster.slurm micro "$sku" "$tp" \
        "$run_dir/$sku-tp$tp-$phase.json" --phase "$phase" --context 4097 --queries 8 --rows 2 \
        --table-rows 262144 --lookup-pattern uniform --warmup 3 --repeats 20
    done
  done
done
```

| 微基准 | 执行内容和量纲 |
|---|---|
| CSA2 owner 写入 | 单独测一个 ratio=2 和一个 ratio=1 源的 KV 与 index-key 已编码行的写入，GPU 使用 BF16 形状代理。decode 奇数位置时低层可无新行。 |
| 低层、上层源 index 与上层 rerank | 低层每两个 token 一行，上层每 token 一行。逐请求因果 mask、每个本地头的 ReLU 点积、TP AllReduce、top-512。20 层源按 8 个位置一块选至多 2048 块，保留最新部分块；后续 index 层在相同 keys 上用新 query 重排。长上下文超过 16384 才会真实裁掉候选块。 |
| 消费者 attention | 沿用前层发布的 top-k 和 KV。计时包含 gather、点积、softmax 与乘回 value。当前量为已压缩分支参考，融合的 SWA、sink、RoPE、压缩器、MXFP4/MXFP8 kernel 的实测应另采 profile。 |
| Engram 本地与 host | 对同一固定序列的已归属本 rank 的行号，比较 GPU HBM 读取与经 UVA 的 pinned host 读取。每个模拟查询取 24 行 × 264 B。输出记录本地表行数和访问模式。生产表独立存储权重与 scale，探针使用连续打包的原始字节；实际 n-gram 重复率、NUMA、跨 rank 聚合和投影由服务实测补齐。 |
| 路由、专家与 TP | 文本门控 FP32 投影、sqrt(softplus)、偏置选 top-6、原始分数归一化并乘 1.5，另测一个局部专家 BF16 截断 SwiGLU 及 TP AllReduce。专家批次的真实负载、量化 GEMM、调度融合需从服务 profiler 提取。 |

## 完整模型与独立会话

先在 CPU 生成命令清单。GPU 运行时实际启动会再次校验 checkpoint、原生注册、版本、可见卡、PCI 产品 ID 和物理 UUID。服务绑定计算节点 loopback，同一作业内运行客户端。服务端的 launch manifest 在启动前写入；成功运行应同时具备客户端与观察轨迹产物。观察与对照用相同到达文件在独立作业中运行，对比时核对硬件 SKU、placement、环境、活跃请求形状和负载，记录两轮可能不同的物理节点。

```bash
bash scripts/ds41-cluster.slurm plan h100-sxm-80gb 8 "$run_dir/h100-plan.json"
for mode in observed control; do
  sbatch -p "$H20_QUEUE" --gpus=4 --exclusive --mem=0 scripts/ds41-session.slurm "$mode" h20-sxm-141gb 4 \
    "$run_dir/h20-tp4-host-$mode" --engram-placement host --plan config/ds41-text-plan.json
  sbatch -p "$H20_QUEUE" --gpus=8 --exclusive --mem=0 scripts/ds41-session.slurm "$mode" h20-sxm-141gb 8 \
    "$run_dir/h20-tp8-device-$mode" --engram-placement device --plan config/ds41-text-plan.json
  sbatch -p "$H100_QUEUE" --gpus=8 --exclusive --mem=0 scripts/ds41-session.slurm "$mode" h100-sxm-80gb 8 \
    "$run_dir/h100-tp8-host-$mode" --engram-placement host --plan config/ds41-text-plan.json
done
```

如需单独启动，已分配的 H100×8 计算节点上可直接运行 `bash scripts/ds41-cluster.slurm serve h100-sxm-80gb 8 "$run_dir/server.json" --engram-placement host --port 8000`。H20×8 的 host 对照可复制上面的 H20×8 作业，换用 `--engram-placement host` 与新输出目录。正式比较先用同一批任务记录 `server.log` 中解析后的 attention backend、KV dtype、indexer 与空 speculative config，再检查 CPU pinned pages、PCIe/NVLink 拓扑、GPU 内存快照和 prefill/decode kernel。采 cold 与 warm 的独立保持集，拟合算子与传输后在整模中评估首个分歧 batch、TTFT、TPOT 和吞吐误差。本次未测 GPU 数值。[v0.34.0 启动参数](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py) · [DeepSeek tokenizer](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/tokenizers/deepseek_v41.py)
