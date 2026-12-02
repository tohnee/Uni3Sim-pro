# GLM-5.3-Flash 的 Hopper 离线环境与微基准

2026-12-03。本工程取官方原生 FP8 检查点，固定 revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`。实验使用纯文本、同步 eager、TP4 或 TP8、单机、PP1、DP1，以及 BF16 的模型计算与 KV。省略全部投机参数，当前锁定的 vLLM 在此条件下生成空 speculative config。独立无钩子客户端与记录 scheduler 的会话使用同一套启动参数。[固定权重](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) · [部署依据](https://github.com/vllm-project/vllm/blob/main/recipes/models/zai-org/GLM-5.3-Flash.yaml) · [vLLM 配置代码](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py)

## 在联网 Linux 主机制作离线包

准备一台与 GPU 节点兼容的 Linux x86_64、glibc ≥2.28、CPython 3.11 机器。PyPI 的 torch 2.14.0 Linux 包依赖 CUDA Toolkit 13.0.3，节点驱动需兼容。两个 Python 环境分别承载模拟器与 GPU 服务。官方 recipe 给出了包括 Rust renderer 的 nightly 配置和 Python renderer 选项；这里固定 vLLM 0.34.0 正式版的 Python frontend，使用原始 token/文本 completions，`--tokenizer-mode auto`。该 tag 的注册表已有 `Glm5NextForConditionalGeneration`。本轮只核验了发布元数据、源码接口与计划，GPU wheel 的实际安装、FlashMLA/KDA kernel 加载及 Hopper 执行待离线验证。[注册表](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/registry.py) · [vLLM wheel](https://pypi.org/project/vllm/0.34.0/#files) · [torch wheel](https://pypi.org/project/torch/2.14.0/#files) · [Transformers wheel](https://pypi.org/project/transformers/5.22.0/#files)

```bash
set -euo pipefail
bundle="$PWD/runs/glm-assets"
mkdir -p "$bundle/wheels"
python3.11 -m venv runs/glm-prepare
py="$PWD/runs/glm-prepare/bin/python"
"$py" -m pip wheel --wheel-dir "$bundle/wheels" -r config/glm-hopper-requirements.txt
(cd "$bundle/wheels" && sha256sum -c <<'EOF'
79ca4b3cd74aec08c4bf476bdf0cb15735b605ae5368526a2faae1e30f044ca2  vllm-0.34.0-cp38-abi3-manylinux_2_28_x86_64.whl
8d9e232b6376c62f3090237889fb1cb6887c0ece9f73e6c1052e80fc1481f999  torch-2.14.0-cp311-cp311-manylinux_2_28_x86_64.whl
3cca65f94b0aa33511433c7c1a661c513e4ad8bc0504cb370d181d771e7c9aa0  transformers-5.22.0-py3-none-any.whl
EOF
)
"$py" -m pip install --no-index --find-links "$bundle/wheels" huggingface_hub
"$py" - "$bundle/model" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download("zai-org/GLM-5.3-Flash", revision="46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
                  local_dir=sys.argv[1])
PY
(cd "$bundle" && find wheels model -type f ! -path '*/.cache/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
```

将整个 `glm-assets` 和发布工程复制到离线 Linux 集群共享磁盘。检查点和 CUDA 运行时需要数百 GB 以上空间；仅做参考微基准可以省略权重，验证 wheel 清单后直接进入 PyTorch 环境。

```bash
set -euo pipefail
export GLM_ASSETS=/shared/glm-assets
(cd "$GLM_ASSETS" && sha256sum -c SHA256SUMS > /dev/null)
python3.11 scripts/bootstrap.py
python3.11 -m venv runs/glm-runtime
export GLM_PYTHON="$PWD/runs/glm-runtime/bin/python"
export GLM_MODEL_DIR="$GLM_ASSETS/model"
export PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$GLM_PYTHON" -m pip install --no-index --find-links "$GLM_ASSETS/wheels" -r config/glm-hopper-requirements.txt
"$GLM_PYTHON" -m pip check
"$GLM_PYTHON" -c 'import torch, vllm, transformers; from vllm import ModelRegistry; assert "Glm5NextForConditionalGeneration" in ModelRegistry.get_supported_archs(); print(torch.__version__,torch.version.cuda,vllm.__version__,transformers.__version__)'
```

## 微基准的可检验含义

`micro` 独立于模型权重，使用 CUDA events 采集每个 rank 的原始样本，按同一轮各 rank 最大值再取中位数。默认 4 个独立 decode 请求、每条前缀 8,193 token、3 次 warmup 和 20 次正式采样；`--rows`、`--context`、`--warmup`、`--repeats` 可调整。每项是 PyTorch eager 参考运算片段。实际 vLLM 的融合、量化、图执行和步时间需要独立服务数据拟合。

| 名称 | 运算范围 | 待核对的差异 |
|---|---|---|
| `kda_recurrence` | 每请求、每本地 head 的 FP32 recurrent state，逐通道衰减与门控 delta 更新；Q/K 在计时窗外归一化 | 服务的短卷积、投影、prefill chunk kernel 与融合策略 |
| `pooled_sparse_mla` | 对每请求独立的 pooled K 和 latent cache 执行索引打分、512 池 Top-K、4-token 展开及末尾不足一池的选择，再以原始 QK head 维度缩放 logits | 原生 FP8 index cache、paged gather、稀疏融合、cache miss 与整层吞吐 |
| `moe_router` | 4096→288 FP32 router，sigmoid 加 bias 选择 8 专家，按原始分值归一化并缩放 | 基于实际文本的 expert 直方图与并发负载 |
| `expert_mlp_shard` | 一个活跃专家的 BF16 TP 分片 gate/up、SwiGLU 与 down GEMM | 服务的 FP8 grouped MoE、真实不均匀 M、shared expert 与融合开销 |
| `tp_all_reduce` | 每个 rank 的 BF16 hidden tensor 执行 NCCL AllReduce。在计时窗外重置缓冲区，用各 rank 值之和校验通信 | 实际服务派发、custom 路径、链路拓扑、通信与计算重叠 |

CPU 参考模式使用更小的隐层与 head 宽度、真实四或八进程 Gloo 通信，只保存正确性结果。GPU 入口会查对应的 PCI ID、UUID、计算能力与容量；`hardware_run_performed` 只在完成真实 CUDA 微基准后置为真。H100×4 的总标称显存 320 GB，低于 FP8 配方预算 386 GB，因此代码允许它跑微基准并拒绝原生全模型会话。H20×4、H20×8、H100×8 的容量判断只是静态筛选，尤其是 H20 的原生 kernel 可达性、可用显存和首请求结果仍待实测。Hopper 上的稀疏 MLA 使用 BF16 KV。[部署预算与 KV 条件](https://github.com/vllm-project/vllm/blob/main/recipes/models/zai-org/GLM-5.3-Flash.yaml)

```bash
# 只检验数值和通信。Linux 回环名通常为 lo，macOS 用 lo0。
"$GLM_PYTHON" -m uni3sim_pro.glm_probe selfcheck
"$GLM_PYTHON" -m unittest tests.glm_torch_checks -v
GLOO_SOCKET_IFNAME=lo bash scripts/glm-cluster.slurm cpu h100-sxm-80gb 8 runs/glm-cpu8.json --context 65 --rows 2

# 真机示例；将分区名按站点填写。文件名必须选择新路径。
sbatch --wait --partition="$H100_PARTITION" --gpus=4 scripts/glm-cluster.slurm micro \
  h100-sxm-80gb 4 runs/h100-tp4-micro.json --rows 8 --context 8193
```

同一物理节点并发启动多个微基准时，给每个作业导出单独的 `MASTER_PORT`。集群验收时一并保存 Slurm 脚本、软件清单、节点拓扑和实测样本。微基准的输入由固定随机种子生成，其带宽和延迟只能解释对应算子片段。
