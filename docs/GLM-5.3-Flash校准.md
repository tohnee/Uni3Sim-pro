# GLM-5.3-Flash 纯文本仿真与集群验收

**2026-12-03，交付范围为纯文本、单节点 TP4/TP8、EP1、无投机解码。** CPU 能从同一组请求和 token 做固定批次回放和自由调度。物理 H20/H100 的速度、显存余量、专家分布和预测误差均待采。工程固定官方原生 FP8 权重快照 `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`，Hopper 路径按 BF16 KV 建模。CPU 运行不需要权重或 torch。[固定模型配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) · [官方 vLLM 部署方案](https://github.com/vllm-project/vllm/blob/main/recipes/models/zai-org/GLM-5.3-Flash.yaml)

## CPU 上复现

```bash
python3.11 scripts/bootstrap.py
.venv/bin/python -m uni3sim_pro glm smoke --world-size 4 --trace-out runs/glm-input.json --out runs/glm4.json
.venv/bin/python -m uni3sim_pro glm replay --world-size 8 --trace runs/glm-input.json --out runs/glm8.json
```

示例把同一组 2 个请求、5 个输出 token 交给两个分支。固定回放保留 6 个给定 batch，自由调度由固定上游 Uni³Sim 的单池 ConformanceBackend 用相同到达与预算重新分批，合为 3 步。首个分歧在 batch 0，固定只含 short，自由同时接纳 long 和 short。已观测的真实调度必须同 TP 回放。自由调度默认使用实际输出 token 驱动服务生命周期；它评估请求与成本如何改变排队，不会运行权重生成答案。CPU 示例的算力、HBM 与链路速率为显式情景参数，没有代表任一 GPU 的实测价格。[可重放输入及结果](../evidence/glm)

| 模块 | 当前会执行什么 | 还需用真机验证什么 |
|---|---|---|
| KDA | 34 层，带衰减的 delta 更新和短卷积状态。按活动请求、TP 本地 head 统计 FP32 递归状态与 BF16 卷积状态，覆盖 chunk 切分边界 | fused prefill/decode 时延、状态 dtype、分配页、并发和物理 HBM 读写 |
| 稀疏 MLA | 11 层，按各 query 的因果可见长度计算完整池、top-k 和尾部；独立统计 latent、RoPE 维度及索引状态。模型假设 latent/index 在 TP rank 复制 | Hopper 后端的布局、索引选择、padding、分块和临时工作区峰值。逻辑缓存与物理 allocator 峰值单列 |
| MoE | 前 3 层 dense，后 42 层各为 288 选 8，另有 1 个共享专家。有偏置的 sigmoid top-k 决定选路，未加偏置的分数决定混合权重。跨 batch 按同一请求与绝对 token 位置对齐路由 | 当前服务钩子采集 batch，真实专家 ID 需另采。未提供路由时使用标记为合成的确定性路由。EP1 使用 TP 切分专家权重；量化 grouped GEMM、真实专家负载偏斜与 EP AllToAll 需独立实验 |
| 调度与计价 | 固定日程逐步重价；自由调度限制每步 token 与请求数。以算力、逻辑 HBM 和集合通信估算步时，同时记录峰值逻辑状态 | 真实 vLLM v1 的准入、页池、抢占、缓存复用、kernel 重叠和 CPU 投递误差。状态阈值可检查超预算，生产调度策略需留出会话验证 |

已有独立路由测量时，按[路由导入手册](GLM路由导入.md)将 JSONL 与相同请求 token、模型及 TP 的调度轨迹合并。导入器检查每个位置和 MoE 层的 8 个专家 ID 与请求指纹。

手算交叉检查：单条 4,096-token 活动请求，TP4 逻辑状态 **85,925,888 B/rank**，TP8 为 **67,473,408 B/rank**。二者的复制型 MLA latent 与索引部分相同；KDA 的 head 切分解释了差额。在服务器要将上述分项与实际分配和 profiler 的物理字节分别核对。[计算与存储实现](../uni3sim_pro/glm_model.py)

## H20/H100 集群复现

先按[离线环境准备](GLM集群环境.md)准备固定快照、GLM 专用 GPU 环境和 CPU 仿真环境。设置 `GLM_PYTHON`、`GLM_MODEL_DIR`、`H20_PARTITION`、`H100_PARTITION`，在工程根目录提交 Slurm。所有输出路径须为新路径。

| 节点 | 标称显存 | 算子微基准 | 完整模型 |
|---|---:|---|---|
| H20 SXM 141GB ×4 | 564 GB | 可提交 | 高于配方的 386 GB 预算，待首次实机验证 H20 kernel 和内存 |
| H20 SXM 141GB ×8 | 1,128 GB | 可提交 | 高于预算，待实机验证 |
| H100 SXM 80GB ×4 | 320 GB | 可提交 | 低于原生 FP8 配方预算，入口拒绝此配置 |
| H100 SXM 80GB ×8 | 640 GB | 可提交 | H100 系列在官方配方中有记录，本工程的具体节点仍待测 |

386 GB 是 vLLM 配方为默认权重给出的预算。上下文、rank 复制、量化格式、临时工作区与并发安排决定实际峰值。采用另一量化版本或 CPU offload 需单独校准。

```bash
# 四种节点组合都可用于微基准
for tp in 4 8; do
  sbatch --wait --partition="$H20_PARTITION" --gpus="$tp" scripts/glm-cluster.slurm \
    micro h20-sxm-141gb "$tp" "runs/h20-micro-$tp.json" --rows 4 --context 8193
  sbatch --wait --partition="$H100_PARTITION" --gpus="$tp" scripts/glm-cluster.slurm \
    micro h100-sxm-80gb "$tp" "runs/h100-micro-$tp.json" --rows 4 --context 8193
done
```

微基准按 rank 保存 CUDA 事件样本；`median_rankmax_ns` 先取同一次迭代的最慢 rank，再跨重复取中位数。采样对象包括 KDA 递归更新、稀疏池候选及 latent 聚合、路由 top-k、代表性专家投影和 TP AllReduce。它们是 isolated eager 片段；单个 BF16 专家的结果不能充当原生 FP8 fused MoE 的实测价格。建议同时覆盖短 decode、小于稀疏阈值与超过阈值的上下文，比较批内负载分布。

```bash
# 每行在一个 allocation 内启动完整模型、等待就绪、采集、回放并关闭服务。
# observed 写入服务端 batch；control 重新启动无钩子服务，只采客户端。
for mode in observed control; do
  sbatch --wait --partition="$H20_PARTITION" --gpus=4 scripts/glm-session.slurm \
    "$mode" h20-sxm-141gb 4 "runs/h20-tp4-$mode-01" --plan config/glm-text-plan.json --budget 512 --cap 4
  sbatch --wait --partition="$H20_PARTITION" --gpus=8 scripts/glm-session.slurm \
    "$mode" h20-sxm-141gb 8 "runs/h20-tp8-$mode-01" --plan config/glm-text-plan.json --budget 512 --cap 4
  sbatch --wait --partition="$H100_PARTITION" --gpus=8 scripts/glm-session.slurm \
    "$mode" h100-sxm-80gb 8 "runs/h100-tp8-$mode-01" --plan config/glm-text-plan.json --budget 512 --cap 4
done
```

服务端通过 `/tokenize` 处理同一文本计划；客户端按计划到达，记录实际 issue、每个 SSE token 块、首末 token、结束时间与输出 ID。observed 组用 V1 scheduler 的真实 token 数与已计算位置拼接 batch；会拒绝未纳入的同批请求、投机、抢占以及不连续的轨迹。在同一台空闲节点重复 observed/control，记录 UUID、拓扑、温度和版本。独立轮次重复使用同一份计划，以新的目录区分。默认 3 请求计划用于连通性，尾延迟、吞吐和 SLO 评估应改用更大的同一到达面板。真实线上模型受浮点精度与调度影响，跨会话要先比对 token 输出。

## 判读

1. 在 `server.json` 核对权重 revision、GPU UUID、驱动、NCCL、软件版本、服务参数和实际 TP。留存硬件时钟与负载条件。
2. 从 `client.json` 核对逐请求输入与输出、相对到达、首末 token 时间。先比较 observed 与无钩子 control 测量开销。服务端批次来自 `scheduler.jsonl`，客户端 SSE 无法推导内部批次。
3. 从 `replay.json` 看 fixed、free 两个分支的 TTFT、TPOT、output tok/s 与首次分歧，以及同会话客户端误差。模拟端点为引擎零投递；客户端额外包含排队、网络和投递。比较两个不同会话时须保留各自时钟原点。如果 fixed 偏差大，先复核算子、真实路由和通信成本；如果 fixed 已稳定而 free 先偏离，检查首个不同批次的预算和准入。
4. 本版 GPU 会话数为零。待采项包括 H20/H100 的完整启动、真实显存峰值、原生 fused 算子时间、物理 KV 访问、真实路由、集合通信、调度误差和无钩子端到端精度。Qwen 双平台与本实验分别维护自己的统计；DeepSeek 的后续范围见[第二阶段适配方案](DeepSeek-V4.1-Flash二阶段.md)。
