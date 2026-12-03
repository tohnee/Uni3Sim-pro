# DeepSeek-V4.1-Flash-1017 的 DSpark 集群校准

截至 2026-12-03，CPU 已执行四进程和八进程的 Gloo 形状/数值验证。H20 和 H100 的 GPU 实测会话数均为零。固定 checkpoint 为 `08c8657f02291e11b6f6b63e0e16014f8e748518`，vLLM 为 0.34.0，实验限制为单节点 TP、纯文本、同步 eager、无 prefix cache。训练的 DSpark block size 为 5，使用第 37、38、39 层 hidden state 以及秩 256 的 Markov head。草稿的 128 个路由专家每次选择 3 个。主干与草稿共用同一份 checkpoint。[DeepSeek 模型与源码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) · [vLLM 草稿模型识别与配置](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/spec_decode/dspark/config.py)

## 设备矩阵

| 设备 | 微基准 | 完整模型 GPU 作业 |
|---|---|---|
| H20 SXM 141 GB ×4 | off、on | 实验配置，Engram 放主机。首轮预算 512、上下文 4096、并发上限 4。实际装载、draft workspace 和 kernel 均待验证。 |
| H20 SXM 141 GB ×8 | off、on | 实验配置，允许 Engram 放 GPU 或主机。与 H100 对照时两端都选 host。 |
| H100 SXM 80 GB ×4 | off、on | 本工程完整模型入口拒绝此组合。要增加专家卸载及其代价模型才可另行评估。 |
| H100 SXM 80 GB ×8 | off、on | 官方给出 H100×8＋主机 Engram 的家族级配方，本工程固定 1017、eager 和全块校验版本仍待实测。 |

完整分片共 510,296,708,312 B，官方通用容量预算为 614 GB。主机 Engram 约需 189 GiB 表数据含 scales，申请更多节点内存以容纳运行时和 staging。实际可容纳的 batch、KV 空间与加载峰值需要从启动日志和内存分配记录确认。正式比较使用同节点、同放置、同负载。默认 K=5 的投机组指定 probabilistic drafter 与 block rejection；关闭自适应裁剪，以便把实际提交给 verifier 的宽度、接受数与回滚分开记录。客户端使用 temperature=0。在 v0.34.0 的核验 kernel 中该行走 greedy target-argmax 路径；probabilistic block 的接受分布须在另行固定温度和随机种子的实验中校准。[vLLM 核验 kernel](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py) 。GPU 上仍应打印解析后的 sampler/backend，做输出一致性与 kernel 核验。官方 NVIDIA 配方包含可选的自适应核验，它的效果属于另一实验。[vLLM 0.34.0 配方](https://github.com/vllm-project/vllm/blob/v0.34.0/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)

## 环境和微基准

按[1017 离线环境制备](DeepSeek集群环境.md)迁移固定的 48 个权重分片、vLLM/PyTorch wheelhouse 和项目 ZIP，在计算节点安装后设置下列变量。微基准使用合成张量，启动时只依赖项目配置、PyTorch 及 GPU 微基准所需的 CUDA、NCCL 和 vLLM UVA 实现。

```bash
python3.11 scripts/bootstrap.py
export SIM_PYTHON="$PWD/.venv/bin/python"
export DS41_PYTHON="$PWD/runs/ds41-runtime/bin/python"
export DS41_MODEL_DIR=/shared/models/DeepSeek-V4.1-Flash-1017/snapshots/08c8657f02291e11b6f6b63e0e16014f8e748518
export H20_QUEUE=h20 H100_QUEUE=h100
run_dir="$PWD/runs/dspark-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"

for sku in h20-sxm-141gb h100-sxm-80gb; do
  queue="$H20_QUEUE"
  if [ "$sku" = h100-sxm-80gb ]; then queue="$H100_QUEUE"; fi
  for tp in 4 8; do
    for k in 0 5; do
      sbatch -p "$queue" --gpus="$tp" --exclusive --mem=0 scripts/ds41-cluster.slurm \
        micro "$sku" "$tp" "$run_dir/$sku-tp$tp-k$k.json" --dspark-k "$k" \
        --phase decode --rows 6 --context 4097 --table-rows 262144 --warmup 3 --repeats 20
    done
  done
done
```

K=0 执行 10 项目标模型微基准；K=5 将目标 decode 改为每请求 6 个 query，另加 6 项 DSpark 微基准，共 16 项。固定版本的 NVIDIA 实现将 main_proj、context_wkv、Markov 两个权重及 gate 在每个 TP rank 复制，各 rank 使用相同权重和输入种子。改变 TP 不会缩小这些矩阵的输出宽度。[上下文投影与草稿层](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/nvidia/dspark.py) · [Markov head](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3_dspark.py) · [基类 gate](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v4/nvidia/model.py)

| 新增微基准 | 每个 rank 的形状与 dtype | 未覆盖的原生操作 |
|---|---|---|
| Context main_proj | 三层 hidden 拼接，`[B,3H] × [3H,H]`。GPU 使用 BF16 稠密矩阵，CPU 用 FP32 | checkpoint 量化 kernel 及 RMSNorm |
| Context WKV | `[B,H] × [H,3D]`，输出 `[B,3,D]`，覆盖连续 3 个草稿层的 KV 投影。GPU BF16、CPU FP32 | KV norm、RoPE、量化、per-layer slot mapping 与真实缓存写入 |
| Markov | 按位置依次查 `[V,256]` 表，执行 `[B,256] × [256,V]`。TP4/8 每 rank 都输出全词表；V 在 GPU 为 129,280、CPU 为 1,024。GPU BF16、CPU FP32 | 输入为预选 token ID；LM logits 加和、重新采样和可选 fused Markov kernel 待服务实测 |
| Draft router | 每位置执行 `H × 128`，FP32 参考 GEMM、sqrt(softplus)、修正 bias、top-3 和权重归一化 | 真实 gate kernel、量化 expert、dispatch、combine 和通信 |
| Greedy 验证 | 比较已给定的离散草稿与目标 ID，找首个不同位置。整数运算 | 真实 logit 生成、非零温度的 block rejection |
| KV 后缀覆写 | 在保留 anchor 和 accepted 前缀后写一个本地向量，GPU BF16、CPU FP32；全部接受时写下一空位 | 物理页分配、每层布局、真实滑窗回滚 |

微基准使用预分配张量和 eager PyTorch，DSpark 原语结果应与服务内核分别核对。采集按每次迭代先取最慢 rank 再求中位数，同时保留每 rank 的 CUDA event 数组。

CPU 环境另装与本机匹配的 torch，终端设置 `DS41_PYTHON` 为其 Python 路径。首次复现可用下列命令。

```bash
"$DS41_PYTHON" -m unittest -v tests.dspark_torch_checks
for tp in 4 8; do
  MASTER_PORT=$((30100+tp)) bash scripts/ds41-cluster.slurm cpu h20-sxm-141gb "$tp" \
    "$run_dir/cpu-tp$tp.json" --dspark-k 5 --rows 2 --context 1031 --table-rows 4096
done
```

CPU 原始记录中的 GPU 时间样本为空，缩小了 hidden、全词表宽度和 KV 向量以便 CPU 验证。[TP4 Gloo](../evidence/dspark/gloo4.json) · [TP8 Gloo](../evidence/dspark/gloo8.json)

## 完整模型的四会话作业

每个作业占用同一节点，以相同到达计划依次启动 off-observed、off-control、on-observed、on-control，控制组关闭调度观察钩子。每一组版的结果写入新目录。正式比较可在多个独立会话中变更运行顺序以评估时序偏差、热状态和 GPU 频率变化。

```bash
sbatch -p "$H20_QUEUE" --gpus=4 --exclusive --mem=0 scripts/dspark-paired.slurm \
  h20-sxm-141gb 4 "$run_dir/model-h20-4" 5 --engram-placement host
sbatch -p "$H20_QUEUE" --gpus=8 --exclusive --mem=0 scripts/dspark-paired.slurm \
  h20-sxm-141gb 8 "$run_dir/model-h20-8" 5 --engram-placement host
sbatch -p "$H100_QUEUE" --gpus=8 --exclusive --mem=0 scripts/dspark-paired.slurm \
  h100-sxm-80gb 8 "$run_dir/model-h100-8" 5 --engram-placement host
```

H20×8 的设备放置可用另一作业切换 `--engram-placement device`。每个观察会话保留 `scheduler.jsonl`。投机组的 `scheduler.drafts.jsonl` 额外保存同步引擎发给调度器的原始草稿行，包括请求已完成后可能产生的行。关联键为会话 ID、engine request ID 和 batch 序号；`after_batch` 从 1 开始表示刚执行完的非空批次。主 journal 的 `drafted_ids` 是本次验证可用的原始草稿，`proposed_ids` 是本轮实际送验的前缀。由于 token 或上下文预算被裁掉的尾部未参与拒绝判断。侧录的 `disposition` 将引擎回报分别标成 `next_verify`、`partial_prefill`、`terminal`，只有第一类行可供下一轮验证。后两类可能含未使用的槽位，保留原值供核查。

## 上机核查

1. 在 `server.log` 确认 DSpark 1017 draft architecture、`num_speculative_tokens`、Engram 放置、量化与 GPU 型号，确认预测组和控制组使用相同客户端到达计划。先比较每个 prompt 的最终输出和停止原因，再确认输出长度足以进入稳态 decode。
2. vLLM 的 `update_from_output` 会原地按输出上限或 EOS 截短 token 数组。钩子在父方法执行前复制 worker 的 `raw_sampled_ids`，执行后从原始 Request 对象取 `committed_ids`、`kv_after`。从原始返回长度还原接受数，保留 replacement/bonus，避免把恰好相等的 token ID 当作接受证明。chunked prefill 的非末步支持空输出。[固定版本调度器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py) · [同步引擎的草稿回报接口](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py)
3. 对照本轮投机目标 KV 跨度、拒绝数、停止裁剪量、调度器的最终逻辑游标及下一步起点。物理页回收、滑窗被覆盖后的数据、跨层共享缓存的实际地址和草稿专属 KV 仍须 GPU 检查。建议在独立诊断会话选定公开测试请求，导出每轮的 rank／layer／block 表和槽位摘要，与关闭投机时的已提交前缀逐位置比对。
4. 比较客户端批量返回时间和观察开销，分别用独立长输出会话估算 held-out TTFT、TPOT 与 output tok/s 误差。合成微基准与少量短请求无法直接用于 H20/H100 选型。
