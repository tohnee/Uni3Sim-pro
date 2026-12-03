# H20 与 H100 八卡的 DSpark 校准

2026-12-03。两组都固定为单节点 TP8、主机 Engram、纯文本 DeepSeek-V4.1-Flash-1017、vLLM 0.34.0、同步 eager，关闭自适应验证，K=5。默认 token 预算为 512，同时最多 4 个请求，上下文上限 4096。本项目两款卡的 GPU 校准会话数均为零。包内 CPU 数据可复现下面的请求级解释与数据采集链路。[固定的 vLLM 家族配方](https://github.com/vllm-project/vllm/blob/v0.34.0/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)

## 为什么吞吐提高而 P90 TPOT 变长

在**上一版的 TP8 自由调度合成轨迹**里，关闭和开启 DSpark 都完成 14 个输出 token。整组完成时间由 28.053 ms 缩到 26.513 ms，吞吐由 499.06 增加到 528.05 tok/s。长请求 A 最晚结束，整组窗口随 A 提前结束而缩短。P90 TPOT 则由三个请求各自的首末输出跨度决定。

| 请求 | 输出 token | DSpark 关的 TPOT，ms | DSpark 开的 TPOT，ms | 发生了什么 |
|---|---:|---:|---:|---|
| A | 8 | 2.965 | 2.649 | 最晚完成时刻提前了 1.540 ms |
| B | 4 | 3.611 | 4.982 | 首末跨度由 10.834 升至 14.946 ms，分母均为 3。开启时后续两批中，目标计算合计 14.187 ms、草稿计算 0.759 ms |
| C | 2 | 3.621 | 3.594 | 首 token 更晚到达；它与第二个 token 的间距略有下降 |

尾部排序由 C、B 变为 B、C。按 InferenceX 线性插值，三个请求的 P90 是最大值的 80% 加次大值的 20%，因此 P90 从 3.619 上升为 4.704 ms。这条轨迹中，B 的额外跨度主要来自更宽的目标批次。上述分解依赖合成回放的串行时钟。真机阶段的重叠、主机等待、拒绝率和 SSE 交付可改变结果。[分项与逐请求提交](../evidence/phasecal/original-tp8.json)

## 离线集群一键运行

先按照[离线制备手册](DeepSeek集群环境.md)准备固定 revision 的权重、vLLM 0.34.0 运行时、CPU 模拟环境和固定上游源码。两套计算节点需可访问同一工程与结果目录。主机 Engram 表含 scales 约 189 GiB，实际装载峰值、锁页权限及剩余 KV 空间在节点启动时核对。H100×8 有官方硬件家族配方；H20×8 本次整模配置为实验组合。

```bash
# 在解压后的工程根目录、Slurm 登录节点运行。路径与分区替换为本站配置。
export DS41_MODEL_DIR=/shared/models/DeepSeek-V4.1-Flash-1017
export DS41_PYTHON=/shared/envs/vllm-0.34/bin/python
export SIM_PYTHON="$PWD/.venv/bin/python"
export H20_QUEUE=h20 H100_QUEUE=h100
bash scripts/run-dspark-hopper.sh "$PWD/runs/hopper-cal-01"
```

默认到达计划包含 24 个请求、6 个到达波次，固定每个请求的输出配额。可在命令末尾传入自己的计划文件。脚本复制一份计划，并用 `sbatch --wait` 依次申请 H20×8 与 H100×8；每个节点先跑训练会话，再用反向运行顺序跑独立留出会话，每组均包含开／关与观察／无钩子四次冷启动。两个节点共 16 次启动。应为每次实验使用新目录。CPU 归档采用较短的 3 请求、28 输出 token 计划。[默认到达计划](../config/dspark-phasecal-arrivals.json)

| 结果文件（相对输出目录） | 首先检查的内容 |
|---|---|
| `<SKU>/holdout/on-observed/timeline.json` | 逐请求草稿产生批、实际送验批、提交 ID、KV 游标和 SSE 输出位置。每 rank 的 CUDA 事件给出阶段历时，主机时钟给出调度、原生更新和收包时刻 |
| `<SKU>/diagnosis.json` | 只用训练会话拟合。在留出数据上分别比较固定、自由、观察客户端和无钩子客户端，保留未校准基线、首个不同批、形状覆盖、逐阶段误差和 P90 贡献请求 |
| `boards.json` | 两种 SKU 各自开关变化；校验模型、revision、K、调度预算、TP、主机放置及到达计划一致。每款卡单独拟合参数 |

## CPU 复现与真机验收

```bash
python3.11 scripts/bootstrap.py
.venv/bin/python -m unittest -v tests.test_phasecal_job tests.test_phasecal_counterexample
.venv/bin/python -m uni3sim_pro.phasecal_counterexample --replay evidence/dspark/tp8.json --out runs/tp8-span.json
.venv/bin/python -m uni3sim_pro.dspark_diagnosis \
  --train evidence/phasecal/h20-sxm-141gb/train --holdout evidence/phasecal/h20-sxm-141gb/holdout \
  --out runs/reproduced-h20.json
```

CPU 已启动两套 SKU 标签下的 16 个独立 HTTP 回环服务，8 个观察会话写出八 rank 合成阶段记录，8 个对照会话无调度与 worker 观察钩子。保留每个会话的原始 token、SSE 与调度记录。CPU 运行可检验记录匹配、拟合和报表，不能据此估计两款 GPU 性能。[归档证据](../evidence/phasecal)

上机后先看无钩子留出结果是否复现“吞吐升、P90 TPOT 升”。若复现，先核对输出数与整组窗口，再找 P90 贡献请求的首末包、生产和验证轮、批内候选数与首个调度分歧。比较相同批形状下目标、采样、草稿阶段的误差，再判断驱动因素。KV 回滚在这里核查逻辑水位，原生更新区间还包含停止处理等工作；物理页复用、独立回滚 kernel 耗时及其他流的重叠须另取设备 profile。校准和留出使用独立会话但默认到达形状相同；检验跨负载泛化需要另取未见形状和足量长输出请求。[原生计时边界](DSpark原生计时边界.md) · [逐轮时间线字段](DSpark逐轮时间线.md) · [校准与误差口径](DSpark独立会话拟合.md)
