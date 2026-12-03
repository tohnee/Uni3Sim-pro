# DSpark 的独立会话拟合与尾延迟分解

工程固定 DeepSeek-V4.1-Flash-1017、vLLM 0.34.0、TP8、主机 Engram。每块板型分别使用一组训练作业与一组留出作业，每组含开关 DSpark 的 observed 和无钩子 control 四次独立服务。观察钩子、客户端、草稿日志与各 rank 文件的时间口径以本次发布的采集器为准。以下描述工程估计方法，日期为 2026-12-03。

## 训练与留出

```bash
.venv/bin/python -m uni3sim_pro.dspark_diagnosis \
  --train runs/my-board/train --holdout runs/my-board/holdout \
  --out runs/my-board/diagnosis-independent.json
```

- 每组内部核对计划到达、输入、并行规模、Engram 放置及节点。训练与留出必须使用不同会话 ID；两组对设备身份、软件版本和调度参数采用相同契约。每块板的 on、off 各拥有自己的训练数据。重复相同到达计划可以检验重复会话的预测误差；检验跨形状泛化另需变化的留出负载。
- 训练时按每一步的请求、上下文位置和调度宽度，将 fixed 回放与原生调度批次逐项匹配。对每个 rank 分别累加 target、verify、draft 时长，选择和最大的同一 rank，保留该 rank 三个分量。三个阶段中分别最慢的 rank 可能不同。物理阶段定义、事件范围以及 CPU 替身的标识保留在 `timeline` 中。
- host residual 为从 schedule 返回至状态更新结束的主机墙钟跨度减去上述 GPU 时长，再取非负值。它可包含等待、同步、排队、观察钩子和未覆盖的 GPU 工作，无法解释为单独的 CPU 回滚开销。调度回滚区间覆盖完整的结果更新调用。
- 形状键保留每个成员的阶段、进入批次前的绝对位置、调度 token 数、批次目标采样行数及产生草稿行的宽度。匹配的批次按训练各分量中位数定价。新形状先在相同 prefill/decode/mixed 分组用中位比例调整目标解析时长、验证采样行数、草稿解析时长和固定 host 残差。再回退到该开关的所有训练批次，缺乏有效分母时采用解析回退。`accounting.fixed/free.coverage` 给出 exact、scaled、global_scaled 或 analytic_fallback 的批次数。精确形状匹配仍不能保证专家分布、缓存命中、NUMA 和频率相同。
- 重新定价在批次推进之前生效。fixed 执行记录的批次，free 在新的完成时钟上决定新到达请求是否就绪。两者仍以观测的逐请求草稿及验证结果为条件。留出会话的 GPU 时间只在预测完成后作误差比较，不参与定价。预测不包含批次间未建模的引擎空档与网络交付耗时。

## 从报告判断吞吐和 P90 TPOT

| 字段 | 读法 |
|---|---|
| `arms.on/off.scores.fixed/free/observed/control` | 固定／自由分支为训练阶段模型的留出预测，observed 和 control 使用留出客户端 InferenceX 口径。根据 `hardware_run_performed` 区分 CPU 回环与真实 GPU 服务。 |
| `on_minus_off` 与 `mechanism_contrast` | 同模式下计算绝对差。吞吐为最终输出 token 数除以全局发起至收尾的窗口。先看分子是否一致，再看窗口差。 |
| `accounting.*.per_request` | 每请求 TPOT 为首末 choices 的间隔除以输出 token 数减一。分包或合包产生的到达间隔以原始 SSE 为准；同一包内全部 token 可共享时间戳。 |
| `p90_contributors`、`p90_parts_ns` | 按请求 TPOT 排序，对位于百分位两侧的请求用与评分器相同的权重插值。对各请求的区间分量先除以该请求的解码间隔数，再插值。因此分量之和可以复算 P90，且开关前后影响 P90 的请求可能不同。 |
| `accounting.fixed/free` | 所选请求从首次到最后一次提交之间的所有批次，包括仅执行其他请求的批次。按 target、验证、草稿、host 残差与空闲分解；peer-only 时间是同一跨度的另一种切法。 |
| `accounting.observed` | 客户端首末收包跨度等于两端对应轮的 host 更新结束时刻之差，加两端交付滞后之差。再加空 choices 帧的边缘修正能复算评分器 TPOT。跨次采集之间只比较间隔。 |
| `heldout_stage_errors` | 对相同留出 fixed 形状给出各阶段每批的预测减实测、MAE 和 WAPE。WAPE 的实测总量为零时留空。自由调度合批不同，阶段误差比较使用实际形状能严格对应的 fixed。 |
| `first_shape_difference`、`heldout_errors`、`observer_effect_vs_control` | 第一处分叉检查是否有请求刚跨过批次完成时间。无钩子 control 用于端到端残差，observed/control 的差同时受观察与独立会话波动影响。 |

如果 on 的完整窗口缩短而 P90 请求的首末包跨度增大，两项指标可以同时朝相反方向变化。分解能定位多出的时间在哪些批次和区间，是否由特定 kernel、主机 Engram 争用或传输重叠引起，需要该硬件上的留出轨迹与独立重复实验。CUDA 时间采集和物理 KV 数据均不能从 CPU 回环推断。
