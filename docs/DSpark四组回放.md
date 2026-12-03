# DeepSeek 1017 的 DSpark 四组回放

本次发布随附两个独立实验。下表来自固定合成轨迹。在第二个实验中，本地 HTTP 流式服务实际运行了四个会话，每个会话的 3 个请求均交付 28 个 token，观察组关闭/开启 DSpark 分别记录 28/10 批。回环服务的返回值由 CPU 夹具生成。客户端时间用于验证多 token SSE 的计量与会话匹配，硬件计时留待集群采集。[四会话证据](../evidence/dspark/http) · [逐请求输入与输出](../evidence/dspark/http/comparison/trace.json)

2026-12-03。实验固定纯文本、同步服务、单节点 TP4/TP8、EP1。请求的到达、prompt 和每个开关实际输出绑定到同一输入文件。固定分支分别执行 off/on 各自记录的批次；自由分支共享相同的 FCFS、请求槽位和目标 token 预算。这里使用 Uni3Sim-pro 的投机调度器，能够在验证后推进或回退逻辑位置。真实 vLLM 的抢占、前缀复用、动态改变草稿深度与异步流重叠留待独立校准。[checkpoint 主干与 DSpark 参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py) · [固定配置](../config/deepseek-v4.1-flash-1017.json)

## CPU 复现

在工程根目录运行。文件名选取新路径，以便同时保留每次结果。

```bash
python3.11 scripts/bootstrap.py
for tp in 4 8; do
  .venv/bin/python -m uni3sim_pro dspark replay --world-size "$tp" \
    --trace evidence/dspark/arrivals-and-rounds.json --budget 16 --cap 4 \
    --engram-placement host --out "runs/dspark-verify-tp$tp.json"
  cmp "runs/dspark-verify-tp$tp.json" "evidence/dspark/tp$tp.json"
done
.venv/bin/python -m unittest -v tests.test_dspark_replay tests.test_dspark_state
```

一个准备运行验证的请求必须为 pending token 和整个草稿预留 `1+k` 个目标输入位置；单个块宽超过预算时立即报错。自由调度根据实时模拟时钟、FCFS 顺序和预算组批。未结束的请求持续占用请求槽位。已生成的提议决定验证宽度，接受数只在选完该批后推进请求。单次上机只能观测一种分批下的提议；自由回放假设改变分批后仍可采用相同的每请求提议与采样结果。该条件对温度非零、硬件随机性和动态深度尤应实测。

## 计时与流量

- **目标验证。** 一个批中对 pending 输入及所有被验证的候选一起执行 40 层目标网络，为每个验证输入生成 logits。Engram 使用 trial token 的历史，错误后缀的访问仍然计价。权重读取和通信沿用 1017 算子模型。下一轮以回滚后有效逻辑 KV 和实际提交 token 起步。
- **草稿开销。** 1017 中有 3 个草稿阶段、5 个块位置、3 个主干隐藏层输入、128 个路由专家（选 3 个）和 rank 256 的 Markov 头。模型计入 context 投影与窗口播种、块内 attention、专家、词表与 Markov 头以及 TP 流量。按配置的 N 个位置（1–5）在一次前向中生成一个块。主干隐藏层投影、窗口 KV 播种与 Markov 权重在各 TP rank 复制；默认情景按每 rank 运行完整 Markov 采样定价。批分片采样可能改变执行 FLOPs 和实际链路流量。已观测到的 drafter 块按 post-target KV 位置匹配，终止时生成但未送验的候选仍计费，下一步送验的 token 必须是上一步产物的前缀。专家权重流量采用均匀选择下的期望覆盖，部分权重精度、路由分布、mHC/量化/采样开销以及融合 kernel 的实际耗时均需校准。缺少独立 drafter 日志时，按下一次实际送验的候选推定上一轮草稿开销，终止后额外前向的开销待补测。
- **客户端端点。** 归档采用同步虚拟端点，每步先执行验证、再为下轮生成草稿，最后在同一时刻提交该轮有效输出。一个 burst 有多个 token，按一次回调记录完整数量；分母只计最终提交 token。TPOT 按每请求首末输出时间差除以输出数减一。真实测量采用客户端 SSE 时点，需核查回调是否早于下一轮提议、网络缓冲与批传输。仿真时间精确到整数纳秒。

## 可复算的合成结果

三条请求累计输出 14 个 token，TP4 与 TP8 都使用每 rank 100 TFLOP/s、HBM 1000 GB/s、链路 100 GB/s 与整节点 host 32 GB/s 的情景参数。第 0 批已经分歧，固定回放处理 A 的 3 个 prompt token，自由回放处理 A 的 7 个和 B 的 3 个。下面为 InferenceX 口径的虚拟引擎时间与整组输出吞吐；样本足够验证边界，设备精度与 P99 需更大且独立的 GPU 测试集。

| TP | DSpark | 调度 | batch 数 | P90 TTFT (ms) | P90 TPOT (ms) | 整组输出 tok/s |
|---:|---|---|---:|---:|---:|---:|
| 4 | 关 | 固定 | 15 | 56.355 | 4.183 | 196.333 |
| 4 | 关 | 自由 | 8 | 13.656 | 6.418 | 282.094 |
| 4 | 开 | 固定 | 10 | 53.842 | 4.786 | 202.123 |
| 4 | 开 | 自由 | 4 | 20.135 | 12.123 | 289.872 |
| 8 | 关 | 固定 | 15 | 29.763 | 2.479 | 337.032 |
| 8 | 关 | 自由 | 8 | 7.301 | 3.619 | 499.060 |
| 8 | 开 | 固定 | 10 | 27.419 | 2.721 | 355.385 |
| 8 | 开 | 自由 | 4 | 12.730 | 4.704 | 528.048 |

在这条小负载的 TP4 自由分支，开 DSpark 的验证批数更少，P90 TTFT 和 P90 TPOT 却更高。短请求等待当前验证和草稿批结束，较长请求则可在单次回调提交多个 token。由此得到的差异受给定到达时刻、接受模式和同步交付假设影响。[输入与每轮决定](../evidence/dspark/arrivals-and-rounds.json) · [四卡结果](../evidence/dspark/tp4.json) · [八卡结果](../evidence/dspark/tp8.json)

## 输入与输出

输入中 `requests[].output_ids` 保存 on 臂最终交付的 token，可选 `off_output_ids` 保存 off 臂的独立输出。两臂允许产生不同文本和输出长度；报告给出 `same_committed_outputs`。当输出不同时，评价实际提交吞吐时需同时核对质量与生成长度。外部会话使用 `source_kind=external_schedule` 及真实 `world_size`。每个请求的 `drafts` 按解码轮保存 `proposed_ids`、`accepted_count` 与 `sampled_id`，首次 prefill 采样单独记录。零候选的普通解码步也需一条空提议记录。每个臂的 `schedules` 记录有序批次，每位成员为请求 ID、逻辑 KV 位置 `before` 和目标输入宽度 `scheduled`。EOS 与长度上限在状态机内裁剪 committed 前缀。

输出 `on/off → fixed/free → events[请求ID]` 给出提交时间与 token，逻辑回滚在每一轮的 `kv`。同分支的 `steps` 给出目标与草稿开销、目标采样行数与最终输出数。`scores` 保留各计量口径；`comparisons.on_minus_off` 提供两个开关之间的有符号差，`first_shape_difference` 为同开关下固定与自由的第一个分歧。

完整 drafter 日志用可选 `drafter_after` 表示，结构为请求 ID → 十进制 post-target KV 位置 → 实际产生的 token ID 列表。用例中 A 在最终位置 14 仍产生 5 个草稿 token，计入费用并排除出全部交付指标。固定回放校验每个观测位置，独立的自由回放只重用能匹配的 frontier；分批变化新增的纯 prefill 位置只计播种。

## 用四个服务会话计算误差

完整作业在同一节点先后启动四次服务。配对工具核对模型 revision、计划时间、tokenized prompt、输出配额、设备、软件与 Engram 放置，以计划到达时间驱动四组回放，并保留各会话的实际发起偏移。开关分别保留自身输出 ID；若文本不同，先检查输出差异，再解释性能变化。实际 issue 抖动、客户端传输和主机回调都可能进入端到端残差。

```bash
c=evidence/dspark/http
.venv/bin/python -m uni3sim_pro.dspark_pair \
  --off "$c/off-observed" --on "$c/on-observed" \
  --off-control "$c/off-control" --on-control "$c/on-control" \
  --out runs/dspark-http-reproduced
```

`comparison.json` 保存两种计量口径的客户端指标、固定／自由预测相对观察会话的有符号误差和百分比，以及同一开关下观察会话相对无钩子会话的差异。需要用独立微基准定价时，在上述命令追加 `--rates PATH` 并使用新输出目录。速率字段和单位见报告的 `assumptions.rates`。当前四会话演示没有使用 GPU，CPU 时间与硬件 SLO 选型分开解读。[回滚验收](DSpark验证与回滚.md) · [集群迁移命令](DSpark集群校准.md)
