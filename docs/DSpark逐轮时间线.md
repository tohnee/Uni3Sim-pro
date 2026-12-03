# DSpark 逐轮时间线

适用于固定 DeepSeek-V4.1-Flash-1017、vLLM 0.34.0、TP8、Engram 放在主机的同步 observed 会话。完成的会话目录包含 scheduler、每个 GPU rank 的原始阶段记录和客户端 token 流。用工程 CPU Python 即可离线导出完整时间线，输出文件使用新路径。

```bash
.venv/bin/python -m uni3sim_pro.dspark_timeline --session "$session" --out "$session/timeline.json"
```

| 输出位置 | 观测与解释 |
|---|---|
| `batches` | 保留 1 起始的原生非空批号。对齐同会话八个 rank 的设备 UUID、请求 ID、输入位置和执行宽度。只接受同一主机 boot 时钟域。独占启动阶段的额外请求可排除，混入实验 batch 的未知请求会触发错误。 |
| `rank_times` | 每 rank 的目标 forward、验证/采样、草稿 proposer 时长取自该 rank 的 CUDA events。无投机时验证阶段仍包括正常目标采样。CPU 测试服务输出 `synthetic_worker`；其阶段数值是形状驱动的夹具数据。 |
| `critical_gpu_ns` | 对每 rank 的三个互斥阶段求和，取最大值。对应 rank 和三项分解见 `critical_rank`、`critical_phase_ns`。`target_ns`、`verify_ns`、`draft_ns` 各自取该阶段的最大值，三者可能发生在不同 rank。 |
| `schedule_ns / update_begin_ns / update_end_ns` | 三者均为本机绝对 monotonic ns，分别标记调度返回、scheduler 处理模型输出的开始和结束。更新区间覆盖逻辑 KV 游标调整、输出裁剪等 CPU 工作；GPU 物理页回收仍需另测。`phase_host_bounds` 描述主机调用边界。CUDA elapsed time 是区间长度。 |
| `requests[请求 ID]` | 每个请求保留全部 prefill chunk 与 decode 轮。`proposal_producer_batch` 指向本轮送验草稿的生产批；`drafted_after_ids` 记录本批产生的下一轮候选。`drafted_unverified_count` 保留被截短或请求完成后未再送验的数量。 |
| `committed_ids / kv_after` | 在独立客户端完整输出中按绝对位置检查提交 ID。利用 raw sample 数推导接受数，再扣除验证未保留及停止裁剪的位置，与调度器最终逻辑 KV 游标比对。 |
| `packets` | 每个条目是一条非空 SSE token 消息与本轮提交的交集。index 从 0 开始，start/end 为整条输出上的左闭右开区间。允许一个 SSE 跨多轮或一轮被拆成多条 SSE，重复 token 也按位置精确关联。SSE 时间取 HTTP 客户端解析完整消息的单调时钟。该端点无法给出 TCP 分段、网卡到达或逐 token 独立生成时刻。 |

真实 GPU 的三段计时与主机单调时钟没有共同绝对零点。逐轮分析可比较区间长度、同一次请求首末提交与收包时差，仍需独立无钩子会话评估同步 CUDA events、journal 写入和客户端传输对 TTFT/TPOT 的影响。归档的 CPU 夹具只验证关联和计算流程。采集使用固定版本的 [vLLM 调度器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py) 和 [GPU 模型运行器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/model_runner.py)。
