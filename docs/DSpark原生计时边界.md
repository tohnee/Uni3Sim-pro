# vLLM 0.34.0 的 DSpark 阶段计时

2026-12-03 核对了官方 v0.34.0 标签的引擎、调度器、GPU worker 和 GPUModelRunner 源文件。工程在观察会话的 `--scheduler-cls` 和 `--worker-cls` 接入，要求单节点、TP8、PP1、同步 eager、Engram 放主机。无钩子作业使用原始 worker 和调度器。TP 的每个进程单独写文件，真实时间和 UUID 需在 H20、H100 上采集。

| 观测字段 | 原生边界 | 可解释范围 |
|---|---|---|
| `schedule_ns` | 非空 schedule 返回、发送给 executor 之前的主机 monotonic 时刻 | 批次离开调度器的时间。已包括既有调度观察器在 schedule 中的记录工作。 |
| `target_ns` | Worker.execute_model 入口、返回处在当前 CUDA 流放置的两个事件 | 包含该 target forward 提交流中的执行、依赖等待和可能的主机提交空隙。涵盖整批的 prefill/decode/验证候选前向。 |
| `verify_ns` | GPUModelRunner.sample 的 CUDA 事件跨度 | 含 LM head 和采样；有草稿时含拒绝采样，无草稿时为普通采样。 |
| `draft_ns` | 当前 batch 的 speculator.propose 调用内的 CUDA 事件跨度 | 对应本批产生的后续提案。区间外的 prepare_propose、结果拷贝、后台流与客户端传输单独形成残差。若本批没有调用 propose，记录 0，省略其主机区间。 |
| `update_begin_ns`、`update_end_ns` | 原生 Scheduler.update_from_output，排除外层两个观察器的快照和写日志 | 包含在 CPU 更新 KV 游标、处理终止、提交可见 token 等操作。KV 回滚由前后游标和被裁剪位置验证。单次回滚的独占 CPU/GPU 时间仍待专门测量。 |
| `phase_host_bounds`、`device_complete_observed_ns` | 每阶段事件录制调用的主机 enter/exit；本批最后一个相关事件已同步后的主机时间 | 可与同一 Linux boot 的 scheduler 和客户端时钟对齐。CUDA elapsed time 是单卡相对时长；无法从 enqueue 时刻直接推导设备绝对执行起点。 |

固定模型与接口依据为 [GPU worker](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py)、[GPUModelRunner](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/model_runner.py)、[同步引擎 step](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py) 及 [Scheduler.update_from_output](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py)。

`phases-scheduler.jsonl` 按非空批次排序。每条记录保存请求引擎 ID、步前逻辑位置、安排的位置数、实际送验 ID、原始验证结果、最终提交 ID 与步后逻辑位置。`phases-rank-0.jsonl` 至 `phases-rank-7.jsonl` 保存对应批次成员、设备 UUID、三个阶段的相对时长和主机时间边界。各文件显式记录会话、boot clock 与来源。GPU CUDA 事件在该观察批次末同步，逐批写日志，因此判断客户端延迟和吞吐时须使用独立无钩子会话来量化观察开销。

CPU 契约测试通过与原生相同的调用次序，核对计时器的 current stream、时长单位转换、on/off 情形、回滚和停止裁剪，以及两个观察器的写入边界。可执行 `.venv/bin/python -m unittest -v tests.test_phasecal_timing`。[测试与接口用例](../tests/test_phasecal_timing.py)
