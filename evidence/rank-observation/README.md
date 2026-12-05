# 八进程 CPU 校验记录

2026-12-05 · [运行命令](../../docs/逐rank集群复现.md) · [指标与误差口径](../../docs/逐rank回放诊断.md) · [TDD 记录](tdd/) · [下载与全量回归](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.05-rank-observation)

本目录有三种证据。[DeepSeek](ds41/) 与 [Qwen4](qwen4/) 子目录是本机通过 HTTP/SSE 发出的短请求，两次独立启动分别进行无钩子对照与带钩子观察。八个 worker 进程运行模拟的设备、通信和张量决策。调度器与客户端记录本机时间，worker 的流时间是合成值。每个模型均排除 8 批预热，分析另外 8 批。请求 ID 和输出 token 已核对。固定与自由指标来自同一份实际发出轨迹。下表列出一次运行的 InferenceX 视图，新的回环会话的时延会波动。表中各分支计时范围不同，无法估算真实 GPU 的预测精度。

| 模型 | 分支 | P90 TTFT (ms) | P90 TPOT (ms) | 输出 tok/s |
|---|---|---:|---:|---:|
| ds41 | fixed | 16.291 | 6.479 | 290.03 |
| ds41 | free | 12.699 | 4.883 | 404.76 |
| ds41 | observed | 10.878 | 1.753 | 525.80 |
| ds41 | control | 9.310 | 0.012 | 644.59 |
| qwen4 | fixed | 8.489 | 3.020 | 501.11 |
| qwen4 | free | 5.963 | 2.621 | 753.59 |
| qwen4 | observed | 91.875 | 17.596 | 70.22 |
| qwen4 | control | 12.724 | 0.045 | 559.66 |

ds41 的固定批时长 MAE 为 2.999 ms，首个自由分歧索引为 1。qwen4 的固定批时长 MAE 为 10.750 ms，首个自由分歧索引为 1。

[DeepSeek 诊断](ds41/rank-analysis.json)与 [Qwen4 诊断](qwen4/rank-analysis.json)包含原始批号、各 rank 外层与内层时长、签名误差和配对控制组。模拟服务每批只发两条通信，故意少于结构模型。诊断会报告首个序列差异，并停止按序比较单条耗时。不能用这个反例拟合小消息参数。侧流查表与计算的合成交集为 300 ns，仅验证区间计算。Qwen 短计划检查 1,760 行选块和 7,040 行路由，这些计数包含全部八个 rank。张量内容为测试数据。另有跨 2,048-token 边界的 [PyTorch 选块测试](../../tests/check_qwen4_rank_tensors.py)。

[gloo](gloo/) 存放两个模型真正运行八进程 CPU Gloo 的数值片段，每次使用 CPU 输入张量。结果记录逻辑维度、校验信息及来源。目标 SKU 字段用于选择配置。无需模型权重，不能据此推断 GPU 性能。装有 PyTorch 的独立环境可运行以下命令，Mac 若需指定回环网卡可先设 `GLOO_SOCKET_IFNAME=lo0`。

```bash
tmp="$(mktemp -d)"
python3 -m uni3sim_pro.ds41_probe cpu --tp 8 --target h100-sxm-80gb --phase decode --engram-placement host --out "$tmp/ds41.json"
python3 -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29501 --nproc-per-node=8 -m uni3sim_pro.qwen4_micro cpu --tp 8 --target h100-sxm-80gb --context 2052 --rows 1 --out "$tmp/qwen4.json"
```

[tdd](tdd/) 包含从失败到通过的阶段记录，以及分别运行的真实张量和上游源码复核。失败记录可包含缺失模块、错误时间或不同步的观测。源码复核运行固定引擎的 Python 调用链，设备为测试替身。完整源码来源和复跑方法见[采集点说明](../../docs/逐rank采集.md)。集群涉及用户输入时应自行选择可发布的合成请求，原始 rank 日志和 profiler 文件可能含敏感元数据。
