# SXM 发布验证数据

2026-12-02。本目录中所有 GPU 价格、CUDA 时间和服务观测示例均由测试夹具生成。两种目标使用不同的人工算子价格，让回放能够检测串用成本表。CPU Gloo 日志来自本机的真实两个 PyTorch 进程。两台 NVIDIA 目标机器的测量数量均为零。

| 证据 | 验核内容 |
|---|---|
| [H20 示例](h20-sxm-141gb) · [H100 示例](h100-sxm-80gb) | 每个目录都有两份原始算子样本、独立成本表、四组 scheduler/rank/client 轨迹、独立 NCCL 夹具和分项报告。每套 26 类 primitive、291 个训练形状、157 个互不重复的留出形状 |
| [双平台对照](fixture-comparison.json) | 同一逻辑到达计划，两种价格模型、两个 custom arm、固定回放及自由调度。硬件速度比为空 |
| [H20 计划](h20-plan.json) · [H100 计划](h100-plan.json) | 精确设备身份、来源、算子覆盖和真机默认服务负载 |
| [CPU Gloo 日志](cpu-gloo.log) | macOS arm64、PyTorch 2.8.0，实际两 rank 的 BF16 O 投影、sum AllReduce、logits AllGather、双向点到点与逐元素读写数值检查 |
| [完整单测](../tdd/sxm-full.log) · [TDD 日志目录](../tdd) | 第 45–57 组保存了开发前失败与实现后通过的日志。另有从 ZIP 全新解压、编译和测试的旁置 validation.json |

示例轨迹每个评估 arm 有 2 个请求、4 个步骤、296 个逻辑 collective。成对 rank 记录为同一次 collective 的两个观察端。三种消息的每 rank 输入分别为 40,960 B AllReduce、303,872 B AllGather 和 10,240 B AllReduce。在夹具的 custom-on 样本中，303,872 B AllGather 的内层 rank-max p50 是 18.2 µs，慢 rank 外层余量是 2.5 µs。它们给出可复核的字段和单位。服务器运行后用相同字段报告实测值。

CPU 上复算已有示例无需重新生成 fixture。在工程根目录运行。

```bash
python3.11 scripts/bootstrap.py
.venv/bin/python -m uni3sim_pro sxm replay --profile evidence/sxm/h20-sxm-141gb/profile.json --run evidence/sxm/h20-sxm-141gb/serving --backend conformance --out runs/h20-reread.json
.venv/bin/python -m uni3sim_pro sxm predict --profile evidence/sxm/h100-sxm-80gb/profile.json --workload config/qwen-tp2-plan.json --out runs/h100-demo.json
```

若有 PyTorch 2.8.0，可在当前系统配置 Gloo 的回环接口后另外运行数值测试。Linux 常见回环接口为 lo，macOS 为 lo0。

```bash
GLOO_SOCKET_IFNAME=lo python -m torch.distributed.run --master-addr 127.0.0.1 --master-port 29754 --nproc-per-node 2 -m uni3sim_pro.sxm_probe --cpu-transport
```
