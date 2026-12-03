# DeepSeek-V4.1-Flash-1017 回放与离线验收

本文记录无投机基线。后续 DSpark 版本的开关对照、逐 token 日志、逻辑 KV 回滚和硬件验收见[四组回放](DSpark四组回放.md)和[集群作业](DSpark集群校准.md)。

2026-12-03。工程已接入单节点 TP4 和 TP8、EP1 的纯文本主干，禁用投机解码。CPU 上验证了调度、逻辑访存、数值微基准和采集接口。H20 SXM 141GB 与 H100 SXM 80GB 的 CUDA 性能、完整模型装载与预测误差仍需实测。模型 revision 为 `08c8657f02291e11b6f6b63e0e16014f8e748518`，复现依据为固定 checkpoint 和 vLLM 0.34.0。[模型发布原件](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) · [vLLM 配方](https://github.com/vllm-project/vllm/blob/v0.34.0/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)

## 从发布包复现

在解压后的工程根目录运行。选取新的输出文件名，保留每次会话的来源。CPU 回放只需 Python 3.11 和包内依赖，bootstrap 会从随包源码恢复固定 Uni3Sim。Gloo 数值微基准另需 CPU PyTorch，CUDA 作业使用单独准备的 Linux 运行时。

```bash
python3.11 scripts/bootstrap.py
for tp in 4 8; do
  .venv/bin/python -m uni3sim_pro ds41 replay --trace evidence/ds41/trace.json \
    --world-size "$tp" --engram-placement host --prefill-policy reference \
    --out "runs/1017-tp$tp.json"
  cmp "runs/1017-tp$tp.json" "evidence/ds41/tp$tp.json"
done
.venv/bin/python -m scripts.ds41_mechanisms --out runs/1017-mechanisms.json
cmp runs/1017-mechanisms.json evidence/ds41/mechanisms.json
.venv/bin/python -m unittest tests.test_ds41_session tests.test_ds41_ledgers -v
```

## 已验证的结果

固定回放按记录的成员、绝对位置和步长定价。自由调度把相同请求交给固定上游 Uni3Sim 调度后端，在每一批重新计算 prefill、decode 或混批的工作量。三个请求共 17 个 prompt token、8 个输出 token。三个首 token 在各自最后一个 prefill 步产生，后续共执行 5 个 decode 位置。两种 TP 都从第 0 批开始分歧：固定只处理长请求的前 4 个位置，自由调度同时处理长请求 9 个和短请求 3 个。相同路由和 Engram 地址按请求绝对位置取用，两个分支的缓存分别从冷态开始。[输入轨迹](../evidence/ds41/trace.json) · [TP4 原始输出](../evidence/ds41/tp4.json) · [TP8 原始输出](../evidence/ds41/tp8.json)

| TP | 回放模式 | batch 数 | P90 TTFT，ms | P90 TPOT，ms | 输出 tok/s，整组 |
|---:|---|---:|---:|---:|---:|
| 4 | 固定 | 6 | 30.777 | 13.509 | 189.46 |
| 4 | 自由 | 4 | 24.011 | 10.144 | 223.93 |
| 8 | 固定 | 6 | 16.884 | 7.507 | 339.11 |
| 8 | 自由 | 4 | 12.815 | 5.515 | 408.39 |

表中为未校准的 CPU 情景预测。输入使用确定性合成专家、按 checkpoint 推导 Engram 地址，假设主机有效带宽 32 GB/s、每 rank 算力 100 TFLOP/s、HBM 1000 GB/s、互连 100 GB/s。表采用 InferenceX 口径，时间端点在虚拟引擎；归档同时记录 MLPerf Server 口径、每请求时点和 GPU 分母。正式服务另取客户端 SSE 时点。三请求样本适合检查首包与末包计算，估计 P99 或比较 GPU 选型需独立负载和足量样本。

| CPU 检验 | 可复核的观测 | GPU 上要比对的量 |
|---|---|---|
| CSA2 与 CED | 4 个全局 KV 源、8 个选址源按层复用。257-token 跨 chunk 提示下，参考 prefill 累计 5,140 个 decoder 层×token，bounded 为 2,560；后续 decode 均为 60。 | 按层物理页、KV dtype、临时 index buffer、边界写入和 kernel timeline |
| Engram | 同一重复输入中，TP4 无缓存逻辑 prefill 主机读取 3,256,704 B；假设每 rank 缓存 64 行后为 76,032 B。设备驻留逻辑主机读取为零。 | NUMA、pinned DRAM/UVA、实际 PCIe 事务、缓存命中与计算重叠 |
| MoE 与通信 | 每个执行位置选 384 个专家中的 6 个，并计共享专家；支持从独立 journal 导入相同 token 的专家 ID 和 Engram 行地址。四/八进程 Gloo 执行了 10 个原语。 | 真实专家偏斜、量化与融合 kernel、每 rank 等待、NCCL/自定义归约实际耗时 |
| 端到端 | 本地回环 HTTP 模拟服务运行 observed 和 control 两个独立会话，各完成 3 个请求、28 个输出 token；observed 的固定与自由分别为 28 和 13 批。 | 实际 vLLM 的首末 token、观察开销、独立测试集 TTFT/TPOT 和吞吐误差 |

[计算与存储口径](DeepSeek-1017计算与存储.md) · [12 个机制对照](../evidence/ds41/mechanisms.json) · [四进程 Gloo](../evidence/ds41/gloo4.json) · [八进程 Gloo](../evidence/ds41/gloo8.json) · [HTTP 观察会话](../evidence/ds41/loopback-observed) · [独立客户端对照](../evidence/ds41/loopback-control)

## 上机顺序

1. 按手册在联网制备机固定镜像、依赖、tokenizer 和 48 个权重分片，迁到离线节点。H20 和 H100 各跑 TP4/TP8 的 prefill、decode 微基准。保留每个 rank 的原始样本、实际设备拓扑和软件版本。[集群脚本与完整命令](DeepSeek集群环境.md)
2. 完整模型按 H20×4 host（实验）、H20×8 device（实验）、H100×8 host（官方配方硬件）分别建立 observed/control。H100×4 的本期入口为微基准。先在两种 GPU 的 TP8 用相同 host 放置做跨卡对照，再在 H20×8 切换 host/device 判断 Engram 放置的影响。每次使用同一到达计划和独立输出目录。
3. 同一会话先看固定批次与逐项算子误差，再看自由调度首个不同 batch 的到达、长度、预算和缓存状态。采集器保留观察会话的 UUID，支持导入外部专家和地址记录；当前集群作业自动采集调度和客户端，实际专家/地址 journal 需从另行插桩的运行时导出。[记录格式与绑定校验](DeepSeek观测轨迹导入.md)
4. 用留出会话检查 P90/P99 TTFT、TPOT、输出 tok/s/GPU、观察钩子开销与 SLO 选型结果。当前计数可检验数据路径，硬件重叠、权重驻留、实际工作区和误差排名留给上述实测。DSpark 的草稿、接受和回滚留到下一阶段。
