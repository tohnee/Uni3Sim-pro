# DeepSeek 1017 逐 token 路由与 Engram 地址

2026-12-03。CPU 已验证独立 JSONL 观测的导入和固定/自由两种回放。集群仍需提供 GPU 服务真实产生的 router top-k 或 Engram 地址观测。当前服务采集器给出客户端 token 与调度 batch。算子级观测须由所部署引擎的额外观测代码提供。

## 观测位置和行数

| 类型 | 每个已处理的绝对 token 位置上的观测 | 分布式汇总方式 |
|---|---|---|
| `routes` | 每个执行的文本主干层记录路由器选出的六个不同专家，编号 0–383。编号是完整全局专家编号。 | TP 内每层保留一组全局路由。去除同一逻辑路由在多 rank 上的重复副本之前先检查一致性。 |
| `engram` | 零基层号 1、14 各记录 24 个行号，顺序为二、三、四元组，每组八个 hash head。 | 确认部署版本的分片方式，按全局 bucket 顺序集合各 rank 的查询。地址位于当前层的逻辑嵌入表中。 |

`position=0` 是 prompt 首 token。长度为 P 的 prompt、长度为 O 的输出访问位置 `0..P+O-2`。最后返回的一个输出还未送入下一次 forward。输入 ID、输出 ID、请求 ID 和到达时刻必须与本次服务端 schedule 匹配。相同文本出现在两个请求中仍使用各自的请求 ID。

`reference` 每个已处理位置采 40 个路由层。可选 `ced_bounded` 情景中，prompt 前 `max(P-128,0)` 个位置采层 0–19，剩余 prompt 和 decode 位置采层 0–39。启用该策略时需确认服务器执行了相应的 CED 优化。1017 文本主干的 router 与 Engram token hash 属于两个独立的观测位置。模型的视觉层和 DSpark 的额外三个预测层不属于本轨迹。[官方固定配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) · [官方 forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py)

## JSONL 格式

首行标识模型、调度、会话、TP 和采集来源。后续行可以乱序，导入时会逐项检查。下面的 Python 展示如何从集群作业的 `trace.json` 生成首行。应将独立观测进程实际记录到的 session UUID、模型 revision、TP 和 token 哈希与首行各字段逐项核对后再合并文件。新作业的会话 UUID 由启动器传给引擎和客户端，schedule 中保留同值。历史输入缺少该字段时，导入器能校验两份 journal 之间的 session ID、工作负载和 batch 内容，无法单独证明旧 schedule 出自该 UUID。

```python
import json
from pathlib import Path
from uni3sim_pro.text_replay import digest, request_hashes

trace = json.loads(Path("trace.json").read_text())
header = {
    "kind": "meta", "schema": 1, "session_id": trace["session_id"],
    "model": trace["model"], "revision": trace["revision"],
    "world_size": trace["world_size"], "modality": "text", "speculative_tokens": 0,
    "prefill_policy": "reference", "request_hashes": request_hashes(trace["requests"]),
    "workload_sha256": digest(trace["requests"]), "schedule_sha256": digest(trace["steps"]),
}
router_header = dict(header, source_kind="external_router_export")
engram_header = dict(header, source_kind="external_engram_export", address_space="layer_global")
```

路由数据行的字段为 `request_id`、`position`、`layer`、`expert_ids`。Engram 数据行前面三个字段相同，第四个为 `row_ids`，必须恰有 24 个整数。导入器接受 `layer_global`（层内表地址，包含各 bucket 的起始偏移）或 `bucket_local`（已减去偏移）；两种格式都验证 bucket 边界。采集者需要把 kernel 接口使用的物理地址、rank 内地址先还原成上述逻辑行号之一。逻辑访问次数可用于检验模型；HBM、PCIe、NUMA 实际带宽和与算子的重叠量另采 profiler 数据。

## 合并和复现

分别采集的两个 JSONL 可以按需提供一个或两个。已含 ledger 的轨迹也可在下一次命令中追加另一种记录。输出文件采用新路径。

```bash
python -m uni3sim_pro.ds41_ledgers \
  --trace trace.json --routes router-observed.jsonl --engram engram-observed.jsonl \
  --out schedule-with-observations.json

python -m uni3sim_pro ds41 replay --trace schedule-with-observations.json \
  --world-size 4 --cap 4 --budget 1024 --prefill-policy reference \
  --engram-placement host --engram-cache-rows 0 \
  --client client.json --out replay-with-observations.json

python -m unittest -v tests.test_ds41_ledgers tests.test_ds41_replay
```

示例中的 world size、cap、budget、表放置和缓存行数都应替换为实测作业的值。`--client` 指向同会话客户端采集器的完整报告（含 `workload` 和 `client_trace`）。`ledger_provenance` 记录导入的源文件 SHA-256、条数及规范化内容摘要。CLI 重新核对合并文件中的到达轨迹、token、batch、TP 和 ledger 内容。同一份观测用于两个回放分支，每个分支从独立冷缓存开始。

缺少独立 router 观测时，报告标记 `synthetic_deterministic`。缺少独立 Engram 地址时，报告标记 `checkpoint_token_hash`，由固定 checkpoint 的归一化词表映射和哈希从输入 ID 重建逻辑地址。CPU 用例核对了这一重建路径与显式全局地址输入在两种回放中的逐步一致性。
