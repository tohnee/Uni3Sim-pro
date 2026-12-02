# 导入 GLM-5.3-Flash 实测专家路由

额外的 worker 层采集器或独立运行环境可以导出 JSONL。首行记录测量会话、模型 revision、TP 和每个请求的输入/输出 token 指纹。后续每条记录提供一个请求、一个绝对输入位置和一个零起始 MoE 层的完整 8 个专家编号。将独立采集器记录的真实请求 ID 映射为调度轨迹中的逻辑 ID。TP 切分专家矩阵时各 rank 的路由应一致，导出方先核对 rank 再为每组事件保留一条。以下示例在采集器端执行，变量来自该端实测。

```python
import json
from uni3sim_pro.glm_model import MODEL, REVISION
from uni3sim_pro.glm_routes import request_hashes
header = dict(kind="meta", schema=1, model=MODEL, revision=REVISION, world_size=measured_tp,
              session_id=measured_session, source_kind="external_router_export",
              request_hashes=request_hashes(measured_requests))
with open("expert-ids.jsonl", "x") as f:
    print(json.dumps(header), file=f)
    for rid, pos, layer, ids in measured_router_events:
        print(json.dumps(dict(request_id=rid, position=pos, layer=layer, expert_ids=list(ids))), file=f)
```

`measured_requests` 中每个请求含 `id`、`prompt_ids`、`output_ids`。两个哈希分别采用 UTF-8、无空格的十进制整数 JSON 数组和 SHA-256。位置范围为 0 至 `len(prompt_ids) + len(output_ids) - 2`（含两端），最后一个已输出 token 尚未进入下一次 forward。层为 3–44，已排除三个 dense FFN。每组 8 个专家互异，取值为 0–287。会话可单独采集；固定和自由调度使用同一份按请求和绝对位置索引的路由。该流程默认固定路由进行反事实重放，批处理或底层数值变化可能改变实际专家决策。

```bash
.venv/bin/python -m uni3sim_pro.glm_routes --trace runs/joined.json --journal expert-ids.jsonl --out runs/with-routes.json
.venv/bin/python -m uni3sim_pro glm replay --world-size 8 --trace runs/with-routes.json --budget 512 --cap 4 --out runs/route-replay.json
```

第二行的卡数、预算、请求上限需对应待评估会话。工具校验调度、模型、TP、两组 token 指纹、每个位置的完整层覆盖和专家 ID；重复行与缺行会终止导入。合并结果保留原始路由文件的 SHA-256。默认 Slurm 作业只采 scheduler 和客户端，实际 expert ID 需要额外采集器。默认模拟的确定性均匀路由仍可用作分析对照。
