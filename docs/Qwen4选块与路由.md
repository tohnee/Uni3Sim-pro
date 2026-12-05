# 在 Qwen4 服务中记录实际选择的压缩块和专家

**2026-12-05，TP8，纯文本，关闭 MTP。** [采集器](../uni3sim_pro/qwen4_observe.py)保存索引器实际返回的块号与路由器选出的逻辑专家号，关联到推理请求和 token。首轮上机可直接检查“哪个请求、哪个位置、哪一层、哪个 rank 的选择不同”。[集群命令](逐rank集群复现.md)会分别保留观察会话和独立无钩子会话，并产出 `rank-analysis.json`。目前通过了 CPU 验证和官方镜像内源码核对。H20×8、H100×8 的采集覆盖率、派发与性能仍待实测。

## 采集点的依据

模型参数以 [Qwen 官方检查点](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json)为准。40 层中，10 层使用 QSA，索引为 3、7、…、39，压缩率 4，完整块预算 512，另处理当前未满块的尾部。每层每个 token 的路由选择 8 个专家，逻辑专家总数 256。

为避免把公开主分支与离线镜像混用，本次从 [vLLM 官方容器](https://hub.docker.com/r/vllm/vllm-openai)的固定 Linux/amd64 镜像直接提取安装层。核对了清单中第 30 层（从 0 开始计数）的 251,859,073 字节、SHA-256 和实际安装文件。镜像标签中的构建提交 `f247de72` 在此次公开 GitHub 查询中返回 404。[源码核对清单](../config/qwen4-observer-contract.json)保留完整镜像、层和 8 个文件的摘要及相关函数行号，可以在离线机器上复查。关联的 [公开 QSA 索引器](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/models/qwen4_exp/nvidia/qsa_indexer.py)、[MoE 路由器](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/model_executor/layers/fused_moe/router/base_router.py)和[融合路由采集入口](https://github.com/vllm-project/vllm/blob/0905896b6656eb0669771b5ef999c44a6e74a77b/vllm/model_executor/layers/fused_moe/routed_experts_capturer.py)可辅助阅读，其中部分文件与容器有差异。

| 记录 | 钩子与时机 | 数值语义和边界 |
|---|---|---|
| QSA 选块 | 在每个 `layers.i.self_attn.indexer` 的模块 forward 完成后，立即复制返回值中的 `selected`。随后读取同一次 forward 的 metadata，复制 `logical_positions` 和 `token_to_req` | 输出行宽 512，保留 kernel 返回的顺序，剥离末尾的 −1。编号是请求内完整压缩块的零基索引。拒绝重复、未来块、异常填充和行数不一致。当前未压缩尾部单独计数。未采索引分数、物理页号或实际 HBM 事务 |
| MoE 路由 | 在 `layers.i.mlp.experts` 的模块化路由器注册 `set_capture_fn`，时点在路由计算完成、逻辑 ID 映射为物理 ID 之前。若单体融合内核明确支持路由采集，则安装上游 `RoutedExpertsSink` | 逐行保留 8 个互异的逻辑 ID。已有回调继续收到原张量。绕过这些入口的融合实现会报告缺层。未采专家权重、概率、物理 EP 分发或丢弃后的容量 |
| 记录时钟 | 在 producer 所在流上即时复制共享缓冲，worker 在采样和计时完成后再转换为 CPU 列表 | 每层 QSA 可复用同一输出缓冲。即时复制避免后续层覆盖，同时会增加 GPU 工作和内存占用。D2H、校验、JSON 写入会影响后续批次和客户端收包。无钩子会话用于量化这种影响 |

选择矩阵的第一维遵循模型实际输入行。worker 的 `runner_members` 保留重排后的请求次序，用 `before` 和 `scheduled` 展开，每个请求内部的位置连续。固定镜像的两份 QSA 元数据分别提供请求索引和位置，二者均需逐行一致。即使两个请求的前缀长度相同，交换其行也能检出。没有 metadata 接口的测试替身通过 `positions` 参数检查位置，原始日志的 `qsa_row_binding` 记录校验途径。MoE 输入行依赖纯 TP、eager、禁用投机和序列切分的执行条件，按同一 runner 顺序映射。偏离这些条件需重新核对绑定。

## 合并、诊断与条件回放

1. [统一合并器](../uni3sim_pro/rank_analysis.py)过滤预热并核对会话、检查点、批次和设备。每个 rank 的请求内部 ID 会映射为客户端 ID。随后 `enrich_qwen` 按每个 rank 自己的 runner 排序展开。必须覆盖每个请求的全部计算位置，最后一次交付的 token 不再作为下一轮输入。
2. 分别统计 QSA 和 MoE 的预期行数、实际行数、缺失层次数、不同 rank 的集合分歧、同集合不同顺序次数。缺失或分歧保留首次发生的上下文。QSA 另核对块数是否等于 `min((position+1)//4,512)`。合法但数量不足的选择仍保留，并单独报告 `cardinality_mismatches`。若 `budget_limited_rows=0`，该负载没有检验从超出预算的候选中筛选。
3. 一类数据只有在所有 rank 全部覆盖、集合一致时才能导入。仅顺序不同可计费，因为当前模型只使用集合。导入时以 rank 0 的顺序保留原始 ID，按请求、位置、层建立 `qsa_blocks` 和 `routes`。每类字段都带摘要，绑定检查点、TP、会话以及请求和调度的 SHA-256。更改原始输入或字段后，回放校验会拒绝旧来源。统计中 `rows` 含全部 rank，`by_phase_layer` 仅计一份逻辑数据，分别汇总 prefill/decode 的被选块数、尾部和专家直方图。
4. 分析器保留原有预测，另给出 `qwen_observations.replay`。两条条件回放均使用采到的同一组 token 选择，改变批次时按请求和位置重新检索。QSA 按每个实选块 4 个 token 加上未满块长度计费，MoE 按同一层和批次的专家并集估算权重流量。若缺一类观测，另一类仍可独立计费，检查 `coverage.*.imported`。**条件回放假设重排后同一 token 的选择不变，它能定位误差来源，不能证明预测器在新请求上的准确率。** 若 QSA 选择数量相同，交换块号不会改变当前成本，局部性和缓存命中尚未建模。独立控制组不使用来自观察组的选择。

## 复查方法

从工程根目录在 CPU 上运行。第二条命令需要带 PyTorch 的解释器。测试采用人工生成的分数，PyTorch 实际执行 top-k、模块 hook、共享缓冲重用与复制。它覆盖位置 2,051 时 513 个候选块中选择 512 个，并逐项核对 10 层 QSA、40 层专家 ID。

```bash
.venv/bin/python -m unittest tests.test_qwen4_observe -v
python3 -m unittest tests.check_qwen4_rank_tensors -v
```

准备镜像后可在集群离线核对安装文件。文件摘要有差异时，检查对应新实现是否仍提供相同的张量、单位与映射。

```bash
"$QWEN4_PYTHON" - <<'PY'
import hashlib, importlib.util, json
from pathlib import Path
spec = importlib.util.find_spec("vllm")
root = Path(spec.origin).parent
contract = json.loads(Path("config/qwen4-observer-contract.json").read_text())
for name, item in contract["files"].items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    print("match" if actual == item["sha256"] else "diff", name, actual)
PY
```

上机先用短请求验证各层触发，再用 [2,055-token 请求计划](../config/rank-boundary-plan.json)和至少 4,096 的上下文上限复核首个超预算位置。原始文件是观察目录的 `rank-0.jsonl` 至 `rank-7.jsonl`，各批包含 `observations` 与 `runner_members`。**先查覆盖，再查集合，再比较成本。** 完整采集会保存全部行，长提示会显著增加体积和观测开销。首轮请仅跑小批量，控制保存原始轨迹的磁盘空间。两款 GPU 的真实选块、专家偏斜、各 rank 一致性、回调覆盖、采集开销和无钩子指标都未实测。
