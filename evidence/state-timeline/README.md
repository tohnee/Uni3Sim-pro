# 如何读这批 CPU 证据

[方法、结果与复现命令](../../docs/统一状态与依赖时间线.md) · [独立事件审计](audit.json) · [TDD 失败和通过记录](tdd/)

每个目录含两个模型的输入 `*-trace.json`、逐事件输出 `*.json.gz` 和汇总 `summary.json`。一份输出包含固定、自由两个分支。每个分支保留实际组批、逐请求交付、每批依赖图和关键路径。所有输入都为合成轨迹。时延和带宽都是情景假设。

| 目录 | 改变的实验条件 |
|---|---|
| [tp4](tp4/summary.json) | 四 rank、短提示 |
| [tp8](tp8/summary.json) | 八 rank、短提示，作为对照 |
| [tp8-boundary](tp8-boundary/summary.json) | 首提示 2,051 个 token，预算 512，跨压缩块与 QSA 选择上限 |
| [tp8-host-stress](tp8-host-stress/summary.json) | 仅将共享主机带宽降至 0.001 GB/s |
| [tp8-packet](tp8-packet/summary.json) | 每个集合操作由 ProtoBridge 单独定价，固定设计、种子和二进制摘要 |

[独立审计器](../../scripts/audit_state_timelines.py)从这些文件重建资源占用和状态版本，核对关键路径、工作量、输出时刻及资源释放。20 条分支轨迹共有 112 批、36,800 个事件、9,888 条通信、25,020 次读、16,462 次写，60 个请求实例全部释放。各目录复用了同一组请求，重复实例不构成独立统计样本。模型轨迹中没有同批覆盖未完成读的实例，这一竞争由单独的合成单测覆盖。审计仅检验归档内部一致性。GPU 与引擎实测见[待测清单](../../docs/统一时间线离线复现.md)。

```bash
python3.11 scripts/audit_state_timelines.py --out /tmp/timeline-audit.json
cmp /tmp/timeline-audit.json evidence/state-timeline/audit.json
```

`tdd/` 中的红绿日志为开发阶段结果，路径已脱敏。红灯包括缺失接口和行为断言，文件按功能命名。最终全量测试与下载包的离线解压校验见 [Release 附件](https://github.com/tohnee/Uni3Sim-pro/releases/tag/v2026.12.05-state-timeline)。
