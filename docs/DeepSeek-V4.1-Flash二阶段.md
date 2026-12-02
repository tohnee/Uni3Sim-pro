# DeepSeek-V4.1-Flash 的第二阶段适配

**实施进度（2026-12-03）**。下文保留立项时的设计与判断。1017 纯文本、无投机路径已完成 CPU 验证，包括 CSA2、Engram、MoE、固定与自由调度。GPU 校准与 DSpark 仍待后续完成。[本阶段实现、结果与命令](DeepSeek-1017复现与评估.md)

2026-12-03，本期交付为设计。拟选 DeepSeek 官方的 `DeepSeek-V4.1-Flash-1017`、固定 revision `08c8657f02291e11b6f6b63e0e16014f8e748518`，先做纯文本。在记录模型权重、tokenizer 和 serving 镜像前不能合并 0909 与 1017 的实验。现有 GLM 或 Qwen 的价格表只供流程回归。[固定权重](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) · [vLLM 官方配方](https://github.com/vllm-project/vllm/blob/main/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)

| 模块 | 官方证据与对仿真的影响 | 首轮实现与验收 |
|---|---|---|
| 计算图 | 552B 主干，20 层因果 encoder 与 20 层 decoder。prefill/decode 每 token 分别激活约 8B/16B 参数 | 分别构建 prefill、首次 decode、稳态 decode 图，先关闭 DSpark。用含缓存前缀的 chunked prefill 验证 encoder/decoder 边界、全局 KV 的生产与依赖 |
| KV 与索引 | CSA2 的 Full、Reindex、Reuse 共享跨层状态，并结合滑窗和分层候选索引。论文的 890 B/token 指特定 FP4 主全局 KV 口径 | 独立分配并计价共享 KV、索引、固定滑窗与工作区。覆盖窗口前后、跨页、前缀恢复；记录持久 KV 字节、临时 HBM 和重算 token。用各层分配日志防止重复计算共享状态 |
| Engram | 稀疏 n-gram 条件记忆独立访问大表。vLLM H100 TP8 路径使用主机 pinned DRAM/UVA | 采样真实查询地址、热度、重用距离、NUMA 放置和命中；分别验证 GPU 驻留与 CPU 查表，测并发下 PCIe 字节和 GPU 等待，使用独立地址序列留出验证 |
| 专家与互连 | 384 个路由专家、每 token 激活 6 个，另有共享专家。权重含 MXFP4、MXFP8 等格式 | 先验证 TP 的 shard 和通信，再单列启用 EP 的 dispatch/combine。按实际拓扑、rank 负载与字节计价，将专家路由、HBM/主机流量、链路争用放到同一时间线上 |
| DSpark | 草稿与验证使每步的计算 token、提交 token 及可回收 KV 不同 | 无投机链路通过后再单独接入。逐请求记录提出、接受、拒绝与提交的 token，测每轮草稿与验证时间。以独立会话验证输出计数、回滚与 TPOT，并保留无投机控制组 |

[DeepSeek 官方模型卡和技术报告入口](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [参考实现配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) · [InferenceX H100 实验环境记录](https://github.com/SemiAnalysisAI/InferenceX/pull/3135)

建议以 8×H100 SXM 80GB 的官方配置为首个可对照站点，保留 Engram 的主机放置、批预算和索引工作区约束。官方混合精度配方给出的通用预算为 614 GB；该数值含余量，H20 的核支持和拓扑需独立验证。每次改动依次验收算子留出误差、固定批次、自由调度的首个分歧，最后看无钩子服务的 TTFT、TPOT、输出 tok/s/GPU 和 SLO 损失。当前尚无该模型的工程实测或精度结论。
