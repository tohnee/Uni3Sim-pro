# ProtoBridge 的发布状态与后续分析方案

这是 2026-12-01 的立项记录。2026-12-02 版已接入原生包级引擎、代理、Qwen3-4B TP2 服务图和设计空间搜索。实际覆盖范围、结果与余下实机工作见[互连实现与系统评估](互连实现与系统评估.md)。

截至 2026-12-01，Uni³Sim 的 `.gitmodules` 指向 Hazuyuki/ProtoBridge。固定 gitlink 为 `408d4703a86535dc6d2242a88fa64036b6ea92bd`。下载包保留该提交的源码、LICENSE 和 LICENSES。上游适配器和来源说明位于 `src/kernel/predictors/protobridge/`。通信论文描述了包级模拟与较快的 surrogate，二者各有适用域。此期工程交付包含源码与研究设计，通信算法的实现和性能实验留到下一期。 [上游 gitlink](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/.gitmodules) · [子模块](https://github.com/Hazuyuki/ProtoBridge/tree/408d4703a86535dc6d2242a88fa64036b6ea92bd) · [论文](https://arxiv.org/abs/2611.30191)

| 顺序 | 待回答的问题 | 实验和验收 |
|---|---|---|
| 1 | 消息语义能否跨框架对齐 | 保存 collective 类型、参与 rank、每对 rank 的字节、拓扑、通道、算法、协议、chunk 和依赖。用 all-reduce、all-to-all、P/D KV handoff 各构造一个手算例，验证字节守恒与完成条件。 |
| 2 | 哪些协议和消息形状属于公开验证域 | 列出适配器、surrogate、包级三者共同支持的设备、软件版本与消息大小。给每个映射标明实测、迁移或开发中。区间之外保留 abstain。 |
| 3 | 哪些干预改变部署选择 | 同一负载分三档消息大小，先独占链路，再加入竞争。比较解析模型、surrogate、包级和真实 collective，记录最晚 rank、重叠时间与网络队列。 |
| 4 | 如何与本项目的存储日历连接 | 用稳定的事件 ID 表示 ready/start/complete。若 HBF 恢复和 KV handoff 共用 PCIe/NIC，只允许一个资源所有者扣带宽。用两项工作同刻到达和只开启一项的对照检验重复记账。 |
| 5 | 是否值得在搜索中启用包级精化 | 记录每候选墙钟、CPU、误差与选型损失。仅对置信区间跨 SLO 或可能翻转最优配置的候选精化，和全包级、全解析在同等真机预算下比较。 |

硬件验证需锁定 GPU/NIC、互连拓扑、NCCL 或厂商库版本、队列与并行度。原论文报告的误差不可直接移植给本项目的 KV 存储恢复。
