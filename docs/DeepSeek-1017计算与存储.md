# DeepSeek-V4.1-Flash-1017 CPU 计算与存储模型

截至 2026-12-03，本工程可用一条含绝对 token 位置的纯文本轨迹重放 40 层主干，统计预填充和解码各算子的 FLOPs、TP 组逻辑流量、分 rank 的 Engram 主机读取和活动 KV 字节。模型时间由可替换的算力、带宽和启动开销折算。CPU 结果用于验证形状、地址、调度和统计口径。H20 与 H100 实际 kernel、访存、网络和时延均待实测。[固定检查点](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) · [集群命令与设备容量](DeepSeek集群环境.md)

## 已证实的结构与建模选择

| 对象 | 来自固定源码的结构 | 本工程的计算口径 |
|---|---|---|
| 预填充与解码 | 发布版 `inference/model.py` 遍历 40 层。后续 vLLM 有 decoder SWA bounded replay，切点为第 20 层（从 0 起）。 | `reference` 的两个阶段均执行 40 层。`ced_bounded` 将预填充的 0–19 层和第 20 层的所有 KV 写计入全部位置，将 20–39 层的完整 query、attention、FFN 限于整条 prompt 的最后 128 个位置。解码的每个输入 token 执行一次完整主干。CPU 利用已知 prompt 长度跨 chunk 选取后缀，GPU 调度器实际选择的行需按步核实。 |
| CSA2 | 0、1 层仅使用 SWA。2–19 层的压缩比 2，20–39 层为 1。层 2、8、14、20 发布新的 KV 与 index key，层 2、8、14、20、24、28、32、36 重新计算 top-k。 | 其余层重用最近一次发布的 owner 缓存和索引。窗口最多 128 行，全局另取最多 512 行。20 层提供最多 2,048 个候选块，每块 8 行。参考实现重打分后再屏蔽候选外的行。bounded 方案假设重打分 kernel 支持只扫描候选。索引计数按每个 query 的因果可见行，eager 的稠密张量填充、无效位置与 tile 膨胀须测量。 |
| Engram | 层 1、14 各自计算 2/3/4-gram，每个阶数 8 张 prime bucket。BF16 反量化前，每行是 256 个 FP8 值和 8 个 E8M0 scales。 | 根据官方 tokenizer 压缩表、padding、哈希乘子和逐 bucket offset 重建实际地址。相同历史在不同请求中命中相同行。支持导入逐请求、位置、层、head 的 bucket-local 地址。vLLM TP4/8、DP1 分别按每 rank 6/3 个完整 hash heads 划分；HF 教学参考按整个表的行数均分。 |
| MoE | 每层 384 个路由专家，选 6 个，另有 1 个共享专家。文本 gate 运算为 sqrt(softplus)，校正偏置参与选择，选中专家的无偏置分数归一化后乘 1.5。 | 可输入捕获的全局 expert ID，也可对捕获的 logits、bias 执行 `router_topk`。未提供路径时使用固定、逐位置可复现的无放回抽样。每一步的 expert 权重读取按实际触及的（层，专家）去重。每个 token 的 FFN FLOPs 始终计 6 个路由专家和 1 个共享专家。 |
| 常规算子与互联 | 低秩 Q 和分组 O 投影，4 路 mHC，最终词表大小 129,280。 | 预填充只在最后一个 chunk 发出首 token。输出头按实际采样数计费。TP 是单节点、DP1/EP1 的成本方案。TP 汇总通信采用逻辑 ring 字节，包含归约与 all-gather。归约融合、EngramBatch、分布式采样、计算通信重叠都可能改变实测流量。 |

结构依据见 [官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json)、[官方主干与 gate](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py)、[官方 Engram 哈希](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/engram.py)、[vLLM 的后缀重放条件](https://github.com/vllm-project/vllm/pull/59039) 与 [vLLM v0.34.0 的 TP、UVA 路径](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/common/engram.py)。

## 字节与 FLOPs 的可复算口径

- 给定请求的已处理长度 `L`，每个 TP rank 有 `3*floor(L/2)+L` 个已完成的全局 KV 行，以及相同数量的 index key 行。数据与 scale 分别为 `512/2+512/16=288` 和 `128/2+128/32=68` 字节/行；偶数长度的全局状态为 `890*L` 字节/rank。先对每条请求取整再求和。
- SWA 工作集按 `40*min(L,128)*(512+512/32)` 字节/rank 计。压缩组的半成品按各 owner 的 `(L % ratio)*2*512*4` 字节/rank 计。状态为有效行的逻辑载荷，忽略静态预分配、页对齐、CUDA Graph、临时 index、候选 mask、mHC scratch 等；bounded 方案中，尚未走到后缀的请求会高估最后 19 层的 SWA 使用。vLLM 的实际 KV cache dtype、RoPE 和对齐须采集。HF 参考代码可在宽 dtype 张量中仿真量化，这也会改变实占字节。
- 两层 Engram 全表共 `(384006168+384016682)*264 = 202758032400` 字节（188.83 GiB）。每个输入 token 产生 48 次逻辑 lookup。零缓存主机方案消耗 `48*264 = 12672` 字节/token，为节点合计。每 rank 的 LRU 模拟相同表同行的复用。主机 miss、HBM hit、模拟 LRU 填入各自计数；设备驻留时表读取计入 HBM。UVA 的实际 PCIe 事务、CPU 端页布局、GPU L2 缓存策略和物理事务粒度须单独测量。
- 一个 FMA 记两个 FLOP。混合 batch 的 `flops_by_phase` 将每类计算精确拆到 prefill/decode，两者逐项之和等于 `flops_by_op`。HBM 权重按同一步内活动矩阵的 compulsory read 建模，两个阶段共用的专家权重只读一次。mHC 包含线性投影与 residual 混合；softmax/top-k、norm、RoPE、量化、Sinkhorn 的逐元素成本和 kernel launch/fusion 偏差留给设备拟合。

## CPU 热点实验

257 个 prompt token 分成 64、128、65 三块，随后 3 个解码输入产生共 4 个输出 token。输入重复 4-token 周期，给定可复算的逐层热点专家列表。12 个组合共用相同输入、路由和 schedule。下列是 TP4 的计算结果，TP8 和完整分项见 [原始结果](../evidence/ds41/mechanisms.json)。

| TP4 情景 | prefill decoder 层×token | prefill 合计 FLOPs | prefill Engram 主机字节 | decode 合计 FLOPs | decode Engram 主机字节 |
|---|---:|---:|---:|---:|---:|
| reference，主机，无 LRU | 5,140 | 9,005,890,117,632 | 3,256,704 | 111,085,559,808 | 38,016 |
| bounded，主机，无 LRU | 2,560 | 6,797,501,923,328 | 3,256,704 | 111,085,559,808 | 38,016 |
| bounded，主机，每 rank 64 行 LRU | 2,560 | 6,797,501,923,328 | 76,032 | 111,085,559,808 | 0 |
| bounded，设备驻留 | 2,560 | 6,797,501,923,328 | 0 | 111,085,559,808 | 0 |

复现可从仓库根目录执行。第二条命令用于重新生成压缩 ID 资产，额外依赖 Hugging Face `tokenizers` 和固定 checkpoint 的 `tokenizer.json`。常规 CPU 回放使用随包保存的映射，逐行哈希值已与官方 PyTorch 实现交叉核对。

```bash
python3 -m scripts.ds41_mechanisms --out runs/mechanisms.json
python3 scripts/build_ds41_engram_map.py /path/to/DeepSeek-V4.1-Flash-1017/tokenizer.json runs/token-map.u32.z
```

在 H20/H100 上应先比对每步采样数、owner 写入量、后缀 query 数、MoE top-6 和 Engram 地址，再采 GPU kernel、主机读带宽和峰值分配。热轨迹中的缓存比例依赖构造的 token 周期。使用独立自然文本验证热点分布、时延和调度误差后，再据此比较硬件配置。[集群复现与校准步骤](DeepSeek集群环境.md)
