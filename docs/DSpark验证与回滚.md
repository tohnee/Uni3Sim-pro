# DeepSeek 1017 的 DSpark 验证器与 KV 回滚

截至 2026-12-03，本工程提供温度为零的配对服务实验，以及独立的非零温度 CPU 概率验证器。前者控制输出序列和到达轨迹，方便归因 TTFT、TPOT 与吞吐变化。后者允许给定候选和分布，检验随机接受与补偿采样的实现。两组数据分别保留采样条件。当前 H20 和 H100 设备上还需核对真实提案、接受率、缓存事务及 GPU 耗时。[1017 参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py) · [vLLM 0.34.0 采样内核](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py)

## 一轮提交的含义

从 prefill 已采出首 token 的时点开始。令 `b` 为已处理且逻辑上有效的输入位置数。上一轮最后一个已提交 token 是待处理输入，因此验证 `k` 个候选需要运行 `1+k` 个 target 位置。vLLM 先给出原生 verifier 的输出序列，再按请求终止条件裁剪。无占位、同步、单采样模式下，原生接受数为 `len(raw_sampled_ids)-1`。重复出现的 token ID 按绝对位置区分。[vLLM Scheduler](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py)

| 一轮情况 | 原生输出 | 记账 |
|---|---|---|
| 全接受 | 全部草稿后追加一个 target bonus | 本轮提交最多 `k+1` 个 token |
| 接受前缀长 `n<k` | 原样保留前 `n` 个候选，再输出一个补偿 token | 第一处未接受候选和其后废弃的后缀分别记录；后缀不计为独立失败的验证次数 |
| 空提案 | 普通 target 采样 | 一个输出，无草稿接受或拒绝 |
| 轮内遇到 EOS 或输出上限 | verifier 原始输出仍完整保留 | 客户端只收到截止终止位置的提交前缀；终止位置之后的 token 不计入吞吐 |

## 逻辑 KV 可见性

状态机用真实 token ID 标记输入来源。在每轮 target 前向中实际追加待处理 token 与所有候选，更新 SWA 窗口、CSA2 owner 压缩整组与未完成的尾组。采样后令 `m` 为最终提交数，回滚到逻辑位置 `b+m`，保留末个新输出作为下一轮待处理 token。日志分别列出 verifier 拒绝的 `k-n` 个位置、终止裁剪的 `n+1-m` 个位置、临时峰值与保留的逻辑 KV 字节。完成请求的数值描述释放请求资源之前的规范前缀；设备是否覆写旧槽位或立即释放物理页取决于引擎实现。

DSpark 三层持久上下文来自 target 隐状态，1017 选择第 37、38、39 层。CPU 跟踪下一轮可见的 draft 上下文，区分当前轮并行草稿与可复用的 target 前缀。跨 128-token 窗口覆盖、ratio-2 压缩组边界及 EOS 裁剪的回归用例会在每轮从最终 token 序列独立重建全部 owner 组、半组与滑窗，并逐项比较 token 身份。这里只检验逻辑数据依赖。H20/H100 的实际页大小、回收时机、各层核函数及缓存内容仍需设备跟踪，对齐首次发生分歧的请求和位置。[CPU 状态机测试](../tests/test_dspark_state.py) · [vLLM NVIDIA DSpark 上下文 KV](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/deepseek_v41/nvidia/dspark.py)

## 贪心与随机块验证

温度为零时，vLLM 按位置比较草稿与 target argmax，遇到首次差异即输出 target token。开启 `rejection_sample_method=block` 仍会走贪心分支。非零温度时，Sun 等人的 block verification 可以在较后位置恢复此前未通过阈值的前缀。CPU 标量实现接收沿同一提案条件化的 `k` 行 draft 概率、`k+1` 行 target 概率，以及独立随机数。对第 `i` 个候选的条件概率分别记作 `Q_i`、`T_i`，累计前缀比从 `r_0=1` 开始：

1. 按候选 token 的概率计算 `r_i = min(1, r_(i-1) × T_i[x_i] / Q_i[x_i])`。
2. 对非末位计算 `s_i = Σ_x max(r_i × T_(i+1)[x] − Q_(i+1)[x], 0)` 和阈值 `h_i = s_i / (s_i + 1 − r_i)`；分母为零时取 1。最后一位取 `h_k = r_k`。
3. 取所有独立均匀数通过其阈值的位置中最大的下标 `τ`，无通过时取 0。全接受时从 target 的 bonus 分布采样；其他情况按 `max(r_τ × T_(τ+1) − Q_(τ+1), 0)` 归一化补偿采样。

[Block Verification 论文](https://arxiv.org/abs/2403.10444) · [vLLM 的块验证回归](https://github.com/vllm-project/vllm/blob/v0.34.0/tests/v1/spec_decode/test_rejection_sampler_utils.py)

发布样例共两位候选，两处接受阈值为 0.4117647 与 1。给定均匀数 0.99 和 0.7，最大通过下标为 2，最终原生输出为 `[0,0,1]`。另一个测试穷举二元词表、两个提案位置的四种组合，对每个接受阈值切分独立随机数的积分区间，并遍历每个可能的补偿 token。当一轮只输出一个 token 时，用 target 条件分布补齐第二个。将所有分支的联合概率加权后，四种输出对的概率均与目标自回归分布一致，检验精度为 12 位小数。该证明用例覆盖给定小分布，随机数实现与 GPU Triton 的逐种子一致性仍待验证。[样例输入](../config/dspark-block-example.json) · [CPU 输出](../evidence/dspark/block-verifier.json) · [穷举测试](../tests/test_dspark_verifier.py)

```bash
.venv/bin/python -m uni3sim_pro.dspark_verifier \
  --input config/dspark-block-example.json --out runs/dspark-block-verifier.json
cmp evidence/dspark/block-verifier.json runs/dspark-block-verifier.json
.venv/bin/python -m unittest -v tests.test_dspark_state tests.test_dspark_verifier
```
