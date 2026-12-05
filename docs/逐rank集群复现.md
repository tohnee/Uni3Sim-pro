# 在 H20×8 与 H100×8 复现逐 rank 服务诊断

2026-12-05。**已验证两套模型的 CPU 回环与四种启动计划。GPU 实测会话为零。** 每次作业在同一节点独立启动两次服务。观察组安装 scheduler 和 worker 钩子，控制组使用引擎默认类，两组均保持纯文本、eager、同步 TP8、主机存放条件嵌入，关闭前缀缓存、DSpark 和 MTP。主机存放是启动意图，实际取行与设备访存路径需看运行记录。旧的[基础手册](统一时间线离线复现.md)仍适用于不传 `--rank-capture` 的轻量调度观察。

## 从工程包原地复核

```bash
python3.11 scripts/bootstrap.py
export SIM_PYTHON="$PWD/.venv/bin/python"
testdir="$(mktemp -d)"
for model in ds41 qwen4; do
  "$SIM_PYTHON" -m uni3sim_pro.rank_analysis "evidence/rank-observation/$model" --out "$testdir/$model.json"
  "$SIM_PYTHON" -m scripts.rank_loopback "$model" "$testdir/live-$model" --control-first --warmup --portable
done
"$SIM_PYTHON" -m unittest tests.test_rank_cluster -v
```

第一条分析命令只读已归档数据，校验配对并重建回放。第二条命令重新建立真实的本地 HTTP/SSE 服务和 8 个 CPU 子进程，用合成设备时钟、通信实现、索引张量和固定输出 ID 驱动实际 Python 记录器。两个子进程组独立启动，只有观察组创建 8 个工作进程。客户端时间取本机实时时钟，重新运行时随 OS、进程和 I/O 抖动。归档使用 `--portable` 隐去本地路径和主机的 boot ID，原始设备时钟仍按 session/rank/batch 隔离。回环流量的通信刻意只生成少数事件，可检查参考序列不匹配时分析器是否停止按序号配对。每个模型已留存[输入、原始记录与结果](../evidence/rank-observation/)，其中 `hardware_run_performed=false`。这些数据无法评估 GPU 精度。

## 准备两种服务环境

从已解压的工程根目录提交。已存在资源时沿用前一阶段的路径。[DeepSeek 离线准备](DeepSeek集群环境.md)说明按固定权重修订转运 vLLM 0.34.0 的 wheelhouse 和内容哈希，设置 `DS41_PYTHON` 和 `DS41_MODEL_DIR`。按[Qwen4 镜像及权重暂存](统一时间线离线复现.md#离线资产按模型分开准备)准备 33 个权重分片、tokenizer 及固定的 Linux amd64 镜像，设置 `QWEN4_PYTHON` 与 `QWEN4_MODEL_DIR`。如使用手册中的 Apptainer 包装器，还要导出 `QWEN4_ASSETS`。容器须看到作业目录的同一绝对路径和 `UNI3SIM_*` 环境。权重、CUDA 依赖和镜像单独转运，无需离线节点联网。

Qwen4 依据 [OCI 发行镜像](https://hub.docker.com/r/vllm/vllm-openai)的 `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`。读取配置得到提交标签 `f247de72ba79b767ef778ec3b8ae042f77f56c13`。该提交的 GitHub raw 文件未能公开取得，本轮直接核对镜像层内的 Python 源文件。镜像中 `vllm/v1/core/sched/scheduler.py` 的 SHA-256 为 `68c62516adbaad23cd4eb7e866c84f4f7a8cbe2a642b259d8fb0446f0d7dcd6d`，`vllm/v1/engine/core.py` 为 `a953eb1db978fc05f656ce968d53b7e15d80230c28b1a6aa4cc143c34ec03815`。模型键和 tokenizer 版本见各会话启动清单。两种卡都要确认八个可见设备、型号和显存、CUDA 驱动兼容、主机内存容量与输出空间。H100×8 的 DeepSeek 有基础部署配方，新增采集配置仍待验证。H20×8 的 DeepSeek 和两种卡的 Qwen4 均为候选配置。

## 一次提交一套观测和控制

先在登录节点运行以下无 GPU 预检。真实环境设置 `H20_PARTITION` 和 `H100_PARTITION` 为集群对应队列名。若两者共享分区，按站点资源约定在命令中补充对应的 constraint。每次作业使用全新输出目录。首次实验使用短轨迹确认启动和数据覆盖，随后使用边界轨迹。

```bash
python3.11 scripts/bootstrap.py
export SIM_PYTHON="$PWD/.venv/bin/python"
scratch="$(mktemp -d)"
for sku in h20-sxm-141gb h100-sxm-80gb; do
  for family in ds41 qwen4; do
    bash scripts/unified-hopper.slurm "$family" "$sku" 8 "$scratch/$sku-$family" --rank-capture --warmup --plan config/rank-smoke-plan.json --dry-run
  done
done
```

核对生成的 `launch.json`。只有观察组的 `serve_argv` 应含 `--scheduler-cls` 和 `--worker-cls`。以下 Bash 函数一次提交一台机器上的一个模型，单个作业申请 8 张卡、整个节点内存和 4 小时上限。先完成 H20 的两条作业并验收，再在 H100 复用同一配置。已在分配内时可将 `sbatch` 及其资源参数改为 `bash`。

```bash
submit_rank() {
  local queue="$1" sku="$2" family="$3" scenario="$4"
  shift 4
  local parent
  mkdir -p "$PWD/runs"
  parent="$(mktemp -d "$PWD/runs/rank-${family}-${sku}-${scenario}.XXXXXX")"
  printf '%s\n' "$parent/result"
  sbatch --partition="$queue" --exclusive --mem=0 --gpus=8 \
    scripts/unified-hopper.slurm "$family" "$sku" 8 "$parent/result" \
    --rank-capture --warmup --plan "config/rank-${scenario}-plan.json" \
    --max-len 4096 --budget 256 --cap 4 "$@"
}
submit_rank "$H20_PARTITION" h20-sxm-141gb ds41 smoke
submit_rank "$H20_PARTITION" h20-sxm-141gb qwen4 smoke
```

```bash
submit_rank "$H100_PARTITION" h100-sxm-80gb ds41 smoke
submit_rank "$H100_PARTITION" h100-sxm-80gb qwen4 smoke
```

边界轨迹的首提示含 **2,055 个 token**，随后生成 4 个 token，能跨过 QSA 的 2,048-token 预算。另两条短请求中一条在 5 ms 时到达。两种模型的数值 token ID 计划相同，文本语义取决于各自词表。短轨迹有 3 个请求、8 个输出 token。边界轨迹含 3 个请求、12 个输出 token。调试后可传入自有文本计划，由服务分别分词。长提示会产生大量逐 token、逐层、逐 rank 的 JSON，尤其 QSA 头部和路由，需预留存储及主机分析内存。

```bash
submit_rank "$H20_PARTITION" h20-sxm-141gb qwen4 boundary
submit_rank "$H100_PARTITION" h100-sxm-80gb qwen4 boundary
```

为隔离小消息的派发，重复提交同一模型、同一 SKU 和同一计划，增加 `--disable-custom-all-reduce`。这个开关同时作用于观察组和控制组。默认允许引擎按实际条件选择后端。记录命中的派发名称和频数再判断开关影响。为平衡顺序，两种设置各重复两次，其中一次增加 `--control-first`。带 profiler 的作业应单独运行，避免将 profiler 开销混入基线。设置 `UNI3SIM_RANK_PROFILE_BATCHES` 时索引为从 0 开始的全会话非空批序号，包含预热。具体见[采集说明](逐rank采集.md)。

```bash
submit_rank "$H20_PARTITION" h20-sxm-141gb ds41 smoke --disable-custom-all-reduce
submit_rank "$H20_PARTITION" h20-sxm-141gb ds41 smoke --control-first
submit_rank "$H20_PARTITION" h20-sxm-141gb ds41 smoke --disable-custom-all-reduce --control-first
```

## 如何确认数据完整

| 文件 | 核对事项 |
|---|---|
| `launch.json` 与两个 `server.json`、`session.json` | 型号、版本、TP、host placement、无投机、钩子配置以及控制组独立会话 ID。控制组没有任何 scheduler 或 rank JSONL |
| `warmup-client.json` 与 `client.json` | 可选预热先运行相同计划，各有一组独立的引擎请求 ID。测量窗口只覆盖第二轮，发送抖动另报 |
| `observed/scheduler-batches.jsonl` | 按非空批记录从 0 开始的 `batch_index`、原始请求和游标、进入与返回 schedule、进入与返回 update 四个主机时间。schedule 的返回包含初始调度日志写入，update 的返回在时间侧文件写入前 |
| `observed/rank-0.jsonl` 至 `rank-7.jsonl` | 对照设备 UUID、引擎配置与 TP 成员，区分消息输入与输出字节、后端与未解析的调用。用各 rank 原生 token 顺序解读选块和路由 |
| `comparison.json` 与 `rank-analysis.json` | 对照四组分数、发送偏差、输出 ID、逐批误差与首个分歧。独立控制组按实际发出时间额外重算自由分支。Qwen4 有覆盖率及条件回放结果 |

**对齐依据。** 在 [DeepSeek 对应的 vLLM 0.34 调度器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L1715)和固定 Qwen4 镜像中，新成员在 `NewRequestData.from_request` 复制整数游标，缓存成员将整数游标追加到批次快照。调度器随后推进请求上的游标。Qwen4 镜像的 scheduler.py 对应行是 1712、2061 和 1845。同步 [EngineCore.step](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py#L723)传递这个批对象给 executor，并在采样结束后交给 update。镜像 engine/core.py 对应行是 720、723 和 734，multiproc_executor.py 第 431 至 436 行以该对象作为 RPC 参数广播。跨进程按成员和整数游标校验，runner 行顺序单独记录。遇到抢占、恢复、非同步批次或测量与外部请求混批时，当前调度与合并路径会报错。

**时钟和误差。** 同一主机的调度时间与客户端用 `monotonic_ns` 和 boot ID。设备事件坐标只在本批本 rank 内有效，不能直接和主机时间相减。调度入口到 update 返回包括模型执行、分发、采样、同步和部分记录开销。固定分支对这个批时长的误差包含观测扰动。异流区间交集只能说明两个测量范围重合。DMA 或 UVA 是否真正与计算 kernel 同时运行，还要核对 profiler 中设备活动。对应关系不明确时保留未匹配的消息。首个组批分歧之前先查实际发出时间、请求是否已进入引擎，以及此前批次的累计时长。比较两次服务 TTFT、TPOT、吞吐时核对输出 ID 和窗口定义。短样本的 P90 无法推断生产尾延迟。

## 真机验收顺序

1. 分别验证两模型在两款卡的整模装载和首个完整 batch，保留驱动、NCCL、拓扑、GPU 频率、NUMA 与版本信息。检查原始日志中八个设备和会话来源。
2. 按小消息大小和后端分桶，核对 AllReduce、AllGather 的组内序列、慢 rank、输入字节和输出字节。独立运行通信微基准，排查参考模型的额外调用、缺失调用、打包和填充。
3. 核对主机表驻留、实际传输、使用的流和等待事件。检查 Qwen4 选块与专家路由覆盖率，缺失层或 rank 先排查引擎实现版本与日志，避免用合成数补洞。
4. 先在一份诊断会话估计速率和启动开销，再在独立会话检查固定批误差、自由调度分歧及控制组客户端误差。单独用较大的真实到达计划和独立重复估计置信区间。当前提供结构模型与误差定位，不自动将观察组拟合为硬件配置。
