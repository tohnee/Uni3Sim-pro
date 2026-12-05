"""Human-readable index for a frozen holdout report."""

NAMES = {
    "p90_ttft_ns": "P90 TTFT (ms)",
    "p90_tpot_ns": "P90 TPOT (ms)",
    "output_tok_s": "输出 tok/s",
}


def fmt(value, div=1, signed=False):
    if value is None:
        return "缺样本"
    return format(value / div, "+.3f" if signed else ".3f")


def outcome(v):
    if v is None:
        return "缺样本"
    if v == 0:
        return "相同"
    return "缩小" if v > 0 else "扩大"


def divergence(diag):
    d = diag["first_free_divergence"]
    return "无分歧" if d is None else str(d["index"])


def render(report, artifacts):
    provenance = (
        "GPU 采集" if report["hardware_run_performed"] else "CPU 回环，目标卡尚未实测"
    )
    out = [
        f"# {report['family']} 的独立留出",
        "",
        f"数据来自{provenance}，作业目标为 {report['target']}。观测验收状态为 {report['acceptance']['status']}。验收范围与分项见 [report.json](report.json)。",
        "",
        "## 独立无钩子客户端",
        "",
        "采用 InferenceX 视图，按整个 TP8 组统计输出吞吐。两种预测使用本组实际发出时刻和给定 token。误差为预测减客户端值。误差变化按绝对值判断。",
        "",
        "| custom AR | 指标 | 客户端 | 原始误差 | 拟合后误差 | 绝对误差 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for key in sorted(report["evaluation"]):
        data = report["evaluation"][key]
        for k, title in NAMES.items():
            div = 1 if k == "output_tok_s" else 1e6
            row = data["control"]["inferencex"][k]
            err = row["signed_error"]
            out.append(
                f"| {key} | {title} | {fmt(row['actual'], div)} | {fmt(err['baseline'], div, True)} | {fmt(err['calibrated'], div, True)} | {outcome(row['absolute_error_reduction'])} |"
            )
    out += [
        "",
        "## 带钩子留出会话的批次诊断",
        "",
        "| custom AR | 参数 | 首批时长误差 (ms) | 固定批次 MAE (ms) | 首次自由分歧序号 |",
        "|---|---|---:|---:|---:|",
    ]
    for key in sorted(report["evaluation"]):
        data = report["evaluation"][key]["observed"]
        for name in ("baseline", "lag_only", "cost_only", "calibrated"):
            if name not in data:
                continue
            diag = data[name]
            out.append(
                f"| {key} | {name} | {fmt(diag['batches'][0]['signed_cost_error_ns'], 1e6, True)} | {fmt(diag['mae_ns'], 1e6)} | {divergence(diag)} |"
            )
    out += [
        "",
        "## 训练参数和覆盖",
        "",
        "| custom AR | 本地时间尺度 | 每批开销 (ms) | 接纳延迟 (ms) | 训练通信样本 | 留出自由回放命中 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(report["evaluation"]):
        f = artifacts[key]["fit"]
        p = artifacts[key]["parameters"]
        h = report["evaluation"][key]["control_message_coverage"]
        out.append(
            f"| {key} | {f['gpu_time_scale']:.6f} | {fmt(p['rates']['step_launch_ns'], 1e6)} | {fmt(p['admission_lag_ns'], 1e6)} | {f['messages']['usable_group_samples']} | {h['exact_size_hits']}/{h['calls']} |"
        )
    out += [
        "",
        "本地时间尺度同时作用于计算和本地显存的有效时间。训练目标包含观察开销，参数不能单独解释为硬件带宽。无完整派发样本时沿用原通信估计。序号从 0 起算。请用原始接纳记录与逐批误差检查分歧。单次留出没有提供置信区间。",
    ]
    return "\n".join(out) + "\n"
