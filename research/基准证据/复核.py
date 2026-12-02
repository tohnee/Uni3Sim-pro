"""从同目录 CSV 和 JSON 复算报告中的示例。仅使用 Python 标准库。"""

import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent


def read_rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_equal(actual, expected):
    if not isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{actual} 与预期 {expected} 不符")


def main():
    rows = read_rows("InferenceX-16.csv")
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != 16 or len(rows) != len(by_id):
        raise ValueError("快照应包含 16 个不同的 InferenceX 结果 ID")
    for row in rows:
        allocated = int(row["allocated_gpus"])
        denom = int(row["source_num_decode_gpu"]) if row["source_output_denominator"] == "decode_gpus" else allocated
        whole = float(row["source_output_tput_per_gpu"]) * denom
        check_equal(whole, float(row["output_tok_s_system_derived"]))
        check_equal(whole / allocated, float(row["output_tok_s_per_allocated_gpu_derived"]))

    print("H200，SGLang，关闭 MTP。隐藏并发 32，沿 log2(并发) 做线性插值")
    for field in ("output_tok_s_per_allocated_gpu_derived", "p90_ttft_s", "p90_tpot_s"):
        predicted = mean(float(by_id[i][field]) for i in ("445983", "445986"))
        measured = float(by_id["445984"][field])
        print(f"  {field:36} 预测 {predicted:.5f}  实测 {measured:.5f}  有符号误差 {predicted/measured-1:+.2%}")
    bounds = [r for r in rows if r["data_date"] == "2026-10-22"
              and float(r["p90_ttft_s"]) <= 1 and float(r["p90_tpot_s"]) <= 0.035]
    print("  同组实测中满足两项分位数门槛的最高输出吞吐点，并发", max(bounds, key=lambda r: float(r["output_tok_s_per_allocated_gpu_derived"]))["concurrency"])
    print("历史 8P + 8D，全机每卡输出 tok/s", round(float(by_id["94044"]["output_tok_s_per_allocated_gpu_derived"]), 3))

    print("MLPerf v6.1，每项均用相应提交日志的系统 tokens/s")
    mlperf = read_rows("MLPerf-v6.1-3.csv")
    if len(mlperf) != 3:
        raise ValueError("快照应包含三条 MLPerf 提交结果")
    for row in mlperf:
        check_equal(float(row["log_tokens_s"]) / int(row["gpu_count"]), float(row["output_tok_s_per_gpu_derived"]))
        if row["scenario"] == "Server":
            for metric in ("ttft", "tpot"):
                if float(row[f"p99_{metric}_ms"]) > float(row[f"server_{metric}_limit_ms"]):
                    raise ValueError(f"{row['organization']} 的 {metric} 超过日志门槛")
        print(f"  {row['organization']} {row['scenario']}  {row['log_tokens_s']} tok/s")

    with (ROOT / "CPU控制流实验.json").open(encoding="utf-8") as stream:
        fixture = json.load(stream)
    for run in fixture["runs"]:
        if run["status"] != "executed" or run["timing_status"] != "unsupported_a800_analytical_launch":
            raise ValueError("CPU 结果状态与实验记录不符")
        last = max(r["latency_s"] for r in run["request_metrics"].values())
        check_equal(run["output_tok_s_virtual"] * last, 8)
        print(f"  CPU 合成样例：max_requests={run['max_requests']}, {run['steps']} 步，8 个输出 token")


if __name__ == "__main__":
    main()
