"""Check the published log text and GPU denominators independently of the replay fixture."""

import csv
import json
from math import isclose


def verify(research):
    evidence = research / "基准证据"
    with (evidence / "InferenceX-16.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    pd = None
    responses = sorted((research / "inferencex-api").glob("*.json"))
    source = {(str(r["id"]), r["date"]): r for f in responses for r in json.loads(f.read_text())}
    for row in records:
        native = source[(row["id"],row["data_date"])]
        if (native["hardware"], native["model"], native["framework"]) != (
                row["hardware"],row["model_key"],row["framework"]):
            raise ValueError(f"InferenceX recipe mismatch in {row['id']}")
        for api_key, csv_key in (("output_tput_per_gpu","source_output_tput_per_gpu"),
                                 ("tput_per_gpu","source_total_tput_per_gpu"),
                                 ("p90_ttft","p90_ttft_s"),("p99_ttft","p99_ttft_s"),
                                 ("p90_tpot","p90_tpot_s"),("p99_tpot","p99_tpot_s")):
            value = native["metrics"].get(api_key)
            if not row[csv_key] and value is None:
                continue
            if value is None or not row[csv_key] or not isclose(value,float(row[csv_key])):
                raise ValueError(f"InferenceX {api_key} disagreement in {row['id']}")
        denom = int(row["source_num_decode_gpu"] if row["source_output_denominator"] == "decode_gpus"
                    else row["allocated_gpus"])
        system = float(row["source_output_tput_per_gpu"]) * denom
        allocated = system / int(row["allocated_gpus"])
        if not isclose(system, float(row["output_tok_s_system_derived"])) or not isclose(
                allocated, float(row["output_tok_s_per_allocated_gpu_derived"])):
            raise ValueError(f"InferenceX denominator disagreement in {row['id']}")
        if row["id"] == "94044":
            pd = allocated
    if pd is None:
        raise ValueError("missing historical P/D sample")
    logs = {("Lambda","Server"):"ml-server.log", ("Lambda","Offline"):"ml-offline.log",
            ("CoreWeave","Server"):"ml-coreweave.log"}
    scores = {}
    with (evidence / "MLPerf-v6.1-3.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            org, scenario = row["organization"], row["scenario"]
            path = research / "official-logs" / logs[(org, scenario)]
            values = {}
            for line in path.read_text().splitlines():
                if ":" in line:
                    key,value = line.split(":",1)
                    values[key.strip()] = value.strip()
            if values["Result is"] != "VALID" or values["Scenario"] != scenario:
                raise ValueError(f"invalid official log {path.name}")
            server = scenario == "Server"
            rate = float(values["Completed tokens per second" if server else "Tokens per second"])
            record = {"output_tok_s":rate}
            if not isclose(rate,float(row["log_tokens_s"])):
                raise ValueError(f"published throughput disagreement in {path.name}")
            for label, metric in (("first token latency","ttft"),("time to output token","tpot")):
                ns = int(values[f"99.00 percentile {label} (ns)"]) if server else None
                if server and ns != round(float(row[f"p99_{metric}_ms"]) * 1e6):
                    raise ValueError(f"published {metric} disagreement in {path.name}")
                record[f"p99_{metric}_ns"] = ns
            scores[f"{org}/{scenario}"] = record
    return {"mlperf": scores, "inferencex_rows": len(records), "raw_api_rows_verified":len(records),
            "dated_responses":len(responses), "pd_system_per_gpu": pd}
