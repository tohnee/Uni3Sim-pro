"""Compare three observation levels on paired plans and freeze before holdout."""

from statistics import mean, median

from .calibration import first_shape_difference
from .rank_analysis import need, shape
from .text_replay import digest
from .tp8_fit import METRICS, PROFILES

LEVELS = ("none", "light", "full")
MODELS = ("baseline", "light", "full")
PAIRS = (("light", "none"), ("full", "none"), ("full", "light"))


def distribution(values):
    vals = list(values)
    clean = [x for x in vals if x is not None]
    return {
        "n": len(clean),
        "values": vals,
        "median": median(clean) if clean else None,
        "min": min(clean, default=None),
        "max": max(clean, default=None),
    }


def delta(x, y):
    return x - y if x is not None and y is not None else None


def contrasts(rounds):
    out = {}
    for a, b in PAIRS:
        fields = {}
        for k in METRICS:
            diff = [delta(r[a][k], r[b][k]) for r in rounds]
            relative = [
                d / r[b][k] if r[b][k] and d is not None else None
                for d, r in zip(diff, rounds, strict=True)
            ]
            fields[k] = {
                "delta": distribution(diff),
                "relative": distribution(relative),
            }
        out[a + "-" + b] = fields
    return out


def loss(actual, predicted):
    vals = []
    for k in METRICS:
        v, w = actual[k], predicted[k]
        if v is None or w is None:
            return None
        vals.append(2 * abs(v - w) / (abs(v) + abs(w)) if v or w else 0)
    return mean(vals)


def choose(trials):
    rule = "median round mean of 3 symmetric absolute relative errors on training none; tie prefers baseline then light"
    if not trials or any(r[k] is None for r in trials for k in MODELS):
        return {"status": "insufficient", "name": "baseline", "rule": rule}
    values = {m: median(r[m] for r in trials) for m in MODELS}
    return {
        "name": min(MODELS, key=values.get),
        "loss": values,
        "status": "selected",
        "rule": rule,
    }


def paired_batches(light, full):
    by_shape = {digest(shape(b["members"])): b["wall_ns"] for b in light}
    matches = []
    for b in full:
        k = digest(shape(b["members"]))
        if k in by_shape:
            matches.append(b["wall_ns"] - by_shape[k])
    return {
        "matched": len(matches),
        "light_batches": len(light),
        "full_batches": len(full),
        "full_minus_light_ns": distribution(matches),
        "first_shape_difference": first_shape_difference(light, full),
    }


def journal(path):
    import json

    with path.open() as f:
        return [json.loads(line) for line in f]


def common(argv, level, disabled):
    need(
        ("--worker-cls" in argv) == (level == "full")
        and ("--scheduler-cls" in argv) == (level != "none"),
        "observer launch mismatch",
    )
    need(
        ("--disable-custom-all-reduce" in argv) == disabled
        and "--speculative-config" not in argv,
        "invalid launch switch",
    )
    out = []
    it = iter(argv)
    for word in it:
        if word in ("--port", "--scheduler-cls", "--worker-cls"):
            next(it)
        else:
            out.append(word)
    return out


def light_batches(sched, client, meta, hardware):
    ids = client["engine_ids"]
    out = []
    prev = 0
    for i, b in enumerate(sched):
        need(
            b["batch_index"] == i and all(b.get(k) == v for k, v in meta.items()),
            "scheduler session or ordinal mismatch",
        )
        need(
            b["clock_domain"]
            and b["clock_domain"] == client["clock_domain"]
            and b["source_kind"]
            == ("native_scheduler" if hardware else "synthetic_scheduler"),
            "scheduler source/clock differs",
        )
        for name in (
            "schedule_begin_ns",
            "schedule_ns",
            "update_begin_ns",
            "update_end_ns",
        ):
            n = b[name]
            need(type(n) is int and n >= prev, "invalid schedule window")
            prev = n
        members = []
        for m in b["members"]:
            matches = [
                k for k, v in ids.items() if v == m["id"] or m["id"].startswith(v + "-")
            ]
            need(len(matches) <= 1, "ambiguous wire id")
            if matches:
                members.append(dict(m, id=matches[0]))
        if members:
            need(len(members) == len(b["members"]), "mixed measurement and warmup")
            shape(members)
            out.append(dict(b, members=members))
    return out


def load(path, level):
    from pathlib import Path

    from . import admission, ds41_cli, ds41_model, qwen4_cli, qwen4_model
    from .rank_analysis import merge, options, rank_windows
    from .text_replay import compare_client
    from .tp8_fit import read

    path = Path(path)
    run, launch, server, client, plan = [
        read(path / (k + ".json"))
        for k in ("session", "launch", "server", "client", "plan")
    ]
    w = client["workload"]
    sid = run["session_id"]
    hw = run["hardware_run_performed"]
    full = level == "full"
    hook = level != "none"
    disabled = run["disable_custom_all_reduce"]
    need(
        sid
        and sid == client["session_id"] == w["session_id"]
        and run["completed"] is True
        and run["capture_level"] == level,
        "invalid session",
    )
    need(
        run["rank_capture"] is full
        and server["rank_capture"] is full
        and run["scheduler_observed"] is hook,
        "invalid hook flags",
    )
    need(
        type(hw) is bool
        and server["source_kind"] == ("launch_manifest" if hw else "synthetic_fixture"),
        "unpaired provenance",
    )
    need(
        client["world_size"] == run["world_size"] == launch["world_size"] == 8
        and run["model"] == launch["model"] == w["model"]
        and w["revision"] == launch["revision"]
        and run["target"] == launch["target"],
        "model/TP differs",
    )
    need(
        w["modality"] == "text"
        and w["speculative_tokens"] == 0
        and not any(
            k in w
            for k in (
                "routes",
                "steps",
                "engram",
                "qsa_blocks",
                "rank_observation_provenance",
                "admission_lags_ns",
            )
        ),
        "contaminated workload",
    )
    need(not list(path.glob("kernels-*.json")), "profiler contamination")
    need(
        {p.name for p in path.glob("rank-*.jsonl")}
        == ({f"rank-{i}.jsonl" for i in range(8)} if full else set()),
        "unexpected or missing ranks",
    )
    if (w["model"], w["revision"]) == (ds41_model.MODEL, ds41_model.REVISION):
        cli = ds41_cli
    else:
        need(
            (w["model"], w["revision"]) == (qwen4_model.MODEL, qwen4_model.REVISION),
            "unknown model",
        )
        cli = qwen4_cli
    config = common(launch["serve_argv"], level, disabled)
    contract = {
        k: run[k]
        for k in (
            "model",
            "target",
            "budget",
            "cap",
            "max_len",
            "warmup",
            "disable_custom_all_reduce",
            "hardware_run_performed",
        )
    }
    contract.update(
        revision=w["revision"], launch=digest([config, launch.get("serve_env")])
    )
    if hw:
        spec = common(server["serve_argv"], level, disabled)
        machine = {
            k: server["hardware"][k]
            for k in ("devices", "driver", "cuda", "torch", "nccl")
        }
        contract["runtime"] = digest(
            [spec, server["vllm_version"], machine, server.get("serve_env")]
        )
    origin = client["client_trace"]["window_start_ns"]
    start, end = run["started_ns"], run["finished_ns"]
    need(
        start <= origin < client["client_trace"]["window_end_ns"] <= end,
        "client outside session interval",
    )
    scores = compare_client(client, w, 8, {})["scores"]
    cohort = {}
    plan_rows = {x["id"]: x for x in plan["requests"]}
    need(
        len(plan_rows) == len(plan["requests"]) == len(w["requests"]),
        "plan count differs",
    )
    for x in w["requests"]:
        rid = x["id"]
        p = plan_rows[rid]
        need(
            x["scheduled_at_ns"] == p["at_ns"]
            and len(x["output_ids"]) == p["output_tokens"]
            and ("prompt_ids" not in p or p["prompt_ids"] == x["prompt_ids"]),
            "plan differs from delivered workload",
        )
        cohort[rid] = [x["scheduled_at_ns"], x["prompt_ids"], x["output_ids"]]
    data = {
        "sid": sid,
        "cli": cli,
        "contract": contract,
        "cohort": digest(cohort),
        "plan": digest(plan),
        "prompts": sorted({digest(x[1]) for x in cohort.values()}),
        "level": level,
        "start": start,
        "end": end,
        "issued": {r["id"]: r["at_ns"] for r in w["requests"]},
        "w": w,
        "client": client,
        "scores": scores,
    }
    if not hook:
        need(
            not list(path.glob("scheduler*.jsonl"))
            and not (path / "trace.json").exists(),
            "hook records in unhooked session",
        )
        return data
    trace = read(path / "trace.json")
    rep = read(path / "replay.json")
    meta = {
        "session_id": sid,
        "model": w["model"],
        "revision": w["revision"],
        "world_size": 8,
    }
    need(
        all(trace.get(k) == v == rep.get(k) for k, v in meta.items()),
        "replay metadata mismatch",
    )
    need(
        not any(
            k in trace for k in ("routes", "engram", "qsa_blocks", "admission_lags_ns")
        ),
        "expected default replay",
    )
    opts = options(rep)
    need(
        opts["budget"] == run["budget"] and opts["cap"] == run["cap"],
        "budget contract mismatch",
    )
    need(
        digest(cli.simulate(trace, 8, client=client, **opts)) == digest(rep),
        "stale replay",
    )
    sched = journal(path / "scheduler-batches.jsonl")
    bs = light_batches(sched, client, meta, hw)
    need(
        bs and first_shape_difference(bs, trace["steps"]) is None,
        "scheduler members differ",
    )
    records = admission.join(sched, client["engine_ids"], data["issued"], origin)
    need(records, "missing admissions")
    rows = []
    if full:
        ws = {r: journal(path / f"rank-{r}.jsonl") for r in range(8)}
        _, rows = merge(
            sched, ws, meta, client["engine_ids"], client["clock_domain"], hw
        )
        for batch in rows:
            for row in batch:
                rank_windows(row)
                need(not row.get("profiler_batches"), "profiled worker")
                if hw:
                    need(
                        row["device_uuid"] == machine["devices"][row["rank"]]["uuid"],
                        "worker uuid mismatch",
                    )
    data.update(
        trace=trace,
        rep=rep,
        opts=opts,
        records=records,
        bs=bs,
        workers=rows,
        origin=origin,
        first=sched[bs[0]["batch_index"]],
    )
    return data


def phase(rounds):
    from pathlib import Path

    trials = [{k: load(Path(d) / k, k) for k in LEVELS} for d in rounds]
    need(trials, "no sessions")
    anchor = trials[0]["full"]
    sessions = []
    orders = []
    last = -1
    for rnd in trials:
        order = sorted(rnd, key=lambda k: rnd[k]["start"])
        orders.append(order)
        for level in order:
            d = rnd[level]
            need(
                d["contract"] == anchor["contract"]
                and d["plan"] == anchor["plan"]
                and d["cohort"] == anchor["cohort"],
                "unpaired contract, plan or output",
            )
            need(
                d["sid"] not in sessions and last <= d["start"],
                "reused or overlapping session",
            )
            sessions.append(d["sid"])
            last = d["end"]
            need(
                d.setdefault("opts", anchor["opts"]) == anchor["opts"],
                "simulation assumptions differ",
            )
    balanced = all(
        sum(order[i] == l for order in orders) * 3 == len(orders)
        for i in range(3)
        for l in LEVELS
    )
    identity = {
        "contract": anchor["contract"],
        "options": anchor["opts"],
        "sessions": sessions,
        "orders": orders,
        "position_balanced": balanced,
        "plan": anchor["plan"],
        "prompts": anchor["prompts"],
        "cohort": anchor["cohort"],
        "begin": min(d["start"] for d in trials[0].values()),
        "end": last,
    }
    return trials, identity


def split(train, val):
    need(train["end"] <= val["begin"], "holdout precedes training")
    need(
        not set(train["sessions"]).intersection(val["sessions"]),
        "overlapping session IDs",
    )
    need(
        train["plan"] != val["plan"]
        and not set(train["prompts"]).intersection(val["prompts"]),
        "reused prompt or plan",
    )
    need(
        val["contract"] == train["contract"] and val["options"] == train["options"],
        "unpaired hardware or engine configuration",
    )


def batches(d):
    return [
        {
            "members": b["members"],
            "wall_ns": b["update_end_ns"] - b["schedule_begin_ns"],
        }
        for b in d["bs"]
    ]


def graph_list(data):
    return [
        s["resource_timeline"]["events"]
        for d in data
        for s in d["rep"]["fixed"]["steps"]
    ]


def price_check(trials):
    from .tp8_price_audit import audit_prices

    data = [r["full"] for r in trials]
    return audit_prices(graph_list(data), [w for d in data for w in d["workers"]])


def fit_cost(data):
    from .tp8_fit import optimize

    walls = [b["wall_ns"] for d in data for b in batches(d)]
    messages = {"backend": "tp8_sizes", "prices": []}
    solution = optimize(graph_list(data), walls, data[0]["opts"]["rates"], messages)
    lag = round(median(median(r["lag_ns"] for r in d["records"]) for d in data))
    params = {
        "rates": solution.pop("rates"),
        "message_model": messages,
        "admission_lag_ns": lag,
    }
    return {"parameters": params, "solution": solution, "training_walls_ns": walls}


def fixed(d, model):
    from .tp8_fit import _simulate

    base = d["rep"]
    after = _simulate(d, model["parameters"], d["trace"], True)
    bs = batches(d)
    out = {}
    for m, p in (("baseline", base), ("fitted", after)):
        vals = [
            s["cost_ns"] - b["wall_ns"]
            for s, b in zip(p["fixed"]["steps"], bs, strict=True)
        ]
        out[m] = {
            "signed_batch_error_ns": vals,
            "mae_ns": mean(abs(x) for x in vals),
            "first_free_divergence": p["first_shape_difference"],
        }
    return out


def compact(scores):
    return {p: {k: scores[p].get(k) for k in METRICS} for p in PROFILES}


def score_none(d, models):
    from .tp8_fit import _simulate

    actual = compact(d["scores"])
    predictions = {}
    for mode in MODELS:
        raw = _simulate(
            d,
            models[mode]["parameters"] if mode != "baseline" else None,
            d["w"],
            False,
            "baseline" if mode == "baseline" else "calibrated",
        )
        predictions[mode] = compact(raw["free"]["scores"])
    errors = {}
    for p in PROFILES:
        rows = {}
        for k, x in actual[p].items():
            signed = {m: delta(predictions[m][p][k], x) for m in MODELS}
            rows[k] = {
                "actual": x,
                "predicted": {m: predictions[m][p][k] for m in MODELS},
                "signed": signed,
                "relative": {
                    m: err / x if x and err is not None else None
                    for m, err in signed.items()
                },
            }
        errors[p] = rows
    return {
        "errors": errors,
        "loss": {
            m: loss(actual["inferencex"], predictions[m]["inferencex"]) for m in MODELS
        },
    }


def client_contrasts(trials):
    return {
        p: contrasts([{k: compact(r[k]["scores"])[p] for k in LEVELS} for r in trials])
        for p in PROFILES
    }


def observed(d, model):
    from . import tp8_queue
    from .admission import diagnose

    queue = tp8_queue.diagnose(
        d["first"], d["client"]["engine_ids"], d["trace"], d["opts"], d["origin"]
    )
    return {
        "queue": queue,
        "admission": diagnose(
            d["records"],
            d["bs"],
            d["cli"],
            d["trace"],
            d["rep"],
            d["opts"],
            d["origin"],
        ),
        "fixed": fixed(d, model),
    }


def session_detail(trials, models):
    return [
        dict(
            none=score_none(t["none"], models),
            **{level: observed(t[level], models[level]) for level in ("light", "full")},
            paired_batches=paired_batches(batches(t["light"]), batches(t["full"])),
            issue_ns={l: t[l]["issued"] for l in LEVELS},
            client_metrics={l: compact(t[l]["scores"]) for l in LEVELS},
        )
        for t in trials
    ]


def fit(rounds):
    from .tp8_fit import seal

    trials, identity = phase(rounds)
    models = {m: fit_cost([r[m] for r in trials]) for m in ("light", "full")}
    # Selection uses unhooked training sessions only. Costs see only their own tier.
    scores = [score_none(t["none"], models) for t in trials]
    return seal(
        {
            "schema": 1,
            "training": identity,
            "models": models,
            "contrasts": client_contrasts(trials),
            "price_audit": price_check(trials),
            "none": scores,
            "holdout_used": False,
            "selection": choose([s["loss"] for s in scores]),
        }
    )


def evaluate(artifact, rounds):
    need(
        digest({k: v for k, v in artifact.items() if k != "sha256"})
        == artifact["sha256"],
        "frozen artifact changed",
    )
    trials, identity = phase(rounds)
    split(artifact["training"], identity)
    selected = artifact["selection"]["name"]
    scores = session_detail(trials, artifact["models"])
    return {
        "schema": 1,
        "artifact_sha256": artifact["sha256"],
        "holdout": identity,
        "selected": selected,
        "hardware_run_performed": identity["contract"]["hardware_run_performed"],
        "holdout_refitted": False,
        "prices": "unchanged structural baseline in both fits",
        "selection": artifact["selection"],
        "training_price_audit": artifact["price_audit"],
        "contrasts": client_contrasts(trials),
        "sessions": scores,
    }


def contributions(err):
    """Two-factor symmetric attribution of change in absolute prediction error."""
    names = ("baseline", "lag_only", "cost_only", "calibrated")
    if any(err.get(k) is None for k in names):
        return None
    b, l, c, f = (abs(err[k]) for k in names)
    return {
        "absolute_error_change": f - b,
        "lag": ((l - b) + (f - c)) / 2,
        "cost": ((c - b) + (f - l)) / 2,
    }


def render(report):
    from .tp8_summary import NAMES, fmt

    sessions = report["sessions"]
    sel = report["selected"]
    source = "GPU 服务" if report["hardware_run_performed"] else "CPU 回环"
    balanced = "已平衡" if report["holdout"]["position_balanced"] else "未平衡"
    sample = report["training_price_audit"]["small"]
    lines = [
        f"# {source}的三档扰动与留出结果",
        "",
        f"留出 {len(sessions)} 轮，各档运行位置{balanced}。训练控制组选择了 {sel}，留出未重新选型。训练可定价小消息为 {sample['usable_group_samples']}/{sample['expected_calls']}。主实验的两套拟合采用同一份原始通信定价。",
        "",
        "## 无钩子留出客户端的绝对预测误差",
        "",
        "先计算每次会话的绝对误差，再取跨轮中位数。客户端值为实际指标中位数。每轮有符号误差和两种指标口径见 [原始报告](report.json)。",
        "",
        "| 指标 | 客户端 | baseline | light 拟合 | full 拟合 | 训练选择 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, title in NAMES.items():
        div = 1 if k == "output_tok_s" else 1e6
        rows = [s["none"]["errors"]["inferencex"][k] for s in sessions]

        def med(values, div=div):
            return fmt(distribution(values)["median"], div)

        values = [med(v["actual"] for v in rows)]
        for m in (*MODELS, sel):
            values.append(
                med(
                    abs(v["signed"][m]) if v["signed"][m] is not None else None
                    for v in rows
                )
            )
        lines.append("| " + title + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "## 各档客户端指标差",
        "",
        "同轮相减，再取各轮中位数。方括号是各轮最小和最大值。时延增加和吞吐下降均代表服务变慢。流量发出抖动与运行位置详见原始报告。",
        "",
        "| 对比 | P90 TTFT (ms) | P90 TPOT (ms) | 输出 tok/s |",
        "|---|---:|---:|---:|",
    ]
    for a, b in PAIRS:
        pair = a + "-" + b
        vals = []
        for k in METRICS:
            xs = report["contrasts"]["inferencex"][pair][k]["delta"]
            m, l, h = [
                fmt(xs[t], 1 if k == "output_tok_s" else 1e6, True)
                for t in ("median", "min", "max")
            ]
            vals.append(f"{m} [{l}, {h}]")
        lines.append("| " + pair + " | " + " | ".join(vals) + " |")
    if "full" in sessions[0]:
        lines += [
            "",
            "## 首批与固定回放",
            "",
            "| 轮 | 观测档 | 首批队列证据 | 固定批 MAE (ms)，原始 → 拟合 | 自由分歧，原始 → 拟合 |",
            "|---|---|---|---:|---|",
        ]
        for i, s in enumerate(sessions):
            for l in ("light", "full"):
                out = s[l]["fixed"]
                mae = " → ".join(
                    fmt(out[k]["mae_ns"], 1e6) for k in ("baseline", "fitted")
                )
                diff = " → ".join(
                    str(x["index"]) if x else "无"
                    for x in (
                        out[k]["first_free_divergence"] for k in ("baseline", "fitted")
                    )
                )
                lines.append(
                    f"| {i} | {l} | {s[l]['queue']['status']} | {mae} | {diff} |"
                )
    return "\n".join(lines) + "\n"
