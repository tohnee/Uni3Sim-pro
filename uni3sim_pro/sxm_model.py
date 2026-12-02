"""Qwen3-4B BF16 TP2 operator and memory model in the Uni3Sim single-pool time domain."""

from collections import Counter, defaultdict
from math import ceil, isfinite
from statistics import mean, median
from uuid import UUID
from .calibration import MODEL, REVISION, VERSION, signature
from .sxm_sku import CATALOG, verify_board

KV_BLOCK = 1179648
GEMMS = {
    "qkv": (2560, 3072),
    "o": (2048, 2560),
    "gate_up": (2560, 9728),
    "down": (4864, 2560),
    "lm_head": (2560, 75968),
}
MOVE = ("h2d", "d2h", "duplex", "d2h_gemm", "peer_duplex")
POINTWISE = ("rms", "add_rms", "q_norm", "k_norm", "rope", "kv_write", "swiglu")
CONTRACT = "qwen3-4b-bf16-tp2-sxm-v1"
MIXED_GRID = "request_q_kv_v2"


def mixed_case(prefill, decode):
    """Canonical per-sequence (query, final KV) lengths, retaining the phase split."""
    pairs = sorted(prefill)
    dec = sorted(decode)
    batch = len(pairs) + len(dec)
    q, k = zip(*pairs)
    if (len(pairs) == batch // 2 and len(set(q)) == 1 and q == k and len(set(dec)) == 1):
        return ("mixed", dec[0], batch, q[0])
    return ("mixed_layout", q + (1,) * len(dec), k + tuple(dec), len(pairs))


def case_key(case):
    if case[0] == "mixed_layout":
        op, q, k, npre = case
        return op, tuple(q), tuple(k), npre
    return tuple(case)


def mixed_lengths(case):
    if case[0] == "mixed_layout":
        return case[1], case[2], case[3]
    _, context, b, chunk = case
    npre = b // 2
    return (chunk,) * npre + (1,) * (b-npre), (chunk,) * npre + (context,) * (b-npre), npre


def causal_pairs(q, k):
    return sum(a * (b-a) + a * (a+1) // 2 for a, b in zip(q, k, strict=True))


def geometry(op, x):
    return (x, *GEMMS[op])


def cases(split, mixed_layout_grid=MIXED_GRID):
    if split not in ("train", "holdout"):
        raise ValueError("expected train or holdout")
    train = split == "train"
    rows = (1, 2, 4, 8, 16, 32, 64, 128) if train else (3, 12, 48)
    cells = [(op, x, 1, 0) for op in (*GEMMS, *POINTWISE, "ar", "ag", "ag_gemm") for x in rows]
    long_rows = (256, 512, 1024, 2048, 4096) if train else (192, 768, 1536, 3072)
    cells.extend((op, x, 1, 0) for op in ("qkv", "o", "gate_up", "down", *POINTWISE, "ar") for x in long_rows)
    for batch in (1, 2, 4):
        cells.extend(("prefill", x, batch, 0) for x in ((2, 4, 8, 16, 32, 64, 128) if train else (3, 12, 48)))
        cells.extend(("prefill", x, batch, 0) for x in long_rows)
        cells.extend(
            ("decode", x, batch, 0) for x in ((2, 4, 8, 16, 32, 128, 512, 2048) if train else (6, 64, 256))
        )
        for q in (4, 16):
            for k in (32, 128, 512) if train else (64, 256):
                cells.append(("extend", k, batch, q))
                if batch > 1:
                    cells.append(("mixed", k, batch, q))
    cells.extend((op, KV_BLOCK * n, 1, 0) for op in MOVE for n in ((1, 4, 16) if train else (2, 8)))
    for op, working in (
        ("cache_copy", (64, 256, 1024) if train else (128, 512)),
        ("stream_copy", (128 * 1024, 256 * 1024, 512 * 1024) if train else (192 * 1024, 384 * 1024)),
    ):
        cells.extend((op, x * 1024, 1, 0) for x in working)
    if mixed_layout_grid not in (None, MIXED_GRID):
        raise ValueError("unknown mixed attention measurement grid")
    if mixed_layout_grid:
        # Measure prefix extension, unequal chunk lengths and non-50/50 batches.
        for past in ((64, 512, 1024, 2048) if train else (128, 768, 1536)):
            cells.extend((
                mixed_case([(16, past + 16)], [512]),
                mixed_case([(4, past + 4), (16, 48)], [128]),
                mixed_case([(8, past + 8)], [64, 256, 512]),
            ))
    return cells


def step_ops(shape):
    if not shape or any(
        p not in ("d", "p")
        or type(n) is not int
        or n <= 0
        or type(c) is not int
        or c < 0
        or (p == "d" and n != 1)
        for p, c, n in shape
    ):
        raise ValueError("expected synchronous, nonspeculative Qwen step")
    b = len(shape)
    tokens = sum(n for _, _, n in shape)
    counts = Counter({(op, tokens, 1, 0): 36 for op in ("qkv", "o", "gate_up", "down", "swiglu")})
    counts["rms", tokens, 1, 0] = 1
    counts["add_rms", tokens, 1, 0] = 72
    for op in ("q_norm", "k_norm", "rope", "kv_write"):
        counts[op, tokens, 1, 0] = 36
    counts["lm_head", b, 1, 0] = counts["ag", b, 1, 0] = 1
    counts["ar", tokens, 1, 0] = 73
    pre = [(c, n) for p, c, n in shape if p == "p"]
    q = ceil(tokens / b)
    k = ceil(sum(c + n for _, c, n in shape) / b)
    if not pre:
        attn = ("decode", k, b, 0)
    elif len(pre) < b:
        attn = mixed_case([(n, c+n) for c, n in pre], [c+n for p, c, n in shape if p == "d"])
    elif all(c == 0 for c, _ in pre):
        attn = ("prefill", q, b, 0)
    else:
        attn = ("extend", k, b, q)
    counts[attn] = 36
    return counts


def machine_key(m):
    return {
        k: m[k]
        for k in (
            "target",
            "devices",
            "architecture",
            "driver",
            "torch",
            "cuda",
            "nccl",
            "nccl_env",
            "topology",
            "peer_access",
            "host_boot_id",
        )
    }


def validate_machine(machine, target):
    if (
        target not in CATALOG
        or machine["target"] != target
        or len(machine["devices"]) != 2
        or len(machine["architecture"]) != 2
    ):
        raise ValueError("expected exact two-rank SXM identity")
    for rank, (dev, arch) in enumerate(zip(machine["devices"], machine["architecture"], strict=True)):
        if dev["rank"] != rank or arch["rank"] != rank:
            raise ValueError("rank order differs from inventory")
        verify_board(target, dev, arch)
    if (
        len({d["uuid"] for d in machine["devices"]}) != 2
        or len({a["pci_bus_id"] for a in machine["architecture"]}) != 2
    ):
        raise ValueError("two distinct physical boards required")


def checked_rows(raw, split):
    if (
        raw["schema"] != 1
        or raw["contract"] != CONTRACT
        or raw["model_revision"] != REVISION
        or raw["split"] != split
        or raw["source_kind"] not in ("synthetic_fixture", "cuda")
        or not raw["run_id"]
    ):
        raise ValueError("invalid experiment contract")
    validate_machine(raw["machine"], raw["target"])
    if raw["source_kind"] == "cuda":
        runtime = raw["runtime"]
        machine = raw["machine"]
        sensors = raw.get("telemetry_by_rank", [])
        if (
            runtime.get("vllm") != VERSION
            or runtime.get("attention") != "FLASH_ATTN"
            or runtime.get("fa_version") not in (2, 3)
            or runtime.get("dtype") != "bfloat16"
            or runtime.get("mode") != "eager"
            or machine["torch"].split("+")[0] != "2.8.0"
            or raw.get("warmup", 0) < 1
            or raw["repeats"] < 2
            or len(sensors) != 2
            or not all(machine["peer_access"])
        ):
            raise ValueError("missing pinned CUDA runtime, peer access, warmups or device telemetry")
        for rank, stream in enumerate(sensors):
            UUID(machine["devices"][rank]["uuid"].lower().removeprefix("gpu-"))
            if (
                machine["architecture"][rank].get("sm_count", 0) <= 0
                or len(stream) < 2
                or any(
                    not {
                        "sample_host_ns",
                        "clocks.current.sm",
                        "clocks.current.memory",
                        "power.draw",
                        "temperature.gpu",
                        "pstate",
                    }
                    <= r.keys()
                    for r in stream
                )
            ):
                raise ValueError("missing real-device geometry or clock samples")
    expected = set(cases(split, raw.get("mixed_layout_grid")))
    rows = {}
    for row in raw["rows"]:
        key = case_key(row["case"])
        if key not in expected or key in rows or len(row["ranks"]) != 2:
            raise ValueError("unexpected or duplicate case")
        for i, r in enumerate(row["ranks"]):
            if r["rank"] != i or r["uuid"] != raw["machine"]["devices"][i]["uuid"]:
                raise ValueError("wrong rank owner")
            for metric in ("gpu_ns", "host_submit_ns"):
                v = r[metric]
                if (
                    len(v) != raw["repeats"]
                    or len(v) < 1
                    or any(type(n) not in (int, float) or not isfinite(n) or n <= 0 for n in v)
                ):
                    raise ValueError("invalid timing samples")
        rows[key] = row
    if rows.keys() != expected:
        raise ValueError("incomplete measurement grid")
    return rows


class Bank:
    def __init__(self, profile):
        if (
            profile["schema"] != 1
            or profile["contract"] != CONTRACT
            or profile["revision"] != REVISION
            or profile["source_kind"] not in ("cuda", "synthetic_fixture")
            or profile["hardware_run_performed"] is not (profile["source_kind"] == "cuda")
        ):
            raise ValueError("invalid cost profile identity or evidence category")
        validate_machine(profile["machine"], profile["target"])
        self.profile = profile
        self.table = {case_key(r["case"]): r["gpu_p50_by_rank_ns"] for r in profile["training_cells"]}
        if (
            len(self.table) != len(profile["training_cells"])
            or set(self.table) != set(cases("train", profile.get("mixed_layout_grid")))
            or any(
                len(v) != 2 or any(type(n) not in (float, int) or not isfinite(n) or n <= 0 for n in v)
                for v in self.table.values()
            )
        ):
            raise ValueError("incomplete, duplicate or invalid operator prices")
        self.series = defaultdict(list)
        self.mixed = []
        for key, times in self.table.items():
            op, x, b, q = key
            if op in ("mixed", "mixed_layout"):
                qs, ks, npre = mixed_lengths(key)
                self.mixed.append((qs, ks, npre, causal_pairs(qs, ks), times))
            if op != "mixed_layout":
                self.series[op, b, q].append((x, times))
        for values in self.series.values():
            values.sort()

    def estimate(self, key, *, legacy_mixed=False):
        key = case_key(key)
        if legacy_mixed and key[0] in ("mixed", "mixed_layout"):
            qs, ks, npre = mixed_lengths(key)
            key = ("mixed", ceil(mean(ks[npre:])), len(qs), ceil(mean(qs[:npre])))
        if key in self.table:
            return self.table[key], "exact"
        if not legacy_mixed and key[0] in ("mixed", "mixed_layout"):
            return self.estimate_mixed(key)
        op, x, b, q = key
        groups = [g for g in self.series if g[0] == op]
        if not groups:
            raise ValueError("operator missing from calibration: " + op)
        group = min(groups, key=lambda g: (abs(g[1] - b), abs(g[2] - q), g))
        points = self.series[group]
        approx = group != (op, b, q)
        if x <= points[0][0] or x >= points[-1][0]:
            value = (points[0] if x <= points[0][0] else points[-1])[1]
            return value, "nearest_geometry" if approx else "outside_range"
        for (left, a), (right, c) in zip(points, points[1:]):
            if x <= right:
                f = (x - left) / (right - left)
                return [
                    round(u + (v - u) * f) for u, v in zip(a, c, strict=True)
                ], "nearest_geometry" if approx else "interpolate"
        raise AssertionError("unreachable")

    def estimate_mixed(self, key):
        qs, ks, npre = mixed_lengths(key)
        work = causal_pairs(qs, ks)
        # Interpolate only across one changing KV coordinate with identical
        # phase membership and query geometry. All other approximations are explicit.
        same_q = [row for row in self.mixed if row[0] == qs and row[2] == npre]
        for axis in range(len(ks)):
            matching = sorted((k[axis], times) for _, k, _, _, times in same_q
                              if k[:axis] == ks[:axis] and k[axis+1:] == ks[axis+1:])
            for (left, a), (right, b) in zip(matching, matching[1:]):
                if left < ks[axis] < right:
                    f = (ks[axis] - left) / (right - left)
                    return [round(u + (v-u)*f) for u,v in zip(a,b,strict=True)], "layout_interpolate"
        dec = len(qs)-npre
        def distance(row):
            q, k, p, w, _ = row
            return (abs(p-npre) + abs(len(q)-p-dec), abs(sum(q)-sum(qs)), abs(w-work),
                    abs(sum(k)-sum(ks)), q, k)
        _, _, _, base_work, times = min(self.mixed, key=distance)
        return [max(1, round(t * work / base_work)) for t in times], "layout_work_scaled"


def fit(train, holdout):
    a, b = checked_rows(train, "train"), checked_rows(holdout, "holdout")
    if (
        train["source_kind"] != holdout["source_kind"]
        or train["run_id"] == holdout["run_id"]
        or machine_key(train["machine"]) != machine_key(holdout["machine"])
        or train["runtime"] != holdout["runtime"]
        or train.get("mixed_layout_grid") != holdout.get("mixed_layout_grid")
    ):
        raise ValueError("training and holdout must be independent runs on the same target and runtime")
    profile = dict(
        schema=1,
        contract=CONTRACT,
        mixed_layout_grid=train.get("mixed_layout_grid"),
        target=train["target"],
        source_kind=train["source_kind"],
        hardware_run_performed=train["source_kind"] == "cuda",
        model=MODEL,
        revision=REVISION,
        train_id=train["run_id"],
        holdout_id=holdout["run_id"],
        machine=machine_key(train["machine"]),
        runtime=train["runtime"],
        training_cells=[],
        holdout={},
        holdout_cells=[],
    )
    for case, row in sorted(a.items()):
        profile["training_cells"].append(
            dict(
                case=list(case),
                gpu_p50_by_rank_ns=[median(r["gpu_ns"]) for r in row["ranks"]],
                host_submit_p50_by_rank_ns=[median(r["host_submit_ns"]) for r in row["ranks"]],
            )
        )
    bank = Bank(profile)
    errors = defaultdict(list)
    mixed_rows = []
    for case, row in sorted(b.items()):
        pred, method = bank.estimate(case)
        observed = median(max(pair) for pair in zip(*(r["gpu_ns"] for r in row["ranks"]), strict=True))
        pct = 100 * (max(pred) / observed - 1)
        if case[0] == "mixed_layout":
            legacy, _ = bank.estimate(case, legacy_mixed=True)
            mixed_rows.append(dict(case=list(case), observed_ns=observed, legacy_predicted_ns=max(legacy),
                                   per_request_predicted_ns=max(pred), method=method,
                                   legacy_abs_pct=100*abs(max(legacy)/observed-1), per_request_abs_pct=abs(pct)))
        profile["holdout_cells"].append(
            dict(
                case=list(case),
                method=method,
                predicted_rankmax_ns=max(pred),
                observed_rankmax_p50_ns=observed,
                signed_pct=pct,
            )
        )
        errors[case[0]].append(pct)
    profile["holdout"] = {
        op: dict(n_cases=len(v), mape_pct=mean(abs(n) for n in v), bias_pct=mean(v))
        for op, v in errors.items()
    }
    profile["mixed_holdout_comparison"] = dict(cases=len(mixed_rows), rows=mixed_rows,
        legacy_mape_pct=mean(r["legacy_abs_pct"] for r in mixed_rows) if mixed_rows else None,
        per_request_mape_pct=mean(r["per_request_abs_pct"] for r in mixed_rows) if mixed_rows else None)
    return profile


def validate_service(profile, raw):
    if (
        raw["kind"] != ("vllm_cuda" if profile["source_kind"] == "cuda" else "synthetic_fixture")
        or raw["profile"].get("target") != profile["target"]
        or raw["profile"].get("revision") != REVISION
    ):
        raise ValueError("service and operator profile have different source kinds, SKU or revision")
    p = raw["profile"]
    m = profile["machine"]
    if (
        raw["clock_id"] != m["host_boot_id"]
        or any(
            p.get(k) != m[k]
            for k in ("devices", "architecture", "torch", "cuda", "nccl", "driver", "topology", "nccl_env")
        )
        or p["vllm"] != VERSION
        or p["tensor_parallel"] != 2
    ):
        raise ValueError(
            "service must match board UUIDs, geometry, boot clock and runtime of operator measurements"
        )


class NodeCosts:
    def __init__(self, bank, training=None, *, legacy_mixed=False):
        self.bank = bank
        self.legacy_mixed = legacy_mixed
        self.net = {}
        self.residual = {}
        if training is None:
            return
        validate_service(bank.profile, training)
        prompts = {r["id"]: len(r["prompt_ids"]) for r in training["requests"]}
        samples = defaultdict(list)
        for s in training["steps"]:
            shape = signature(s["members"], prompts)
            for op, width, expected in (
                ("all_reduce", 5120, sum(n for _, _, n in shape)),
                ("all_gather", 151936, len(shape)),
            ):
                group = [[x for x in r["ops"] if x["kind"] == op] for r in s["rank_steps"]]
                if all(
                    xs and all(x["input_bytes"] == width * expected and x["dtype"] == "bfloat16" for x in xs)
                    for xs in group
                ):
                    samples["ar" if op == "all_reduce" else "ag", expected].append(
                        [sum(x["end_ns"] - x["begin_ns"] for x in xs) for xs in group]
                    )
        self.net = {k: [median(col) for col in zip(*rows, strict=True)] for k, rows in samples.items()}
        errors = defaultdict(list)
        for s in training["steps"]:
            shape = signature(s["members"], prompts)
            pred = self.explain(shape)["per_rank_ns"]
            errors[self.phase(shape)].append(
                [r["gpu_ns"] - v for r, v in zip(s["rank_steps"], pred, strict=True)]
            )
        self.residual = {k: [median(col) for col in zip(*rows, strict=True)] for k, rows in errors.items()}

    @staticmethod
    def phase(shape):
        return "".join(sorted({p for p, _, _ in shape}))

    def explain(self, shape):
        sums = [0, 0]
        parts = []
        for key, count in step_ops(shape).items():
            value, method = self.bank.estimate(key, legacy_mixed=self.legacy_mixed)
            cost = [v * count for v in value]
            if key[:2] in self.net:
                cost = self.net[key[:2]]
                method = "observed_training_collectives"
            parts.append(dict(case=list(key), count=count, method=method, per_rank_total_ns=cost))
            for i in range(2):
                sums[i] += cost[i]
        correction = self.residual.get(self.phase(shape), [0, 0])
        return dict(
            components=parts,
            per_rank_ns=[max(1, round(v + d)) for v, d in zip(sums, correction, strict=True)],
            training_residual_ns=correction,
            network_method="training_dispatch_with_nccl_fallback" if self.net else "standalone_nccl",
        )

    def lookup(self, shape):
        row = self.explain(shape)
        methods = {x["method"] for x in row["components"]} - {"exact", "observed_training_collectives"}
        return max(row["per_rank_ns"]), "+".join(sorted(methods)) or "exact", shape
