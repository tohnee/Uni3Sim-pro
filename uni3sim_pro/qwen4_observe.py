"""Observe Qwen4 indexer outputs and logical expert IDs in eager TP-only workers."""

import re
from functools import partial

from .qwen4_model import text_config

_CFG = text_config()
_RATIO = _CFG["indexer_compress_ratio"]
_WIDTH = _CFG["indexer_budget"] // _RATIO
_LAYERS = {
    "qsa": [
        i for i, kind in enumerate(_CFG["layer_types"]) if kind != "linear_attention"
    ],
    "moe": list(range(_CFG["num_hidden_layers"])),
}
_NAMES = re.compile(r"(?:^|\.)layers\.(\d+)\.(self_attn\.indexer|mlp\.experts)$")


def _selection(ids, pos, *, padded=False):
    full = (pos + 1) // _RATIO
    if not isinstance(ids, list) or (padded and len(ids) != _WIDTH):
        raise ValueError("invalid QSA row width")
    valid = []
    padding = False
    for x in ids:
        if type(x) is not int:
            raise ValueError("expected integer QSA block IDs")
        if x == -1 and padded:
            padding = True
        elif padding or x < 0 or x >= full:
            raise ValueError(
                f"invalid QSA padding or noncausal block {x} at query {pos}"
            )
        else:
            valid.append(x)
    if len(set(valid)) != len(valid) or len(valid) > _WIDTH:
        raise ValueError("duplicate or excess QSA blocks")
    return valid


def _route(ids):
    if (
        not isinstance(ids, list)
        or len(ids) != _CFG["num_experts_per_tok"]
        or any(type(i) is not int or i < 0 or i >= _CFG["num_experts"] for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("expected unique logical top-k expert IDs")
    return ids


def _keys(members):
    seen = set()
    keys = []
    for m in members:
        if (
            not isinstance(m["id"], str)
            or not m["id"]
            or m["id"] in seen
            or type(m["before"]) is not int
            or m["before"] < 0
            or type(m["scheduled"]) is not int
            or m["scheduled"] <= 0
        ):
            raise ValueError("invalid runner member")
        seen.add(m["id"])
        keys.extend(
            (m["id"], pos) for pos in range(m["before"], m["before"] + m["scheduled"])
        )
    if not keys:
        raise ValueError("empty runner members")
    return keys


def _missing(data):
    return {
        name: [i for i in layers if str(i) not in data[name]]
        for name, layers in _LAYERS.items()
    }


class _Handle:
    def __init__(self):
        self.rows = None
        self.bound = {"qsa": {}, "moe": {}}

    def begin(self):
        if self.rows is not None:
            raise RuntimeError("pending Qwen4 batch")
        self.rows = {"qsa": {}, "moe": {}}

    def capture(self, kind, layer, *tensors):
        if self.rows is None:
            return
        rows = self.rows[kind]
        if layer in rows:
            raise ValueError(f"duplicate {kind} layer {layer} in forward")
        # Hidden buffers are reused across layers. Snapshot on the producer
        # stream, and wait for host reads only outside the forward.
        rows[layer] = [t.detach().clone() for t in tensors]

    def indexer(self, layer, module, args, output):
        if self.rows is None:
            return
        if not isinstance(output, tuple) or len(output) != 2 or len(args) < 2:
            raise RuntimeError("unsupported Qwen4 QSAIndexer output contract")
        metadata_fn = getattr(module, "_metadata", None)
        if callable(metadata_fn):
            metadata = metadata_fn()
            if metadata is None:
                return  # profiling path emits placeholders
            raw, _ = metadata
            n = raw.num_actual_tokens
            self.capture(
                "qsa", layer, output[0], raw.logical_positions[:n], raw.token_to_req[:n]
            )
        else:
            self.capture("qsa", layer, output[0], args[1])

    def finish(self, members):
        data, self.rows = self.rows, None
        if data is None:
            raise RuntimeError("no pending Qwen4 batch")
        positions = [pos for _, pos in _keys(members)]
        request_indices = [
            i for i, m in enumerate(members) for _ in range(m["scheduled"])
        ]
        result = {"qsa": {}, "moe": {}, "qsa_row_binding": {}}
        for layer, (rows, pos, *mapping) in data["qsa"].items():
            if mapping and mapping[0].cpu().tolist() != request_indices:
                raise ValueError(
                    "QSA token to request mapping differs from actual runner order"
                )
            result["qsa_row_binding"][str(layer)] = (
                "logical_positions+token_to_req" if mapping else "positions_argument"
            )
            observed = pos.cpu().tolist()
            axes = (
                observed if observed and isinstance(observed[0], list) else [observed]
            )
            if any(axis != positions for axis in axes):
                raise ValueError("QSA query positions differ from actual runner order")
            result["qsa"][str(layer)] = [
                _selection(ids, p, padded=True)
                for p, ids in zip(positions, rows.cpu().tolist(), strict=True)
            ]
        for layer, (rows,) in data["moe"].items():
            result["moe"][str(layer)] = [
                _route(ids)
                for _, ids in zip(positions, rows.cpu().tolist(), strict=True)
            ]
        missing = _missing(result)
        result.update(
            schema=1,
            missing_layers=missing,
            status="incomplete" if any(missing.values()) else "complete",
            hook_bindings=self.bound,
        )
        return {"observations": result}


def _tap(previous, callback):
    if previous is None:
        return callback

    def tap(ids):
        callback(ids)
        previous(ids)

    return tap


def _sink(config, callback):
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
        RoutedExpertsSink,
    )

    return RoutedExpertsSink(config, callback)


def _attach_runner(runner, callback, sink_factory):
    method = getattr(runner, "_quant_method", None)
    if getattr(method, "is_monolithic", False):
        impl = getattr(getattr(method, "moe_kernel", None), "impl", None)
        kernel = getattr(impl, "fused_experts", None)
        if not getattr(kernel, "supports_routing_replay_capture", lambda: False)():
            return "unsupported_monolithic"
        existing = getattr(runner.routed_experts, "routing_sink", None)
        if existing is not None:
            existing.capture_fn = _tap(existing.capture_fn, callback)
        else:
            runner.routed_experts.routing_sink = sink_factory(
                kernel.moe_config, callback
            )
        return "monolithic.routing_sink"
    router = getattr(runner, "router", None)
    if not callable(getattr(router, "set_capture_fn", None)):
        return "unsupported_router"
    router.set_capture_fn(_tap(getattr(router, "capture_fn", None), callback))
    return "router.set_capture_fn"


def install_qwen(model, *, sink_factory=_sink):
    """Install once on the loaded text model, before the first request."""
    h = _Handle()
    for name, module in model.named_modules():
        match = _NAMES.search(name)
        if not match:
            continue
        layer = int(match[1])
        kind = "qsa" if match[2] == "self_attn.indexer" else "moe"
        if layer not in _LAYERS[kind] or str(layer) in h.bound[kind]:
            raise ValueError(f"unexpected Qwen4 layer {name}")
        if kind == "qsa":
            module.register_forward_hook(partial(h.indexer, layer))
            source = "indexer.forward"
        else:
            source = _attach_runner(
                module, partial(h.capture, kind, layer), sink_factory
            )
        h.bound[kind][str(layer)] = source
    return h


_FIELDS = {"qsa": "qsa_blocks", "moe": "routes"}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _stats():
    return {
        "rows": 0,
        "missing_layer_batches": 0,
        "first_missing": None,
        "rank_mismatches": 0,
        "first_rank_mismatch": None,
        "order_only_mismatches": 0,
    }


def _count(summary, name, sample, event):
    summary[name] += 1
    if summary[sample] is None:
        summary[sample] = event


def _base_provenance(trace):
    from .text_replay import digest

    return {
        **{k: trace[k] for k in ("model", "revision", "world_size", "session_id")},
        "workload_sha256": digest(trace["requests"]),
        "schedule_sha256": digest(trace["steps"]),
    }


def _collect(row, keys, ledgers, summary):
    obs = row.get("observations") or {}
    if obs:
        _check(obs.get("schema") == 1, "unsupported Qwen4 observations schema")
        _check(
            all(isinstance(obs.get(k), dict) for k in _LAYERS),
            "invalid Qwen4 observation groups",
        )
        missing = _missing(obs)
        status = "incomplete" if any(missing.values()) else "complete"
        _check(
            missing == obs.get("missing_layers") and obs.get("status") == status,
            "inconsistent Qwen4 layer coverage",
        )
    for kind, layers in _LAYERS.items():
        ledger = ledgers[kind]
        out = summary[kind]
        data = obs.get(kind, {}) if keys else {}
        _check(
            set(data) <= set(map(str, layers)), f"unexpected {kind} observation layer"
        )
        for i in layers:
            layer = str(i)
            where = {"batch_index": row["batch_index"], "rank": row["rank"], "layer": i}
            if layer not in data:
                _count(out, "missing_layer_batches", "first_missing", where)
                continue
            pairs = zip(keys, data[layer], strict=True)
            for (rid, pos), ids in pairs:
                event = {**where, "request": rid, "position": pos}
                if kind == "qsa":
                    _selection(ids, pos)
                    full = (pos + 1) // _RATIO
                    width = min(full, _WIDTH)
                    out["budget_limited_rows"] += int(full > _WIDTH)
                    out["selected_blocks"] += len(ids)
                    if width != len(ids):
                        _count(
                            out,
                            "cardinality_mismatches",
                            "first_cardinality_mismatch",
                            {**event, "expected": width, "observed": len(ids)},
                        )
                else:
                    _route(ids)
                out["rows"] += 1
                token = ledger.setdefault(rid, {}).setdefault(str(pos), {})
                if row["rank"] == 0:
                    token[layer] = list(ids)
                elif layer in token and token[layer] != ids:
                    if set(token[layer]) != set(ids):
                        _count(out, "rank_mismatches", "first_rank_mismatch", event)
                    else:
                        out["order_only_mismatches"] += 1


def enrich_qwen(trace, rank_records):
    """Canonicalize validated worker rows in batch/rank order. Preserve the original input."""
    from .qwen4_cli import check_input
    from .text_replay import digest

    requests = check_input(trace, True)
    meta = {k: trace[k] for k in ("model", "revision", "world_size", "session_id")}
    world = meta["world_size"]
    _check(world in (4, 8) and bool(meta["session_id"]), "missing TP or session")
    _check(
        not any(k in trace for k in _FIELDS.values()),
        "cannot overwrite existing ledgers",
    )
    expected = {
        (rid, p)
        for rid, r in requests.items()
        for p in range(len(r["prompt_ids"]) + len(r["output_ids"]) - 1)
    }
    seen = set()
    ledgers = {"qsa": {}, "moe": {}}
    summary = {
        "qsa": _stats(),
        "moe": _stats(),
        "policy": "replay conditioned on given token IDs and rank-agreed observed sets",
    }
    summary["qsa"].update(
        cardinality_mismatches=0,
        first_cardinality_mismatch=None,
        budget_limited_rows=0,
        selected_blocks=0,
    )
    prev = -1
    for step, rows in zip(trace["steps"], rank_records, strict=True):
        _check(len(rows) == world, "incomplete rank set")
        batch = rows[0]["batch_index"]
        _check(type(batch) is int and batch > prev, "invalid observation batch index")
        prev = batch
        match = set(_keys(step["members"]))
        _check(
            not seen.intersection(match),
            "duplicate token position across measured batches",
        )
        seen.update(match)
        for rank, row in enumerate(rows):
            _check(
                all(row[k] == v for k, v in meta.items()),
                "observation provenance mismatch",
            )
            _check(
                row["rank"] == rank and row["batch_index"] == batch,
                "misordered observation rank or batch",
            )
            source = row["source_kind"]
            _check(
                source in ("cpu_fixture", "cuda_events")
                and source == summary.setdefault("source_kind", source),
                "inconsistent observation source kind",
            )
            keys = _keys(row["runner_members"]) if row.get("runner_members") else None
            _check(
                keys is None or set(keys) == match,
                "runner members differ from measured schedule",
            )
            _collect(row, keys, ledgers, summary)
    _check(seen == expected, "incomplete observation token stream")
    trace = dict(trace)
    provenance = {
        **_base_provenance(trace),
        "source_kind": summary["source_kind"],
        "digests": {},
    }
    summary["status"] = "complete"
    for kind, outkey in _FIELDS.items():
        stats = summary[kind]
        stats["expected_rows"] = world * len(expected) * len(_LAYERS[kind])
        ok = stats["rows"] == stats["expected_rows"] and stats["rank_mismatches"] == 0
        stats["imported"] = ok
        stats["by_phase_layer"] = _usage(requests, kind, ledgers[kind]) if ok else None
        if ok:
            trace[outkey] = ledgers[kind]
            provenance["digests"][outkey] = digest(trace[outkey])
        else:
            summary["status"] = "incomplete"
    if provenance["digests"]:
        trace["rank_observation_provenance"] = provenance
    return trace, summary


def check_provenance(trace, world):
    from .text_replay import digest

    if "rank_observation_provenance" not in trace:
        return
    provenance = trace["rank_observation_provenance"]
    try:
        base = _base_provenance(trace)
        digests = {k: digest(trace[k]) for k in _FIELDS.values() if k in trace}
        ok = (
            world == trace["world_size"]
            and all(provenance[k] == v for k, v in base.items())
            and provenance["source_kind"] in ("cpu_fixture", "cuda_events")
            and digests
            and digests == provenance["digests"]
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid Qwen4 rank observation provenance") from exc
    _check(ok, "mismatched Qwen4 rank observation provenance")


def get_selected(ledger, rid, pos, layer):
    try:
        ids = ledger[rid][str(pos)][str(layer)]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(
            f"missing QSA selection for {rid} token {pos} layer {layer}"
        ) from exc
    return _selection(ids, pos)


def _usage(requests, kind, values):
    from collections import Counter

    usage = {"prefill": {}, "decode": {}}
    for rid, tokens in values.items():
        prompt_end = len(requests[rid]["prompt_ids"])
        for pos, levels in tokens.items():
            phase = usage["prefill"] if int(pos) < prompt_end else usage["decode"]
            visible = int(pos) + 1
            for layer, ids in levels.items():
                record = phase.setdefault(layer, {"token_rows": 0})
                record["token_rows"] += 1
                if kind == "qsa":
                    for k, n in (
                        ("selected_blocks", len(ids)),
                        ("visible_blocks", visible // _RATIO),
                        ("tail_tokens", visible % _RATIO),
                        ("budget_limited_rows", int(visible // _RATIO > _WIDTH)),
                    ):
                        record[k] = record.get(k, 0) + n
                else:
                    hist = record.setdefault("expert_histogram", Counter())
                    hist.update(map(str, ids))
                    record["assignments"] = record.get("assignments", 0) + len(ids)
                    record["active_experts"] = len(hist)
    return usage
