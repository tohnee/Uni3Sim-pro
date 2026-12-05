"""Pinned Qwen4 text backbone, BF16 KV and n-gram rows, FP32 GDN state."""

import json
from functools import lru_cache
from pathlib import Path

from .metrics import integer

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
CONFIG = Path(__file__).resolve().parents[1] / "config" / "qwen4-35b-a3b.json"


@lru_cache(maxsize=1)
def text_config():
    return json.loads(CONFIG.read_text())["text_config"]


@lru_cache(maxsize=1)
def _hash_buffers():
    return json.loads(CONFIG.with_name("qwen4-ngram-hash.json").read_text())


def _tp(tp):
    if type(tp) is not int or tp not in (4, 8):
        raise ValueError("Qwen4 supports TP4 or TP8")


def qsa_geometry(visible):
    """Completed index blocks and logical attended token count, including the open tail."""
    integer(visible, "visible")
    c = text_config()
    ratio = c["indexer_compress_ratio"]
    blocks, tail = divmod(visible, ratio)
    return blocks, min(blocks, c["indexer_budget"] // ratio) * ratio + tail


def _state_rows(tp):
    c = text_config()
    kv = max(1, c["num_key_value_heads"] // tp)
    ld, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
    lk, lv = c["linear_num_key_heads"], c["linear_num_value_heads"]
    return {
        "gdn_recurrent": lv * ld * vd * 4 // tp,
        "gdn_conv": (2 * lk * ld + lv * vd)
        * (c["linear_conv_kernel_dim"] - 1)
        * 2
        // tp,
        "ple_conv": c["hc_count"]
        * c["hidden_size"]
        * (c["ple_conv_kernel_size"] - 1)
        * c["ngram_size"]
        * 2,
        "qsa_kv": 2 * kv * c["head_dim"] * 2,
        "qsa_index": c["indexer_kv_heads"] * c["indexer_head_dim"] * 2,
    }


def state_bytes(lengths, tp):
    """Logical populated bytes on one rank; exclude page padding and branch scratch."""
    _tp(tp)
    c = text_config()
    lengths = [integer(n, "context length") for n in lengths]
    if any(n > c["max_position_embeddings"] for n in lengths):
        raise ValueError("request exceeds model position limit")
    active = sum(n > 0 for n in lengths)
    gdn = active * c["layer_types"].count("linear_attention")
    qsa = c["layer_types"].count("full_attention")
    ratio = c["indexer_compress_ratio"]
    rows = _state_rows(tp)
    out = {
        "gdn_recurrent": gdn * rows["gdn_recurrent"],
        "gdn_conv": gdn * rows["gdn_conv"],
        "ple_conv": active * len(c["ple_layer_ids"]) * rows["ple_conv"],
        "qsa_kv": qsa * sum(lengths) * rows["qsa_kv"],
        "qsa_index": qsa * sum(n // ratio for n in lengths) * rows["qsa_index"],
        "qsa_tail": qsa * sum(n % ratio for n in lengths) * rows["qsa_index"],
    }
    return {**out, "total": sum(out.values())}


def ngram_ids(tokens, position):
    """16 logical table keys with EOS-delimited history, using checkpoint int64 buffers."""
    integer(position, "token position")
    if position >= len(tokens):
        raise ValueError("missing n-gram token history")
    c = text_config()
    buf = _hash_buffers()
    eos = c["eos_token_id"]
    rows = []
    mixed = 0
    stopped = False
    for i, mul in enumerate(buf["layer_multipliers"]):
        token = eos if stopped or position < i else tokens[position - i]
        if type(token) is not int or not 0 <= token < c["vocab_size"]:
            raise ValueError("invalid n-gram token ID")
        if i and token == eos:
            stopped = True
        mixed ^= token * mul
        if i:
            for _ in range(c["heads_per_ngram"]):
                j = len(rows)
                rows.append(
                    mixed % buf["ngram_heads_vocab_sizes"][j]
                    + buf["ngram_heads_offsets"][j]
                )
    return rows


def _experts(routes, rid, pos, layer):
    import random

    c = text_config()
    count, k = c["num_experts"], c["num_experts_per_tok"]
    if routes is None:
        # Position-keyed draws keep routes invariant across batching and TP.
        return random.Random(f"qwen4:{rid}:{pos}:{layer}").sample(range(count), k)
    try:
        ids = routes[rid][str(pos)][str(layer)]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"missing expert routes for {rid}/{pos}/{layer}") from exc
    if (
        not isinstance(ids, list)
        or len(ids) != k
        or any(type(i) is not int or not 0 <= i < count for i in ids)
        or len(set(ids)) != k
    ):
        raise ValueError("expected distinct top-k expert IDs")
    return ids


class _Plan:
    """A logical event list and independently checkable category totals."""

    def __init__(self, tp):
        from collections import Counter

        self.ranks = tuple(range(tp))
        self.flops = Counter()
        self.traffic = Counter()
        self.nodes = []
        self.last = None
        self.prefix = ""

    def add(
        self, name, flops=0, hbm=0, *, host=0, operation=None, category=None, **kwargs
    ):
        category = category or name
        if operation:
            self.traffic["tp_collective"] += operation.logical_tx_bytes
        elif host:
            self.traffic["ngram_host"] += host
        else:
            self.flops[category] += flops
            self.traffic[category] += hbm
        resource = "host" if host else "fabric" if operation else "gpu"
        name = self.prefix + name
        after = [self.last] if self.last else []
        self.nodes.append(
            dict(
                name=name,
                resource=resource,
                flops=flops,
                hbm_bytes=hbm,
                host_bytes=host,
                operation=operation,
                after=after,
                **kwargs,
            )
        )
        self.last = name

    def linear(self, name, rows, params, **kwargs):
        self.add(name, 2 * rows * params, 2 * params, **kwargs)

    def collective(self, name, size, *, kind="all_reduce", **kwargs):
        from .fabric import Operation

        self.add(name, operation=Operation(kind, "ring", self.ranks, size), **kwargs)


def _refs(members, layer, names, *, end=False):
    return [
        (m["id"], name, layer, -1, pos)
        for m in members
        if (pos := m["before"] + (m["scheduled"] if end else 0))
        for name in names
    ]


def _ngram(p, members, requests, placement, tp, layer):
    c = text_config()
    buf = _hash_buffers()
    total = sum(buf["ngram_heads_vocab_sizes"])
    divisor = c["make_ngram_vocab_size_divisible_by"]
    chunk = ((total + divisor - 1) // divisor * divisor) // tp
    counts = [0] * tp
    row_bytes = 2 * c["ple_embed_dim"] // len(buf["ngram_heads_vocab_sizes"])
    unique = set()
    for m in members:
        r = requests[m["id"]]
        # Only the processed prefix and prior two tokens participate in each hash.
        prompt = r["prompt_ids"]
        before, after = m["before"], m["before"] + m["scheduled"]
        start = max(0, before - 2)
        tokens = (
            prompt[start:after]
            + r["output_ids"][max(0, start - len(prompt)) : max(0, after - len(prompt))]
        )
        for i in range(before - start, after - start):
            for key in ngram_ids(tokens, i):
                counts[key // chunk] += row_bytes
                unique.add(key)
    info = {
        "placement": placement,
        "bytes_by_rank": counts,
        "unique_rows": len(unique),
        "row_bytes": row_bytes,
        "key_source": "pinned_checkpoint_hash",
    }
    previous = p.last
    amount = sum(counts)
    p.add(
        "ngram_lookup",
        hbm=amount if placement == "device" else 0,
        host=amount if placement == "host" else 0,
        category="ngram_device",
        writes=_refs(members, layer, ["ngram_rows"], end=True),
        meta=info,
    )
    # Potential host overlap; PLE consumes the rows via an explicit state edge.
    if placement == "host":
        p.last = previous
    return info


def _qsa(p, c, members, n, layer, tp, row, qsa_blocks):
    ratio = c["indexer_compress_ratio"]
    slots = blocks = published = tails = 0
    previous, written, current = [], [], []
    for m in members:
        rid, start = m["id"], m["before"]
        end = start + m["scheduled"]
        a, b = start // ratio, end // ratio
        published += b - a
        tails += start % ratio + end % ratio
        if a and b > a:
            previous.append((rid, "qsa_index", layer, -1, a))
        if b > a:
            written.append((rid, "qsa_index", layer, -1, b))
        if b:
            current.append((rid, "qsa_index", layer, -1, b))
        for visible in range(start + 1, end + 1):
            full, count = qsa_geometry(visible)
            if qsa_blocks is not None:
                from .qwen4_observe import get_selected

                selection = get_selected(qsa_blocks, rid, visible - 1, layer)
                count = len(selection) * ratio + visible % ratio
            slots += count
            blocks += full
    h, d = c["hidden_size"], c["head_dim"]
    q = c["num_attention_heads"] * d
    index_width = (c["indexer_n_heads"] + c["indexer_kv_heads"]) * c["indexer_head_dim"]
    # Q plus gate, replicated K/V above KV-head TP, replicated index projections.
    p.linear("qsa_projection", n, h * (2 * q + tp * (row["qsa_kv"] // 2 + index_width)))
    keys = ["qsa_kv", "qsa_tail"]
    p.add(
        "qsa_publish",
        hbm=tp * (row["qsa_kv"] * n + row["qsa_index"] * (published + tails)),
        reads=_refs(members, layer, keys) + previous,
        writes=_refs(members, layer, keys, end=True) + written,
        meta={
            "new_compressed_blocks": published,
            "main_kv_bytes_per_token_per_rank": row["qsa_kv"],
        },
    )
    selected = _refs(members, layer, ["qsa_selection"], end=True)
    p.add(
        "qsa_select",
        2 * blocks * c["indexer_n_heads"] * c["indexer_head_dim"] * tp,
        tp * blocks * row["qsa_index"],
        reads=current,
        writes=selected,
        meta={
            "scored_blocks": blocks,
            "selection": "provided_blocks"
            if qsa_blocks is not None
            else "causal_cardinality_only",
        },
    )
    p.add(
        "qsa_attention",
        4 * slots * q,
        slots * row["qsa_kv"] * tp,
        reads=_refs(members, layer, ["qsa_kv"], end=True) + selected,
        meta={"attended_tokens": slots},
    )
    p.linear("qsa_output", n, h * q)


def _gdn(p, c, members, n, layer, tp, row):
    k = c["linear_key_head_dim"] * c["linear_num_key_heads"]
    v = c["linear_value_head_dim"] * c["linear_num_value_heads"]
    widths = 2 * k + 2 * v + 2 * c["linear_num_value_heads"]
    p.linear("gdn_projection", n, c["hidden_size"] * widths)
    keys = ["gdn_recurrent", "gdn_conv"]
    moves = len(members) + sum(m["before"] > 0 for m in members)
    conv = c["linear_conv_kernel_dim"] * (2 * k + v)
    # Counting decay, state-key and state-query contractions and the rank-one update.
    p.add(
        "gdn",
        n * (7 * v * c["linear_key_head_dim"] + 2 * conv),
        2 * conv + tp * moves * sum(row[k] for k in keys),
        reads=_refs(members, layer, keys),
        writes=_refs(members, layer, keys, end=True),
    )
    p.linear("gdn_output", n, c["hidden_size"] * v)


def _moe(p, c, members, n, layer, tp, routes):
    unique = set()
    for m in members:
        for pos in range(m["before"], m["before"] + m["scheduled"]):
            unique.update(_experts(routes, m["id"], pos, layer))
    h = c["hidden_size"]
    expert = 3 * h * c["moe_intermediate_size"]
    shared = 3 * h * c["shared_expert_intermediate_size"]
    p.linear("router", n, tp * h * (c["num_experts"] + 1))
    p.add(
        "moe",
        2 * n * (c["num_experts_per_tok"] * expert + shared),
        2 * (len(unique) * expert + shared),
        meta={
            "unique_experts": len(unique),
            "assignments": n * c["num_experts_per_tok"],
        },
    )


def step_work(
    members, tp, *, requests, routes=None, qsa_blocks=None, ngram_placement="host"
):
    """Logical costs and dependencies of a TP-only mixed batch, MTP disabled."""
    _tp(tp)
    if ngram_placement not in ("host", "device"):
        raise ValueError("invalid n-gram placement")
    if not members or len({m["id"] for m in members}) != len(members):
        raise ValueError("expected nonempty batch with distinct request IDs")
    n = prefill = sampled = 0
    for m in members:
        r = requests[m["id"]]
        prompt = len(r["prompt_ids"])
        start = integer(m["before"], "before")
        size = integer(m["scheduled"], "scheduled", 1)
        end = start + size
        if (
            start < prompt < end
            or (start >= prompt and size != 1)
            or end > prompt + len(r["output_ids"]) - 1
        ):
            raise ValueError("invalid prefill or non-speculative decode interval")
        prefill += size if start < prompt else 0
        sampled += end >= prompt
        n += size
    p = _Plan(tp)
    c = text_config()
    h, hc = c["hidden_size"], c["hc_count"]
    mix = 2 * h * hc * c["hc_lowrank"] * tp
    inject = h * hc * hc * tp
    row = _state_rows(tp)
    ple_layer = c["ple_layer_ids"][0] - 1
    launch_layer = max(ple_layer - 1, 0) if ngram_placement == "host" else ple_layer
    p.add("embedding", hbm=2 * n * h)
    p.collective("embedding_reduce", 2 * n * h)
    for layer, kind in enumerate(c["layer_types"]):
        if layer == launch_layer:
            p.prefix = ""
            ngram = _ngram(p, members, requests, ngram_placement, tp, ple_layer)
        p.prefix = f"L{layer}."
        if layer == ple_layer:
            p.collective(
                "ple_reduce",
                n * c["ple_embed_dim"] * 2,
                reads=_refs(members, layer, ["ngram_rows"], end=True),
            )
            weights = tp * c["ple_embed_dim"] * (hc + 1) * h
            moves = len(members) + sum(m["before"] > 0 for m in members)
            p.add(
                "ple",
                2 * n * weights,
                2 * weights + moves * tp * row["ple_conv"],
                reads=_refs(members, layer, ["ple_conv"]),
                writes=_refs(members, layer, ["ple_conv"], end=True),
            )
        p.linear("hc_attention", n, mix + inject)
        if kind == "linear_attention":
            _gdn(p, c, members, n, layer, tp, row)
        else:
            _qsa(p, c, members, n, layer, tp, row, qsa_blocks)
        p.collective("attention_reduce", 2 * n * h)
        p.linear("hc_ffn", n, mix + inject)
        _moe(p, c, members, n, layer, tp, routes)
        p.collective("moe_reduce", 2 * n * h)
    p.prefix = ""
    p.linear("hc_final", n, mix)
    if sampled:
        p.linear("lm_head", sampled, h * c["vocab_size"])
        p.collective(
            "logits_gather", 2 * sampled * c["vocab_size"] // tp, kind="all_gather"
        )
    return {
        "tokens": n,
        "prefill_tokens": prefill,
        "decode_tokens": n - prefill,
        "sampled_rows": sampled,
        "bytes_by_op": dict(p.traffic),
        "flops_by_op": dict(p.flops),
        "ngram": ngram,
        "routing": {
            "source": "provided" if routes is not None else "synthetic_position_seed"
        },
        "_nodes": p.nodes,
    }


def graph_for(graph, members, work):
    ids = {}
    for node in work.pop("_nodes"):
        node["after"] = [ids[name] for name in node["after"]]
        ids[node["name"]] = graph.add(**node)
