"""Text-only DeepSeek 1017 shape/traffic model. Counts are logical, before hardware calibration."""

import hashlib
import json
import math
import random
import struct
import zlib
from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

from .metrics import integer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
CONFIG = (
    Path(__file__).resolve().parents[1] / "config" / "deepseek-v4.1-flash-1017.json"
)
MAP_DIGEST = "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"
# PCG64(10007 * layer), bounded odd multipliers from official compute_hash_multipliers.
_MULTIPLIERS = {
    1: (76632096046245, 4839876093313, 35959672319349, 73987337458391),
    14: (67716810739261, 51510806800915, 30921347202721, 82619226485591),
}
KV_ROW, INDEX_ROW, SWA_ROW, TABLE_ROW = 288, 68, 528, 264


@lru_cache(maxsize=1)
def text_config():
    return json.loads(CONFIG.read_text())["text_config"]


def _tp(tp):
    if type(tp) is not int or tp not in (4, 8):
        raise ValueError("DeepSeek 1017 supports TP4 or TP8")


@lru_cache(maxsize=1)
def layer_plan():
    """(compression, KV/index-key owner, selected-indices owner) for each backbone layer."""
    c = text_config()
    kv = idx = None
    result = []
    for layer in range(c["num_hidden_layers"]):
        if layer in c["kv_source_layer_ids"]:
            kv = layer
        if layer in c["index_source_layer_ids"]:
            idx = layer
        result.append((c["compress_ratios"][layer], kv, idx))
    return tuple(result)


def state_bytes(lengths, tp):
    """Populated packed KV rows and uncompressed partial groups on ONE TP rank."""
    _tp(tp)
    c = text_config()
    lengths = [integer(n, "context length") for n in lengths]
    if any(n > c["max_position_embeddings"] for n in lengths):
        raise ValueError("context exceeds checkpoint maximum")
    ratios = [c["compress_ratios"][l] for l in c["kv_source_layer_ids"]]
    completed = sum(n // ratio for n in lengths for ratio in ratios)
    partial = sum(n % ratio for n in lengths for ratio in ratios)
    parts = {
        "swa": sum(min(n, c["sliding_window"]) for n in lengths)
        * len(layer_plan())
        * SWA_ROW,
        "compressed_kv": completed * KV_ROW,
        "index_keys": completed * INDEX_ROW,
        # KV and score FP32 for each token in an incomplete group.
        "compressor_tail": partial * 2 * c["head_dim"] * 4,
    }
    return dict(parts, total=sum(parts.values()))


@lru_cache(maxsize=1)
def _token_map():
    data = zlib.decompress(CONFIG.with_name("ds41-engram-token-map.u32.z").read_bytes())
    if hashlib.sha256(data).hexdigest() != MAP_DIGEST:
        raise ValueError("mismatched DeepSeek 1017 Engram token map")
    return struct.unpack(f"<{text_config()['vocab_size']}I", data)


@lru_cache(maxsize=1)
def _buckets():
    c = text_config()
    n_buckets = (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"]
    result = {}
    # First 48 distinct primes starting at bucket target. Upstream walks the same
    # sequence by restarting each group with a globally shared set of used primes.
    p = c["engram_vocab_size"] - 1
    for layer, total in zip(
        c["engram_layer_ids"], c["engram_num_embeddings"], strict=True
    ):
        sizes = []
        for _ in range(n_buckets):
            p += 1
            while any(p % d == 0 for d in range(2, math.isqrt(p) + 1)):
                p += 1
            sizes.append(p)
        if sum(sizes) != total:
            raise ValueError("checkpoint Engram table geometry mismatch")
        result[layer] = (tuple(sizes), tuple(accumulate(sizes, initial=0))[:-1], total)
    return result


def engram_bucket_layout(layer):
    """Return per-head prime moduli, global offsets, and total rows."""
    if layer not in _buckets():
        raise ValueError("unknown Engram layer")
    return _buckets()[layer]


def _ngram_rows(history, layer):
    token_map = _token_map()
    if any(type(t) is not int or not 0 <= t < len(token_map) for t in history):
        raise ValueError("Engram token out of range")
    products = [
        token_map[t] * m for t, m in zip(history, _MULTIPLIERS[layer], strict=True)
    ]
    rolling = products[0]
    primes, offsets, _ = _buckets()[layer]
    heads = text_config()["engram_n_heads"]
    rows = []
    for group, value in enumerate(products[1:]):
        rolling ^= value
        for i in range(group * heads, (group + 1) * heads):
            rows.append(rolling % primes[i] + offsets[i])
    return rows


def ngram_rows(tokens, position, layer):
    """Return checkpoint-global row addresses for one text token, one Engram layer."""
    if layer not in _MULTIPLIERS or not 0 <= position < len(tokens):
        raise ValueError("invalid Engram layer or token position")
    pad = text_config()["engram_pad_token_id"]
    return _ngram_rows(
        [tokens[position - i] if i <= position else pad for i in range(4)], layer
    )


class EngramCache:
    """Persistent LRU on each row-owning TP rank. Rows from different tables never alias."""

    def __init__(self, capacity_rows):
        self.capacity = integer(capacity_rows, "Engram cache rows")
        self.rows = defaultdict(OrderedDict)
        self.world = None

    def read(self, rank, key, tp):
        if self.world is not None and self.world != tp:
            raise ValueError("cannot reuse Engram cache across TP configurations")
        self.world = tp
        lru = self.rows[rank]
        hit = key in lru
        if self.capacity:
            lru[key] = None
            lru.move_to_end(key)
            if len(lru) > self.capacity:
                lru.popitem(last=False)
        return hit

    def resident_bytes(self, tp):
        return [len(self.rows.get(i, ())) * TABLE_ROW for i in range(tp)]


def router_topk(logits, correction_bias):
    """Text gate for captured raw logits. Ties use ascending expert ID for reproducibility."""
    c = text_config()
    n = c["n_routed_experts"]
    if (
        len(logits) != n
        or len(correction_bias) != n
        or not all(math.isfinite(x) for x in (*logits, *correction_bias))
    ):
        raise ValueError("expected 384 finite router logits and correction biases")
    scores = [math.sqrt(max(x, 0.0) + math.log1p(math.exp(-abs(x)))) for x in logits]
    ids = sorted(range(n), key=lambda i: -(scores[i] + correction_bias[i]))[
        : c["num_experts_per_tok"]
    ]
    denom = sum(scores[i] for i in ids) + 1e-20
    return ids, [scores[i] * c["routed_scaling_factor"] / denom for i in ids]


def _ledger(ledger, rid, pos, layer, count):
    try:
        ids = ledger[rid][str(pos)][str(layer)]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"missing ledger entry for {rid!r} position {pos} layer {layer}"
        ) from exc
    if (
        not isinstance(ids, list)
        or len(ids) != count
        or any(type(i) is not int for i in ids)
    ):
        raise ValueError(f"expected {count} integer IDs in ledger")
    return ids


def _expert_ids(routes, rid, pos, layer, seed):
    c = text_config()
    count, n = c["num_experts_per_tok"], c["n_routed_experts"]
    if routes is None:
        # Stable across scheduler choices and Python hash seed.
        return random.Random(f"{seed}/{rid}/{pos}/{layer}").sample(range(n), count)
    ids = _ledger(routes, rid, pos, layer, count)
    if len(set(ids)) != count or any(i < 0 or i >= n for i in ids):
        raise ValueError("invalid or duplicate routed expert")
    return ids


def engram_heads_per_rank(cfg, tp):
    """Number of whole hash buckets assigned to one rank at DP1."""
    _tp(tp)
    hashes = (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"]
    return (hashes + tp - 1) // tp


def _engram_read(
    engram, rid, pos, layer, history, tp, placement, cache, stats, rank_load, reads=None
):
    primes, offsets, _ = engram_bucket_layout(layer)
    if engram is None:
        rows = _ngram_rows(history, layer)
    else:
        local = _ledger(engram, rid, pos, layer, len(primes))
        if any(not 0 <= i < p for i, p in zip(local, primes, strict=True)):
            raise ValueError("Engram ID exceeds bucket bounds")
        rows = [o + i for o, i in zip(offsets, local, strict=True)]
    # vLLM 0.34 at DP1 gives each TP rank an equal number of whole hash buckets.
    heads_per_rank = engram_heads_per_rank(text_config(), tp)
    for head, row in enumerate(rows):
        rank = head // heads_per_rank
        if reads is not None:
            if head % heads_per_rank == 0:
                reads.append(
                    {
                        "request": rid,
                        "position": pos,
                        "rank": rank,
                        "row_ids": [],
                        "host_rows": [],
                    }
                )
            reads[-1]["row_ids"].append(row)
        stats["lookups"] += 1
        if placement == "device":
            stats["device_lookups"] += 1
        elif cache.read(rank, (layer, row), tp):
            stats["hits"] += 1
        else:
            stats["misses"] += 1
            rank_load[rank] += TABLE_ROW
            if reads is not None:
                reads[-1]["host_rows"].append(row)


def _history(prompt, output, pos, pad):
    result = []
    for prev in range(pos, pos - 4, -1):
        if prev < 0:
            result.append(pad)
        elif prev < len(prompt):
            result.append(prompt[prev])
        else:
            result.append(output[prev - len(prompt)])
    return result


def _member_shape(m, r, verify):
    start, q = integer(m["before"], "before"), integer(m["scheduled"], "scheduled", 1)
    prompt, output = len(r["prompt_ids"]), len(r["output_ids"])
    kind = "decode" if start >= prompt else "prefill"
    if (
        m.get("phase", kind) != kind
        or (kind == "prefill" and start + q > prompt)
        or (kind == "decode" and q != 1 and not verify)
    ):
        raise ValueError("mixed phases within one request or speculative decode")
    if start + q > min(text_config()["max_position_embeddings"], prompt + output - 1):
        raise ValueError("scheduled position exceeds workload")
    generated = m.get("generated", int(start + q >= prompt))
    allowed = (q,) if verify and kind == "decode" else (0, 1)
    if type(generated) not in (int, bool) or generated not in allowed:
        raise ValueError("sampling requires zero or one token")
    return start, q, kind, generated


def _attention_rows(stats, pos, layer, plan, tail_start, bounded, indexers):
    """Record causal projection and attention geometry. Return whether this query executes."""
    c = text_config()
    ratio, kv_owner, idx_owner = plan
    boundary = c["candidate_source_layer_id"]
    visible = pos + 1
    if layer == kv_owner:
        stats["compress_proj"] += 2 if ratio > 1 else 1
        if visible % ratio == 0:
            stats["owner_rows_written"] += 1
            if layer == boundary:
                stats["decoder_boundary_kv_rows"] += 1
    if layer >= boundary and pos < tail_start:
        if layer == boundary:
            stats["window_rows_written"] += 1
            stats["boundary_kv_only"] += 1
        return False
    stats["encoder_layer_tokens" if layer < boundary else "decoder_layer_tokens"] += 1
    stats["window_rows_written"] += 1
    # The boundary has SWA inputs for every token; higher decoder layers only have the suffix.
    window_context = visible if layer <= boundary else visible - tail_start
    stats["window_attention_rows"] += min(c["sliding_window"], window_context)
    if ratio:
        keys = visible // ratio
        stats["compressed_attention_rows"] += min(keys, c["index_topk"])
        if layer == idx_owner and keys:
            limit = c["candidate_block_size"] * c["candidate_topk_blocks"]
            # In the reference path scores are computed before candidate masking.
            stats["index_rows_scored"] += (
                min(keys, limit) if bounded and layer > boundary else keys
            )
            stats["indexer_queries"] += 1
            indexers.add(layer)
    return True


def _fp8_params(params):
    return params + (params + 1023) // 1024


def _matrices(c):
    h, d, heads = c["hidden_size"], c["head_dim"], c["num_attention_heads"]
    qr, out, groups = c["q_lora_rank"], c["o_lora_rank"], c["o_groups"]
    hc = c["hc_mult"]
    return {
        "replicated": h * (qr + d),
        "wo_a": heads * d * out,
        "sharded": qr * heads * d + heads * d * out + groups * out * h,
        "expert": 3 * h * c["moe_intermediate_size"],
        "engram": 24 * c["engram_head_dim"] * (hc + 1) * h,
        "mhc_projection": (hc + 2) * hc * hc * h,
    }


def _flops(s, c, tp, m):
    """Count one FMA as two operations across the TP group."""
    n = s["encoder_layer_tokens"] + s["decoder_layer_tokens"]
    h, d, ih, key = (
        c["hidden_size"],
        c["head_dim"],
        c["index_n_heads"],
        c["index_head_dim"],
    )
    hc = c["hc_mult"]
    return {
        "attention_projection": 2 * n * (m["sharded"] + tp * m["replicated"])
        + 2 * tp * s["boundary_kv_only"] * h * d,
        "attention": 4
        * c["num_attention_heads"]
        * d
        * (s["window_attention_rows"] + s["compressed_attention_rows"]),
        "csa2_compress": 2
        * tp
        * (s["compress_proj"] * h * d + s["owner_rows_written"] * d * key),
        "csa2_index": 2
        * ih
        * key
        * (s["indexer_queries"] * c["q_lora_rank"] + s["index_rows_scored"])
        + 2 * s["indexer_queries"] * h * ih,
        "router": 2 * n * tp * h * c["n_routed_experts"],
        "routed_moe": 2 * n * c["num_experts_per_tok"] * m["expert"],
        "shared_moe": 2 * n * m["expert"],
        "engram_projection": 2 * s["engram_tokens"] * m["engram"],
        "mhc": 4 * n * tp * (m["mhc_projection"] + h * (2 * hc + hc * hc)),
        "lm_head": 2 * s["samples"] * h * c["vocab_size"],
    }


def _traffic(s, c, m, tp, active, indexers, distinct, eng, rank_load, cache, src=None):
    n_layers = len(active)
    n = s["encoder_layer_tokens"] + s["decoder_layer_tokens"]
    h, d, ih, key = (
        c["hidden_size"],
        c["head_dim"],
        c["index_n_heads"],
        c["index_head_dim"],
    )
    eng_layers = len(active.intersection(_MULTIPLIERS))
    boundary = c["candidate_source_layer_id"]
    # The pure early CED chunk still fetches layer 20's SWA projection.
    extra_boundary = int(boundary not in active and s["boundary_kv_only"] > 0)
    # Whole group reads one copy of sharded weights; replicated matrices are charged per rank.
    if src is None:
        src = c["kv_source_layer_ids"]
    compressor = sum((8 if c["compress_ratios"][l] > 1 else 2) * h * d for l in src)
    ar_payload = 2 * n * h * 2 + s["tokens"] * h * 2 + s["index_rows_scored"] * 4
    # Eager BF16 head gather, WKV output gather, then FP32 vocabulary gather on sampled rows.
    ag_payload = (
        s["engram_tokens"] * (24 * c["engram_head_dim"] + (c["hc_mult"] + 1) * h) * 2
        + s["samples"] * c["vocab_size"] * 4
    )
    return {
        "routed_expert_weights": distinct * (m["expert"] // 2 + m["expert"] // 32),
        "shared_expert_weights": n_layers * _fp8_params(m["expert"]),
        "attention_weights": n_layers
        * (_fp8_params(m["sharded"] - m["wo_a"] + tp * m["replicated"]) + 2 * m["wo_a"])
        + extra_boundary * tp * _fp8_params(h * d),
        "router_weights": n_layers * tp * h * c["n_routed_experts"] * 2,
        "engram_projection_weights": eng_layers * _fp8_params(m["engram"]),
        "mhc_weights": n_layers * tp * 2 * m["mhc_projection"] * 4,
        "index_weights": len(indexers)
        * (_fp8_params(c["q_lora_rank"] * ih * key) + 2 * h * ih),
        "compressor_weights": tp * (compressor + len(src) * d * key * 2),
        "swa": (s["window_rows_written"] + s["window_attention_rows"]) * SWA_ROW * tp,
        "compressed_kv": (s["owner_rows_written"] + s["compressed_attention_rows"])
        * KV_ROW
        * tp,
        "index_keys": (s["owner_rows_written"] + s["index_rows_scored"])
        * INDEX_ROW
        * tp,
        "engram_host": sum(rank_load),
        "engram_device": TABLE_ROW * (eng["hits"] + eng["device_lookups"]),
        "engram_cache_fill": sum(rank_load) if cache.capacity else 0,
        "token_embedding": s["tokens"] * h * 2,
        "lm_head_weights": int(s["samples"] > 0) * h * c["vocab_size"] * 2,
        "tp_collective": (tp - 1) * (2 * ar_payload + ag_payload),
    }


def _layer_work(layer, phases, reads, distinct, indexers, c, m, tp, cache):
    stats = phases["prefill"] + phases["decode"]
    load = [0] * tp
    device_reads = 0
    for record in reads:
        host_reads = len(record["host_rows"])
        load[record["rank"]] += host_reads * TABLE_ROW
        device_reads += len(record["row_ids"]) - host_reads
    traffic = _traffic(
        stats,
        c,
        m,
        tp,
        {layer} if distinct else set(),
        {layer} & indexers,
        distinct,
        {"device_lookups": device_reads, "hits": 0},
        load,
        cache,
        src=[layer] if layer in c["kv_source_layer_ids"] else [],
    )
    return {
        "stats": stats,
        "flops_by_op": _flops(stats, c, tp, m),
        "bytes_by_op": traffic,
        "reads": reads,
    }


def step_work(
    members,
    tp,
    *,
    requests,
    routes=None,
    engram=None,
    placement="host",
    prefill_policy="reference",
    cache=None,
    seed=0,
    verify=False,
    layer_detail=False,
):
    """Price one batch. FLOPs/traffic cover the node. Populated state is per rank.

    External addresses are bucket-local; external experts are global IDs. Each
    ledger is keyed by request -> absolute decimal token position -> decimal layer.
    """
    _tp(tp)
    integer(seed, "route seed")
    if (
        not members
        or placement not in ("host", "device")
        or prefill_policy not in ("reference", "ced_bounded")
    ):
        raise ValueError(
            "expected a nonempty batch with supported prefill and Engram policies"
        )
    cache = EngramCache(0) if cache is None else cache
    c = text_config()
    bounded = prefill_policy == "ced_bounded"
    stats = {"prefill": Counter(), "decode": Counter()}
    eng = {"lookups": 0, "misses": 0, "hits": 0, "device_lookups": 0}
    rank_load = [0] * tp
    counts = [Counter() for _ in layer_plan()]
    layers = (
        [{"prefill": Counter(), "decode": Counter()} for _ in counts]
        if layer_detail
        else None
    )
    reads = defaultdict(list) if layer_detail else None
    seen, indexers = set(), set()
    for member in members:
        rid = member["id"]
        if rid in seen or rid not in requests:
            raise ValueError("invalid or duplicate batch request ID")
        seen.add(rid)
        r = requests[rid]
        start, q, kind, sampled = _member_shape(member, r, verify)
        s = stats[kind]
        s["tokens"] += q
        s["samples"] += sampled
        prompt, output = r["prompt_ids"], r["output_ids"]
        tail = max(0, len(prompt) - c["sliding_window"]) if bounded else 0
        for pos in range(start, start + q):
            history = _history(prompt, output, pos, c["engram_pad_token_id"])
            for layer, plan in enumerate(layer_plan()):
                target = layers[layer][kind] if layer_detail else s
                if not _attention_rows(
                    target, pos, layer, plan, tail, bounded, indexers
                ):
                    continue
                counts[layer].update(_expert_ids(routes, rid, pos, layer, seed))
                if layer in _MULTIPLIERS:
                    _engram_read(
                        engram,
                        rid,
                        pos,
                        layer,
                        history,
                        tp,
                        placement,
                        cache,
                        eng,
                        rank_load,
                        reads[layer] if layer_detail else None,
                    )
                    target["engram_tokens"] += 1
    if layer_detail:
        for by_phase in layers:
            for phase, layer_stats in by_phase.items():
                stats[phase].update(layer_stats)
    active = {i for i, hist in enumerate(counts) if hist}
    distinct = sum(len(hist) for hist in counts)
    total = stats["prefill"] + stats["decode"]
    m = _matrices(c)
    per_phase = {p: _flops(s, c, tp, m) for p, s in stats.items()}
    flops = _flops(total, c, tp, m)
    traffic = _traffic(
        total, c, m, tp, active, indexers, distinct, eng, rank_load, cache
    )
    phase = {
        key: total[key]
        for key in (
            "encoder_layer_tokens",
            "decoder_layer_tokens",
            "decoder_boundary_kv_rows",
        )
    }
    phase.update({f"{p}_tokens": s["tokens"] for p, s in stats.items()})
    result = {
        "flops_by_op": flops,
        "flops_by_phase": per_phase,
        "bytes_by_op": traffic,
        "phase": phase,
        "csa2": {
            key: total[key]
            for key in (
                "owner_rows_written",
                "index_rows_scored",
                "compressed_attention_rows",
                "window_attention_rows",
                "indexer_queries",
                "window_rows_written",
            )
        },
        "routing": {
            "source": "provided_expert_ids"
            if routes is not None
            else "synthetic_deterministic",
            "expert_assignments": sum(sum(hist.values()) for hist in counts),
            "distinct_layer_experts": distinct,
            "distinct_experts_by_layer": [len(hist) for hist in counts],
            "peak_tokens_one_expert": max(
                max(hist.values(), default=0) for hist in counts
            ),
        },
        "engram": dict(
            eng,
            source="provided_row_ids"
            if engram is not None
            else "checkpoint_token_hash",
            host_bytes_by_rank=rank_load,
            resident_bytes_by_rank=cache.resident_bytes(tp),
        ),
    }
    if layer_detail:
        result["_layers"] = [
            _layer_work(i, phases, reads[i], len(counts[i]), indexers, c, m, tp, cache)
            for i, phases in enumerate(layers)
        ]
    return result
