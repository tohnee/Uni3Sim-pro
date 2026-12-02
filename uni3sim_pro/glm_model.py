"""Logical work and state of zai-org/GLM-5.3-Flash, text only, TP4/8, EP1.

One query is a real (un-padded) token. Traffic is an analytical estimate, not a
CUDA counter. The Hopper scenario uses BF16 latent KV and conv state, FP32
KDA recurrence, and BF16 logical index keys. The sparse index state counts
one vector per complete pool plus unpooled keys and gates for its open tail.
Alignment, quantization scales, fused implementation overhead, mHC, norms and
workspace are outside the estimate. All-rank traffic assumes rank-replicated
MLA latent/cache and index, sharded KDA heads and TP-sharded expert matrices.
"""

import hashlib
import json
import random
from collections import Counter
from functools import lru_cache
from math import exp, isfinite, sqrt
from pathlib import Path

from .metrics import integer

MODEL = "zai-org/GLM-5.3-Flash"
REVISION = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
CONFIG = Path(__file__).resolve().parents[1] / "config/glm-5.3-flash.json"
CONFIG_SHA256 = "bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f"


@lru_cache(maxsize=1)
def text_config():
    """Read the text subconfiguration of the pinned, offline HF artifact."""
    raw = CONFIG.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("GLM configuration checksum differs from the pinned revision")
    return json.loads(raw)["text_config"]


def _tp(tp):
    if type(tp) is not int or tp not in (4, 8):
        raise ValueError("GLM scenario supports TP4 or TP8")


def state_bytes(lengths, tp):
    """Logical live bytes on ONE rank for resident requests, prior to paging."""
    _tp(tp)
    c = text_config()
    lengths = [integer(n, "length") for n in lengths]
    if any(n > c["max_position_embeddings"] for n in lengths):
        raise ValueError("context length exceeds model limit")
    active = sum(n > 0 for n in lengths)
    kda = c["linear_attn_config"]
    k_layers, m_layers = len(kda["kda_layers"]), len(kda["full_attn_layers"])
    rank_heads = kda["num_heads"] // tp
    d, pool = kda["head_dim"], c["index_kpool"]
    index_rows = sum(n // pool + 2 * (n % pool) for n in lengths)
    state = {
        "kda_recurrent": active * k_layers * rank_heads * d * d * 4,
        "kda_convolution": active
        * k_layers
        * rank_heads
        * 3
        * d
        * (kda["short_conv_kernel_size"] - 1)
        * 2,
        "mla_latent": sum(lengths)
        * m_layers
        * (c["kv_lora_rank"] + c["qk_rope_head_dim"])
        * 2,
        "sparse_index": index_rows * m_layers * c["index_head_dim"] * 2,
    }
    return dict(state, total=sum(state.values()))


def kda_reference(state, query, key, value, log_decay, beta):
    """Single head delta-rule recurrence. Inputs Q/K are already L2-normalized."""
    d, dv = len(key), len(value)
    if (
        not d
        or not dv
        or len(query) != d
        or len(log_decay) != d
        or len(state) != d
        or any(len(r) != dv for r in state)
    ):
        raise ValueError("inconsistent KDA state and vector geometry")
    decayed = [
        [s * exp(g) for s in row] for row, g in zip(state, log_decay, strict=True)
    ]
    error = [
        beta * (v - sum(k * row[j] for k, row in zip(key, decayed, strict=True)))
        for j, v in enumerate(value)
    ]
    updated = [
        [s + k * e for s, e in zip(row, error, strict=True)]
        for row, k in zip(decayed, key, strict=True)
    ]
    out = [
        sum(q * row[j] for q, row in zip(query, updated, strict=True)) / sqrt(d)
        for j in range(dv)
    ]
    return updated, out


def sparse_indices(scores, *, visible, pool, topk):
    """Select complete pools with largest scores plus causal tokens in the open tail."""
    integer(visible, "visible")
    integer(pool, "pool", 1)
    integer(topk, "topk", 1)
    complete, tail = divmod(visible, pool)
    if topk % pool or len(scores) != complete or not all(isfinite(s) for s in scores):
        raise ValueError("invalid pooled index scores or top-k")
    winners = sorted(range(complete), key=lambda i: (-scores[i], i))[: topk // pool]
    selected = [p * pool + offset for p in sorted(winners) for offset in range(pool)]
    return selected + list(range(visible - tail, visible))


def sparse_value_reference(logits, values, indices):
    """Tiny eager reference for softmax-weighted values over selected rows."""
    if not indices or len(logits) != len(values) or len(set(indices)) != len(indices):
        raise ValueError("inconsistent sparse attention rows")
    if any(type(i) is not int or not 0 <= i < len(logits) for i in indices):
        raise ValueError("sparse row out of range")
    maximum = max(logits[i] for i in indices)
    weights = [exp(logits[i] - maximum) for i in indices]
    columns = zip(*(values[i] for i in indices), strict=True)
    return [
        sum(w * v for w, v in zip(weights, col, strict=True)) / sum(weights)
        for col in columns
    ]


def router_topk(logits, correction_bias, k=8, *, scale=2.5):
    """Group=1, sigmoid/noaux_tc; selection uses bias, mixture uses unadjusted scores."""
    if (
        len(logits) != len(correction_bias)
        or type(k) is not int
        or not 0 < k <= len(logits)
    ):
        raise ValueError("invalid GLM router inputs")
    if not all(isfinite(v) for row in (logits, correction_bias) for v in row):
        raise ValueError("nonfinite router input")

    def sigmoid(x):
        if x >= 0:
            return 1 / (1 + exp(-x))
        t = exp(x)
        return t / (1 + t)

    scores = [sigmoid(x) for x in logits]
    ids = sorted(
        range(len(scores)), key=lambda i: (-(scores[i] + correction_bias[i]), i)
    )[:k]
    norm = max(sum(scores[i] for i in ids), 1e-20)
    return ids, [scale * scores[i] / norm for i in ids]


def validate_experts(ids, n, k):
    if (
        not isinstance(ids, (tuple, list))
        or len(ids) != k
        or any(type(i) is not int or not 0 <= i < n for i in ids)
        or len(set(ids)) != k
    ):
        raise ValueError("invalid routed top-k IDs")


def _routes(members, layers, c, routes, seed):
    """Use absolute request positions so changing batch boundaries never changes assignments."""
    n, k = c["n_routed_experts"], c["num_experts_per_tok"]
    layer_hist = {layer: Counter() for layer in layers}
    for request in members:
        rid, before = request["id"], request["before"]
        for pos in range(before, before + request["scheduled"]):
            if routes is None:
                # Stable digest avoids randomized Python hashes and a separate RNG per layer.
                key = json.dumps(
                    [seed, rid, pos], ensure_ascii=False, separators=(",", ":")
                ).encode()
                rng = random.Random(hashlib.sha256(key).digest())
            for layer in layers:
                if routes is None:
                    ids = rng.sample(range(n), k)
                else:
                    try:
                        ids = routes[rid][str(pos)][str(layer)]
                    except (KeyError, TypeError) as exc:
                        raise ValueError(
                            f"missing routing for {rid}, token {pos}, layer {layer}"
                        ) from exc
                    validate_experts(ids, n, k)
                layer_hist[layer].update(ids)
    histogram = Counter()
    for counts in layer_hist.values():
        histogram.update(counts)
    return {
        "source": "synthetic_uniform" if routes is None else "provided",
        "expert_parallel": 1,
        "expert_assignments": sum(histogram.values()),
        "distinct_layer_experts": sum(len(counts) for counts in layer_hist.values()),
        "peak_tokens_one_expert": max(
            max(counts.values()) for counts in layer_hist.values()
        ),
        "assignments_by_expert": {str(i): v for i, v in sorted(histogram.items())},
    }


def step_work(members, tp, *, routes=None, seed=0):
    """Estimate one text-only batch. Output counts cover all ranks; state is per rank.

    members: dictionaries with id, before, scheduled, and optional generated (0 or 1).
    routes: request -> decimal absolute token position -> decimal layer -> top-8 IDs.
    Omitted routes model uniform top-k without replacement. No EP dispatch traffic.
    """
    _tp(tp)
    c = text_config()
    integer(seed, "seed")
    if not members:
        raise ValueError("empty GLM batch")
    ids = set()
    lengths, sampled = [], 0
    tokens = scored_pools = selected = 0
    pool, topk = c["index_kpool"], c["index_topk"]
    for r in members:
        rid = r["id"]
        if not isinstance(rid, str) or not rid or rid in ids:
            raise ValueError("invalid batch request ID")
        ids.add(rid)
        before, q = (
            integer(r["before"], "before"),
            integer(r["scheduled"], "scheduled", 1),
        )
        if before + q > c["max_position_embeddings"]:
            raise ValueError("context length exceeds model limit")
        generated = r.get("generated", 1)
        if type(generated) not in (int, bool) or generated not in (0, 1):
            raise ValueError("GLM text path requires speculation disabled")
        sampled += generated
        tokens += q
        lengths.append(before + q)
        for visible in range(before + 1, before + q + 1):
            full, tail = divmod(visible, pool)
            scored_pools += full
            selected += min(topk, pool * full) + tail
    state = state_bytes(lengths, tp)
    previous = state_bytes([r["before"] for r in members], tp)
    kda = c["linear_attn_config"]
    kl, ml = len(kda["kda_layers"]), len(kda["full_attn_layers"])
    moe_layers = [i for i, kind in enumerate(c["mlp_layer_types"]) if kind == "sparse"]
    routing = _routes(members, moe_layers, c, routes, seed)
    h, heads = c["hidden_size"], c["num_attention_heads"]
    d, kh = kda["head_dim"], kda["num_heads"]
    dh = d * kh
    qr, latent = c["q_lora_rank"], c["kv_lora_rank"]
    qk, vd = c["qk_head_dim"], c["v_head_dim"]
    index_heads, index_d = c["index_n_heads"], c["index_head_dim"]
    # Dense projection parameter counts per layer. Both low-rank KDA gates have rank d.
    kda_proj = 4 * h * dh + h * kh + 2 * (h * d + d * dh)
    mla_base = h * (qr + latent) + qr * heads * qk + heads * vd * h
    mla_b = latent * heads * (qk + vd)
    index_proj = qr * index_heads * index_d + 2 * h * index_d + h * index_heads
    expert = 3 * h * c["moe_intermediate_size"]
    dense = 3 * h * c["intermediate_size"] * (len(c["layer_types"]) - len(moe_layers))
    shared = expert * len(moe_layers) * c["n_shared_experts"]
    router = h * c["n_routed_experts"] * len(moe_layers)
    lm = h * c["vocab_size"]
    # Logical absorbed MLA reads one latent per selected token. Router and index
    # replicated on TP ranks. Count fused multiply-add as two FLOPs.
    flops = {
        "kda_projection": 2 * tokens * kl * kda_proj,
        "kda_recurrence": tokens
        * kl
        * kh
        * (7 * d * d + 2 * d + 6 * d * kda["short_conv_kernel_size"]),
        "mla_projection": 2 * tokens * ml * (mla_base + mla_b),
        "mla_indexer": 2
        * ml
        * tp
        * (tokens * index_proj + scored_pools * index_heads * index_d),
        "mla_attention": 4 * selected * ml * heads * latent,
        "dense_ffn": 2 * tokens * dense,
        "moe_router": 2 * tokens * router * tp,
        "moe_routed": 2 * expert * routing["expert_assignments"],
        "moe_shared": 2 * tokens * shared,
        "lm_head": 2 * sampled * lm,
    }
    # Read each active expert matrix once per layer/batch. KDA projections,
    # indexer, kv_b and LM head are excluded from the official FP8 conversion.
    weights = (
        2 * kl * kda_proj
        + ml * (mla_base + 2 * mla_b + 2 * index_proj * tp)
        + dense
        + 4 * router * tp
        + expert * routing["distinct_layer_experts"]
        + shared
        + (2 * lm if sampled else 0)
    )
    kda_io = sum(
        s[k] for s in (previous, state) for k in ("kda_recurrent", "kda_convolution")
    )
    traffic = {
        "weight": weights,
        "kda_state": kda_io * tp,
        "mla_cache": (tokens + selected) * ml * latent * 2 * tp,
        "mla_index": (tokens + scored_pools) * ml * index_d * 2 * tp,
        # Two hidden-state ring reductions/layer, full logits all-gather for sampled rows.
        "tp_collective": (
            2 * (tp - 1) * 2 * len(c["layer_types"]) * tokens * h * 2
            + (tp - 1) * sampled * c["vocab_size"] * 2
        ),
    }
    return {
        "flops_by_op": flops,
        "bytes_by_op": traffic,
        "routing": routing,
        "state": state,
    }
