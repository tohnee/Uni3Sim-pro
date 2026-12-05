"""DeepSeek-V4.1-Flash-1017 offline launch matrix and isolated operator probes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.measure_collectives import save_new

from .ds41_model import MODEL, REVISION, engram_heads_per_rank, text_config
from .glm_probe import distributed, hardware
from .sxm_sku import CATALOG

ROOT = Path(__file__).resolve().parents[1]
SHARDS = ROOT / "config/ds41-1017-shards.json"
OPS = (
    "csa2_publish_owner_rows",
    "csa2_lower_source_index",
    "csa2_source_index",
    "csa2_candidate_reindex",
    "csa2_reuse_attention",
    "engram_host_lookup",
    "engram_device_lookup",
    "moe_router",
    "expert_mlp_shard",
    "tp_all_reduce",
)


def plan(a):
    k = getattr(a, "dspark_k", 0)
    if not 0 <= k <= text_config()["dspark_block_size"]:
        raise ValueError("DSpark width exceeds the 1017 checkpoint")
    h100 = a.target == "h100-sxm-80gb"
    placement = a.engram_placement
    if placement == "auto":
        placement = "host" if h100 or a.tp == 4 else "device"
    if (h100 and a.tp == 4) or (placement == "device" and (h100 or a.tp == 4)):
        status = "unsupported"
    else:
        status = "published_recipe" if h100 else "experimental"
    path = os.getenv("DS41_MODEL_DIR", f"/models/{MODEL}/snapshots/{REVISION}")
    cmd = [
        os.environ.get("DS41_PYTHON", sys.executable),
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        path,
        "--served-model-name",
        MODEL,
        "--tensor-parallel-size",
        str(a.tp),
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--language-model-only",
        "--tokenizer-mode",
        "deepseek_v41",
        "--engram-config",
        json.dumps({"cpu_offload": placement == "host"}),
        "--enforce-eager",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--no-swa-bounded-replay",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--max-model-len",
        str(a.max_len),
        "--max-num-batched-tokens",
        str(a.budget),
        "--max-num-seqs",
        str(a.max_seqs),
        "--gpu-memory-utilization",
        "0.92",
    ]
    if k:
        cmd += [
            "--speculative-config",
            json.dumps(
                {
                    "method": "dspark",
                    "num_speculative_tokens": k,
                    "draft_sample_method": "probabilistic",
                    "rejection_sample_method": "block",
                    "enable_adaptive_verification": False,
                }
            ),
        ]
    if os.environ.get("UNI3SIM_DS41_JOURNAL"):
        observer = (
            "uni3sim_pro.dspark_scheduler.DSparkTraceScheduler"
            if k
            else "uni3sim_pro.ds41_scheduler.DS41TraceScheduler"
        )
        if os.environ.get("UNI3SIM_PHASECAL") == "1":
            if a.tp != 8 or placement != "host":
                raise ValueError(
                    "paired phase calibration requires host Engram and TP8"
                )
            observer = (
                "uni3sim_pro.phasecal_scheduler.TimedDSparkScheduler"
                if k
                else "uni3sim_pro.phasecal_scheduler.TimedTargetScheduler"
            )
            cmd += ["--worker-cls", "uni3sim_pro.phasecal_worker.PhaseWorker"]
        cmd += ["--scheduler-cls", observer]
    from .rank_launch import configure_hooks

    if getattr(a, "disable_custom_all_reduce", False):
        cmd += ["--disable-custom-all-reduce"]
    rank_capture = configure_hooks(cmd, "ds41", a.tp)
    return {
        "rank_capture": rank_capture,
        "source_kind": "launch_plan",
        "model": MODEL,
        "revision": REVISION,
        "target": a.target,
        "world_size": a.tp,
        "prefill_policy": "reference",
        "gpu_model_runner": "vllm.v1.worker.gpu.model_runner.GPUModelRunner",
        "speculative_decoding": bool(k),
        **({"dspark_k": k} if k else {}),
        "nominal_total_GB": a.tp * CATALOG[a.target]["nominal_gb"],
        "published_recipe_GB": 614,
        "engram_placement": placement,
        "full_model_status": status,
        "hardware_run_performed": False,
        "microbenchmarks": list(OPS) + (list(DRAFT_OPS) if k else []),
        "serve_argv": cmd,
        "serve_env": {
            "VLLM_USE_RUST_FRONTEND": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    }


def verify_shards(path, names, expected):
    if names != set(expected):
        raise ValueError("checkpoint shard list disagrees with pinned 1017")
    for name, spec in expected.items():
        file = path / name
        if not file.is_file() or file.stat().st_size != spec["size"]:
            raise ValueError(f"incomplete checkpoint shard {name}")
        # Hugging Face's immutable blob cache stores LFS objects under their SHA-256.
        if (
            file.is_symlink()
            and file.resolve().parent.name == "blobs"
            and file.resolve().name == spec["sha256"]
        ):
            continue
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
                raise ValueError(f"wrong 1017 shard digest: {name}")


def validate_snapshot(path):
    lock = json.loads(SHARDS.read_text())
    if path.parent.name == "snapshots" and path.name != REVISION:
        raise ValueError("wrong Hugging Face revision")
    for name, oid in lock["git_objects"].items():
        data = (path / name).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
            raise ValueError(f"wrong 1017 checkpoint metadata: {name}")
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    verify_shards(path, set(index.values()), lock["shards"])


def routing(logits, bias, top, scale):
    import torch.nn.functional as F

    scores = F.softplus(logits.float()).sqrt()
    ids = (scores + bias).topk(top, dim=-1).indices
    weights = scores.gather(-1, ids)
    return ids, weights / weights.sum(-1, keepdim=True).clamp_min(1e-20) * scale


def candidate_mask(scores, block, count, lengths=None):
    import torch
    import torch.nn.functional as F

    width = scores.shape[-1]
    blocks = (
        F.pad(scores, (0, -width % block), value=-torch.inf)
        .unflatten(-1, (-1, block))
        .amax(-1)
    )
    last = (width - 1) // block if lengths is None else (lengths - 1) // block
    blocks = blocks.masked_fill(
        torch.arange(blocks.shape[-1], device=scores.device) == last, torch.inf
    )
    values, ids = blocks.topk(min(count, blocks.shape[-1]), dim=-1)
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(
        -1, ids, values > -torch.inf
    )
    return keep.repeat_interleave(block, dim=-1)[..., :width]


def select(scores, top, candidates=None):
    import torch

    if candidates is not None:
        scores = scores.masked_fill(~candidates, -torch.inf)
    values, ids = scores.topk(min(scores.shape[-1], top), dim=-1, sorted=False)
    return ids.masked_fill(~values.isfinite(), -1).sort(dim=-1).values


def sparse(query, cache, ids):
    import torch

    # query [B, ..., heads, D], ids [B, ..., K], cache [B, positions, D].
    b = torch.arange(cache.shape[0], device=cache.device).reshape(
        (-1,) + (1,) * (ids.ndim - 1)
    )
    gathered = cache[b, ids.clamp_min(0)]
    scores = query @ gathered.transpose(-1, -2)
    probs = (
        (scores.float() * query.shape[-1] ** -0.5)
        .masked_fill(ids.unsqueeze(-2) < 0, -torch.inf)
        .softmax(-1)
    )
    return probs.to(query.dtype) @ gathered


DRAFT_OPS = (
    "dspark_context_projection",
    "dspark_context_wkv",
    "dspark_markov_replicated",
    "dspark_draft_router",
    "dspark_verify_greedy",
    "dspark_overwrite_suffix",
)


def greedy_prefix_lengths(proposed, target):
    return proposed.eq(target).int().cumprod(dim=-1).sum(-1)


def write_next_kv(pages, accepted, values):
    """Row zero contains the pending anchor, then come the accepted draft rows."""
    import torch

    row = torch.arange(len(accepted), device=pages.device)
    index = accepted + 1
    pages[row, index] = values
    return pages[row, index].unsqueeze(1)


def draft_fragments(torch, a, cfg, cpu):
    """Isolate dense, routing, verifier and KV rewrite fragments, with resident buffers."""
    device = "cpu" if cpu else "cuda"
    dtype = torch.float32 if cpu else torch.bfloat16
    hidden = 64 if cpu else cfg["hidden_size"]
    kv_dim = 16 if cpu else cfg["head_dim"]
    vocab = 1024 if cpu else cfg["vocab_size"]
    taps, rank = cfg["dspark_target_layer_ids"], cfg["dspark_markov_rank"]
    stages = cfg["num_nextn_predict_layers"]
    b, k = a.rows, a.dspark_k
    # These four draft operators have replicated weights in vLLM 0.34.0.
    generator = torch.Generator(device=device).manual_seed(1017)

    def rand(*dims):
        return torch.randn(dims, device=device, dtype=dtype, generator=generator)

    tap_inputs, proj = (
        rand(b, len(taps) * hidden),
        rand(len(taps) * hidden, hidden),
    )
    kv_inputs, kv_weight = rand(b, hidden), rand(hidden, stages * kv_dim)
    markov_ids = torch.arange(b * k, device=device).reshape(b, k) % vocab
    embedding, markov = rand(vocab, rank), rand(rank, vocab)
    draft_inputs, gate = (
        rand(b, k, hidden).float(),
        rand(hidden, cfg["dspark_n_routed_experts"]).float(),
    )
    bias = rand(cfg["dspark_n_routed_experts"]).float()
    proposed = torch.arange(k, device=device).expand(b, -1)
    row = torch.arange(b, device=device)
    end = row % (k + 1)
    truth = torch.where(proposed < end[:, None], proposed, proposed + 1)
    # At the first unretained position overwrite with KV from the next round.
    # This checks and times an indexed local write, not physical allocator release.
    pages, new_kv = (
        rand(b, k + 2, kv_dim),
        torch.zeros(b, kv_dim, dtype=dtype, device=device),
    )

    ops = {
        "dspark_context_projection": lambda: tap_inputs @ proj,
        "dspark_context_wkv": lambda: (kv_inputs @ kv_weight).view(b, stages, kv_dim),
        "dspark_markov_replicated": lambda: torch.stack(
            [embedding[markov_ids[:, i]] @ markov for i in range(k)], dim=1
        ),
        "dspark_draft_router": lambda: routing(
            draft_inputs @ gate,
            bias,
            cfg["dspark_num_experts_per_tok"],
            cfg["routed_scaling_factor"],
        )[1],
        "dspark_verify_greedy": lambda: greedy_prefix_lengths(proposed, truth),
        "dspark_overwrite_suffix": lambda: write_next_kv(pages, end, new_kv),
    }
    dims = {
        "tap_layers": taps,
        "markov_rank": rank,
        "markov_vocab_per_rank": vocab,
        "main_proj_shape_per_rank": list(proj.shape),
        "context_wkv_shape_per_rank": list(kv_weight.shape),
        "draft_router_shape_per_rank": list(gate.shape),
        "context_and_markov_dtype": str(dtype),
        "router_dtype": str(gate.dtype),
        "hidden": hidden,
        "kv_dim": kv_dim,
        "width": k,
    }
    return ops, dims


def functions(torch, dist, a, cfg, cpu):
    from itertools import cycle

    import torch.nn.functional as F

    device = torch.device("cpu" if cpu else "cuda")
    dtype = torch.float32 if cpu else torch.bfloat16
    k = getattr(a, "dspark_k", 0)
    b, q = a.rows, a.queries if a.phase == "prefill" else 1 + k
    n = a.context
    lower_n = n // 2
    # CPU validation keeps real head counts and shortlist semantics with narrower matrices.
    idx_dim, dim = (8, 16) if cpu else (cfg["index_head_dim"], cfg["head_dim"])
    hidden, width = (
        (64, 32) if cpu else (cfg["hidden_size"], cfg["moe_intermediate_size"] // a.tp)
    )
    idx_heads, heads = cfg["index_n_heads"] // a.tp, cfg["num_attention_heads"] // a.tp

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=dtype)

    keys = rand(b, n, idx_dim)
    cache = rand(b, n, dim)
    lower_keys = rand(b, lower_n, idx_dim)
    lower_cache = rand(b, lower_n, dim)
    # These stand in for replicated per-request cache contents across TP ranks.
    dist.broadcast(keys, 0)
    dist.broadcast(cache, 0)
    dist.broadcast(lower_keys, 0)
    dist.broadcast(lower_cache, 0)
    lower_new = lower_n - (n - q) // 2
    upper_kv_rows, upper_index_rows = rand(b, q, dim), rand(b, q, idx_dim)
    lower_kv_rows, lower_index_rows = (
        rand(b, lower_new, dim),
        rand(b, lower_new, idx_dim),
    )
    for rows_to_write in (
        upper_kv_rows,
        upper_index_rows,
        lower_kv_rows,
        lower_index_rows,
    ):
        if rows_to_write.numel():
            dist.broadcast(rows_to_write, 0)

    def publish():
        cache[:, n - q :].copy_(upper_kv_rows)
        keys[:, n - q :].copy_(upper_index_rows)
        lower_cache[:, lower_n - lower_new :].copy_(lower_kv_rows)
        lower_keys[:, lower_n - lower_new :].copy_(lower_index_rows)
        return cache[:, n - q :]

    publish()
    x1, x2, weights = (
        rand(b, q, idx_heads, idx_dim),
        rand(b, q, idx_heads, idx_dim),
        rand(b, q, idx_heads),
    )
    query = rand(b, q, heads, dim)
    lengths = torch.arange(n - q + 1, n + 1, device=device).view(1, q, 1)
    upper_mask = torch.arange(n, device=device) >= lengths
    lower_mask = torch.arange(lower_n, device=device) >= (lengths // 2)

    def score(x, shared_keys, unreachable):
        part = (
            torch.einsum("bqhd,bnd->bqhn", x, shared_keys).relu()
            * weights.unsqueeze(-1)
        ).sum(-2)
        dist.all_reduce(part)
        return part.masked_fill(unreachable, -torch.inf)

    def source():
        scores = score(x1, keys, upper_mask)
        return select(scores, cfg["index_topk"]), candidate_mask(
            scores, cfg["candidate_block_size"], cfg["candidate_topk_blocks"], lengths
        )

    _, candidates = source()

    def reindex():
        return select(score(x2, keys, upper_mask), cfg["index_topk"], candidates)

    published = reindex()

    rows = min(a.table_rows, 256) if cpu else a.table_rows
    cols = cfg["engram_head_dim"]
    row_bytes = cols + cols // 32
    host = torch.randint(
        0, 256, (rows, row_bytes), dtype=torch.uint8, pin_memory=not cpu
    )
    device_table = host.to(device, copy=True)
    if cpu:
        uva = host
    else:
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        uva = get_accelerator_view_from_cpu_tensor(host)
        if not host.is_pinned() or not uva.is_cuda:
            raise ValueError("host lookup requires pinned, GPU-addressable rows")
    owned_heads = engram_heads_per_rank(cfg, a.tp)
    lookup_rows = b * q * owned_heads
    domain = min(rows, owned_heads) if a.lookup_pattern == "hot" else rows
    ids = [
        torch.randint(domain, (lookup_rows,), device=device)
        for _ in range(1 if cpu else a.warmup + a.repeats)
    ]
    host_ids, device_ids = cycle(ids), cycle(ids)
    if not torch.equal(
        uva.index_select(0, ids[0]), device_table.index_select(0, ids[0])
    ):
        raise ValueError("host and device Engram lookup mismatch")

    def host_lookup():
        # Keep the pinned allocation alive until its CUDA alias is no longer used.
        return uva.index_select(0, next(host_ids)).view(-1, host.shape[-1])

    tokens = b * q
    x = rand(tokens, hidden)
    gate = rand(hidden, cfg["n_routed_experts"]).float()
    bias = rand(cfg["n_routed_experts"]).float()
    w_gate, w_up, w_down = rand(hidden, width), rand(hidden, width), rand(width, hidden)
    limit = cfg["swiglu_limit"]

    def expert():
        return (
            F.silu((x @ w_gate).clamp(max=limit)) * (x @ w_up).clamp(-limit, limit)
        ) @ w_down

    collective = torch.empty_like(x)

    def reduce():
        dist.all_reduce(collective)
        return collective

    ops = {
        "csa2_publish_owner_rows": publish,
        "csa2_lower_source_index": lambda: select(
            score(x1, lower_keys, lower_mask), cfg["index_topk"]
        ),
        "csa2_source_index": lambda: source()[0],
        "csa2_candidate_reindex": reindex,
        "csa2_reuse_attention": lambda: sparse(query, cache, published),
        "engram_host_lookup": host_lookup,
        "engram_device_lookup": lambda: device_table.index_select(0, next(device_ids)),
        "moe_router": lambda: routing(
            x.float() @ gate,
            bias,
            cfg["num_experts_per_tok"],
            cfg["routed_scaling_factor"],
        )[1],
        "expert_mlp_shard": expert,
        "tp_all_reduce": reduce,
    }
    dims = {
        "phase": a.phase,
        "input_rows": b,
        "queries_per_row": q,
        "end_context": a.context,
        "upper_owner_positions": n,
        "lower_owner_positions": lower_n,
        "lower_published_per_row": lower_new,
        "index_heads_per_rank": idx_heads,
        "heads_per_rank": heads,
        "index_head_dim": idx_dim,
        "head_dim": dim,
        "expert_inner_per_rank": width,
        "hidden": hidden,
        "engram_local_rows": rows,
        "engram_row_bytes": row_bytes,
        "engram_owned_lookups_per_rank": lookup_rows,
        "lookup_pattern": a.lookup_pattern,
        "engram_host_access": "cpu_tensor" if cpu else "pinned_UVA",
        "dtype": str(dtype),
        "warmup": 0 if cpu else a.warmup,
        "samples": 1 if cpu else a.repeats,
    }
    if k:
        extra, dims["dspark"] = draft_fragments(torch, a, cfg, cpu)
        ops.update(extra)
    return ops, dims, collective


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "micro", "cpu", "serve"))
    parser.add_argument("--target", choices=tuple(CATALOG), required=True)
    parser.add_argument("--tp", type=int, choices=(4, 8), required=True)
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--engram-placement", choices=("auto", "device", "host"), default="auto"
    )
    parser.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--table-rows", type=int, default=262144)
    parser.add_argument(
        "--lookup-pattern", choices=("hot", "uniform"), default="uniform"
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--max-seqs", type=int, default=4)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dspark-k", type=int, choices=range(6), default=0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args(argv)
    if (
        min(a.rows, a.queries, a.table_rows, a.repeats, a.max_len, a.max_seqs) < 1
        or a.warmup < 0
        or a.context <= (a.queries if a.phase == "prefill" else 1 + a.dspark_k)
        or a.max_seqs > a.budget
        or not 1 <= a.port <= 65535
    ):
        parser.error("invalid microbenchmark or scheduler dimensions")
    if a.out.exists():
        parser.error("output already exists; choose a new run")
    report = plan(a)
    if a.action == "plan":
        save_new(a.out, report)
    elif a.action == "serve":
        if report["full_model_status"] == "unsupported":
            parser.error(
                "unsupported full-model configuration for this placement and GPU count"
            )
        if a.target == "h100-sxm-80gb" and a.budget > 4096:
            parser.error("H100 reference budgets at most 4096 batched tokens")
        if not os.environ.get("DS41_MODEL_DIR"):
            parser.error("set DS41_MODEL_DIR to the staged 1017 checkpoint")
        validate_snapshot(Path(os.environ["DS41_MODEL_DIR"]))
        os.environ.update(report["serve_env"])
        from importlib.metadata import version

        import torch
        from vllm import ModelRegistry

        architectures = {"DeepseekV41ForCausalLM"}
        if a.dspark_k:
            architectures.add("DSparkV41DraftModel")
        if version("vllm") != "0.34.0" or not architectures.issubset(
            ModelRegistry.get_supported_archs()
        ):
            parser.error("use vLLM 0.34.0 with native DeepseekV41ForCausalLM")
        report.update(
            hardware=hardware(torch, a.target, a.tp),
            source_kind="launch_manifest",
            vllm_version=version("vllm"),
        )
        save_new(a.out, report)
        cmd = report["serve_argv"]
        os.execvp(cmd[0], cmd)
    elif a.worker:
        distributed(a, config_loader=text_config, build_ops=functions, make_plan=plan)
    else:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                "--master-addr=127.0.0.1",
                "--master-port=" + os.getenv("MASTER_PORT", "29500"),
                f"--nproc-per-node={a.tp}",
                "-m",
                "uni3sim_pro.ds41_probe",
                *(sys.argv[1:] if argv is None else argv),
                "--worker",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
