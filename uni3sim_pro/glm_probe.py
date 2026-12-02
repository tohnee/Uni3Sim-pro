"""Public Hopper FP8 recipe and independent PyTorch reference microbenchmarks for GLM-5.3-Flash."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

from scripts.measure_collectives import save_new

from .sxm_sku import CATALOG, verify_board

RECIPE_GB = 386
OPS = (
    "kda_recurrence",
    "pooled_sparse_mla",
    "moe_router",
    "expert_mlp_shard",
    "tp_all_reduce",
)


def plan(a):
    from .glm_model import MODEL, REVISION

    nominal = CATALOG[a.target]["nominal_gb"] * a.tp
    path = os.getenv("GLM_MODEL_DIR") or f"/models/{MODEL}/snapshots/{REVISION}"
    cmd = [
        sys.executable,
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
        "auto",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--enforce-eager",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--max-model-len",
        str(a.max_len),
        "--max-num-batched-tokens",
        str(a.budget),
        "--max-num-seqs",
        str(a.max_seqs),
        "--gpu-memory-utilization",
        "0.90",
    ]
    if os.environ.get("UNI3SIM_GLM_JOURNAL"):
        cmd.extend(["--scheduler-cls", "uni3sim_pro.glm_scheduler.GLMTraceScheduler"])
    return {
        "model": MODEL,
        "revision": REVISION,
        "target": a.target,
        "world_size": a.tp,
        "nominal_total_GB": nominal,
        "recipe_budget_GB": RECIPE_GB,
        "fits_recipe_budget": nominal >= RECIPE_GB,
        "hardware_run_performed": False,
        "microbenchmarks": list(OPS),
        "serve_argv": cmd,
        "serve_env": {
            "VLLM_USE_RUST_FRONTEND": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
        },
    }


def hardware(torch, target, tp):
    """Resolve CUDA ordinals through UUIDs so scheduler device remapping is respected."""
    from .tp2_cli import physical_pci

    if torch.cuda.device_count() != tp:
        raise ValueError(f"expected exactly {tp} visible physical GPUs")
    props = [torch.cuda.get_device_properties(i) for i in range(tp)]
    uuids = [str(p.uuid) for p in props]
    if len(set(uuids)) != tp:
        raise ValueError("repeated GPU UUID")

    def smi(*args):
        return subprocess.check_output(["nvidia-smi", *args], text=True).strip()

    buses = physical_pci(
        uuids,
        smi("--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"),
        world_size=tp,
    )
    products = {
        bus.strip().lower(): pci.strip().lower()
        for bus, pci in (
            line.split(",")
            for line in smi(
                "--query-gpu=pci.bus_id,pci.device_id", "--format=csv,noheader"
            ).splitlines()
        )
    }
    devices = []
    for rank, (p, bus) in enumerate(zip(props, buses, strict=True)):
        row = {
            "rank": rank,
            "name": p.name,
            "memory_bytes": p.total_memory,
            "uuid": uuids[rank],
            "pci_bus_id": bus,
            "pci_device_id": products[bus.lower()],
            "compute_capability": [p.major, p.minor],
        }
        verify_board(target, row, row)
        devices.append(row)
    return {
        "devices": devices,
        "topology": smi("topo", "-m"),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "nccl": list(torch.cuda.nccl.version()),
        "driver": smi(
            "--query-gpu=driver_version", "--format=csv,noheader"
        ).splitlines()[0],
    }


def kda_update(state, query, key, value, log_decay, beta):
    """One recurrent delta update, with log decay broadcast over value coordinates."""
    decayed = state * log_decay.exp().unsqueeze(-1)
    residual = value - (key.unsqueeze(-1) * decayed).sum(-2)
    updated = decayed + (key * beta).unsqueeze(-1) * residual.unsqueeze(-2)
    return ((query * (key.shape[-1] ** -0.5)).unsqueeze(-1) * updated).sum(-2), updated


def route(scores, bias, top, scale):
    probabilities = scores.sigmoid()
    ids = (probabilities + bias).topk(top, dim=-1).indices
    weights = probabilities.gather(-1, ids)
    return ids, weights / weights.sum(-1, keepdim=True) * scale


def expand_pools(torch, scores, context, top, pool):
    complete = context // pool
    best = scores.topk(min(top // pool, complete), dim=-1).indices
    offsets = torch.arange(pool, device=scores.device)
    full = (best.unsqueeze(-1) * pool + offsets).flatten(-2)
    tail = torch.arange(complete * pool, context, device=scores.device)
    return torch.cat((full, tail.expand(scores.shape[0], -1)), dim=-1)


def sparse_reference(query, cache, ids, qk_dim):
    """Gather each request's latent prefix and attend after absorbing its key projection."""
    kv = cache.gather(1, ids.unsqueeze(-1).expand(-1, -1, cache.shape[-1]))
    attn = ((query @ kv.transpose(1, 2)).float() * qk_dim**-0.5).softmax(-1)
    return attn.to(kv.dtype) @ kv


def functions(torch, dist, a, cfg, cpu):
    """Allocate reusable inputs outside timing; CPU uses reduced synthetic widths for numerical checks."""
    tp, t, ctx = a.tp, a.rows, a.context
    device = "cpu" if cpu else torch.device("cuda", dist.get_rank())
    dtype = torch.float32 if cpu else torch.bfloat16
    hidden = 32 if cpu else cfg["hidden_size"]
    head = 8 if cpu else cfg["linear_attn_config"]["head_dim"]
    heads = cfg["linear_attn_config"]["num_heads"] // tp
    sparse_heads = cfg["num_attention_heads"] // tp
    index_heads = cfg["index_n_heads"]
    idx_dim = 8 if cpu else cfg["index_head_dim"]
    latent = 8 if cpu else cfg["kv_lora_rank"]
    width = 32 if cpu else cfg["moe_intermediate_size"] // tp
    experts, top = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    pool, limit = cfg["index_kpool"], cfg["index_topk"]

    def rand(*dims, dt=dtype):
        return torch.randn(*dims, device=device, dtype=dt) * 0.1

    state, q, k, v = (
        rand(t, heads, head, head, dt=torch.float32),
        *[rand(t, heads, head, dt=torch.float32) for _ in range(3)],
    )
    decay = -rand(t, heads, head, dt=torch.float32).abs()
    beta = rand(t, heads, 1, dt=torch.float32).sigmoid()
    q, k = [torch.nn.functional.normalize(x, dim=-1) for x in (q, k)]
    index_key = rand(t, ctx // pool, idx_dim)
    index_q, iweight = rand(t, index_heads, idx_dim), rand(t, index_heads, 1).abs()
    cached, query = rand(t, ctx, latent), rand(t, sparse_heads, latent)
    x, router, bias = (
        rand(t, hidden),
        rand(hidden, experts, dt=torch.float32),
        rand(experts, dt=torch.float32),
    )
    gate_up, down = rand(hidden, 2 * width), rand(width, hidden)

    # A representative active expert, already TP-sharded. TP communication is timed separately.
    def expert():
        gate, up = (x @ gate_up).chunk(2, dim=-1)
        return torch.nn.functional.silu(gate).mul(up) @ down

    def sparse():
        scores = ((index_q @ index_key.transpose(1, 2)).relu() * iweight).sum(1)
        ids = expand_pools(torch, scores, ctx, limit, pool)
        return sparse_reference(query, cached, ids, cfg["qk_nope_head_dim"])

    rank = dist.get_rank()
    collective = torch.full_like(x, float(rank + 1))

    def reduce():
        dist.all_reduce(collective)
        return collective

    ops = {
        "kda_recurrence": lambda: kda_update(state, q, k, v, decay, beta)[0],
        "pooled_sparse_mla": sparse,
        "moe_router": lambda: route(
            x.float() @ router, bias, top, cfg["routed_scaling_factor"]
        )[1],
        "expert_mlp_shard": expert,
        "tp_all_reduce": reduce,
    }
    dims = {
        "decode_rows": t,
        "kv_context_tokens": ctx,
        "local_kda_heads": heads,
        "kda_head_dim": head,
        "local_sparse_heads": sparse_heads,
        "index_heads": index_heads,
        "index_dim": idx_dim,
        "latent_dim": latent,
        "hidden_dim": hidden,
        "local_expert_intermediate": width,
        "experts": experts,
        "experts_per_token": top,
        "gate_dtype": "float32",
        "kda_recurrence_dtype": "float32",
        "gemm_dtype": str(dtype),
        "tp": tp,
        "pool": pool,
        "selected_tokens_max": limit + pool - 1,
    }
    return ops, dims, collective


def distributed(a, *, config_loader=None, build_ops=functions, make_plan=plan):
    import torch
    import torch.distributed as dist

    from .glm_model import text_config

    cpu = a.action == "cpu"
    rank = int(os.environ["LOCAL_RANK"])
    if not cpu:
        torch.cuda.set_device(rank)
    dist.init_process_group("gloo" if cpu else "nccl")
    try:
        if dist.get_world_size() != a.tp or dist.get_rank() != rank:
            raise ValueError("run on one node with TP ranks equal to local ranks")
        torch.manual_seed(1701 + rank)
        if cpu:
            torch.set_num_threads(1)
        config = (config_loader or text_config)()
        ops, dims, collective = build_ops(torch, dist, a, config, cpu)
        report = make_plan(a)
        local = {}
        for op, run in ops.items():
            dist.barrier()
            times = []
            for i in range(1 if cpu else a.warmup + a.repeats):
                if op == "tp_all_reduce":
                    collective.fill_(rank + 1)
                    dist.barrier()
                if not cpu:
                    begin, end = (
                        torch.cuda.Event(enable_timing=True) for _ in range(2)
                    )
                    begin.record()
                result = run()
                if not cpu:
                    end.record()
                    end.synchronize()
                    if i >= a.warmup:
                        times.append(round(begin.elapsed_time(end) * 1e6))
            if not torch.isfinite(result).all().item():
                raise ValueError(f"{op}: nonfinite output")
            if (
                op == "tp_all_reduce"
                and not (result == a.tp * (a.tp + 1) // 2).all().item()
            ):
                raise ValueError("all_reduce failed rank sum")
            if op == "moe_router" and not torch.allclose(
                result.sum(-1),
                torch.full_like(result[:, 0], config["routed_scaling_factor"]),
            ):
                raise ValueError("routing weights failed normalization")
            local[op] = times
        rows = [None] * a.tp if rank == 0 else None
        dist.gather_object(local, rows, dst=0)
        if rank == 0:
            report.update(
                source_kind="cpu_reference_gloo"
                if cpu
                else "cuda_reference_microbench",
                hardware_run_performed=not cpu,
                sample_scope="isolated eager operator fragments",
                dimensions=dims,
                raw_device_ns_by_rank=rows,
            )
            if not cpu:
                report["hardware"] = hardware(torch, a.target, a.tp)
                report["median_rankmax_ns"] = {
                    op: median(
                        max(pair)
                        for pair in zip(*[row[op] for row in rows], strict=True)
                    )
                    for op in ops
                }
            save_new(a.out, report)
    finally:
        dist.destroy_process_group()


def validate_snapshot(path):
    from .glm_model import REVISION

    reference = Path(__file__).resolve().parents[1] / "config/glm-5.3-flash.json"
    if not path.is_dir() or json.loads(
        (path / "config.json").read_text()
    ) != json.loads(reference.read_text()):
        raise ValueError(
            "GLM_MODEL_DIR must match the pinned native FP8 checkpoint config"
        )
    if path.parent.name == "snapshots" and path.name != REVISION:
        raise ValueError("unexpected Hugging Face snapshot revision")
    shards = set(
        json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ].values()
    )
    if not shards or any(Path(s).name != s or not (path / s).is_file() for s in shards):
        raise ValueError("incomplete native FP8 checkpoint")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "serve", "micro", "cpu", "selfcheck"))
    p.add_argument("--target", choices=tuple(CATALOG), default="h20-sxm-141gb")
    p.add_argument("--tp", type=int, choices=(4, 8), default=4)
    p.add_argument("--out", type=Path)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--context", type=int, default=8193)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--max-seqs", type=int, default=4)
    p.add_argument("--port", type=int, default=int(os.environ.get("GLM_PORT", "8000")))
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.action == "selfcheck":
        import torch

        z = torch.zeros(1, 1, 1, 1)
        one = torch.ones(1, 1, 1)
        out, state = kda_update(z, one, one, one * 4, one * 0, one * 0.5)
        assert state.item() == out.item() == 2
        out, state = kda_update(state, one, one, one * 4, one * 0, one * 0.5)
        assert out.item() == 3
        selected = expand_pools(torch, torch.tensor([[0.0, 9.0, 2.0]]), 13, 4, 4)
        assert selected.tolist() == [[4, 5, 6, 7, 12]]
        ids, weights = route(
            torch.tensor([[1.0, 9.0, -1.0]]), torch.tensor([8.0, 0.0, 0.0]), 1, 2.5
        )
        assert ids.item() == 0 and weights.item() == 2.5
        print(
            "CPU numeric checks passed: recurrent KDA, pooled MLA tail and biased top-k routing."
        )
        return
    if not a.out:
        p.error("--out is required")
    if (
        min(a.rows, a.context, a.repeats, a.max_seqs, a.budget, a.max_len) <= 0
        or a.warmup < 0
        or a.max_seqs > a.budget
    ):
        p.error("invalid sampling or scheduler dimensions")
    if a.out.exists():
        p.error("output already exists; choose a new session")
    report = plan(a)
    if a.action == "plan":
        save_new(a.out, report)
    elif a.action == "serve":
        if not report["fits_recipe_budget"]:
            p.error(
                "native FP8 recipe budgets 386 GB; use eight H100s for a whole-model run"
            )
        model_path = os.environ.get("GLM_MODEL_DIR")
        if not model_path:
            p.error("set GLM_MODEL_DIR to a staged native checkpoint")
        validate_snapshot(Path(model_path))
        from importlib.metadata import version

        import torch
        from vllm import ModelRegistry

        if (
            "Glm5NextForConditionalGeneration"
            not in ModelRegistry.get_supported_archs()
        ):
            p.error("installed vLLM lacks native Glm5NextForConditionalGeneration")
        report.update(
            hardware=hardware(torch, a.target, a.tp),
            vllm_version=version("vllm"),
            source_kind="launch_manifest",
            hardware_run_performed=False,
        )
        save_new(a.out, report)
        cmd = report["serve_argv"]
        os.environ.update(report["serve_env"])
        os.execv(cmd[0], cmd)
    elif a.worker:
        distributed(a)
    else:
        if a.action == "micro":
            import torch

            hardware(torch, a.target, a.tp)
        args = sys.argv[1:] if argv is None else argv
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            "--master-port=" + os.getenv("MASTER_PORT", "29500"),
            "--nnodes=1",
            f"--nproc-per-node={a.tp}",
            "-m",
            "uni3sim_pro.glm_probe",
            *args,
            "--worker",
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
