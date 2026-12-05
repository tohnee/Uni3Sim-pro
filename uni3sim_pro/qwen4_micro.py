"""Run under torchrun. Isolated shape references for Qwen4, using synthetic tensors."""

import argparse
from pathlib import Path

from .glm_probe import distributed
from .qwen4_model import MODEL, REVISION, text_config


def functions(torch, dist, a, cfg, cpu):
    device = "cpu" if cpu else "cuda"
    b = a.rows

    def random(*shape, fp32=False):
        return torch.randn(
            *shape, device=device, dtype=torch.float32 if fp32 else torch.bfloat16
        )

    heads = cfg["linear_num_value_heads"] // a.tp
    dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    state = random(b, heads, dk, dv, fp32=True)
    key = torch.nn.functional.normalize(random(b, heads, dk, fp32=True), dim=-1)
    val = random(b, heads, dv, fp32=True)
    decay = torch.sigmoid(random(b, heads, 1, 1, fp32=True))
    beta = torch.sigmoid(random(b, heads, 1, fp32=True))

    def update():
        s = state * decay
        correction = (val - (s * key[..., None]).sum(-2)) * beta
        return s + key[..., None] * correction[..., None, :]

    ratio = cfg["indexer_compress_ratio"]
    n = a.context // ratio
    k = min(n, cfg["indexer_budget"] // ratio)
    nh, d = cfg["indexer_n_heads"], cfg["indexer_head_dim"]
    q = random(b, nh, d)
    keys = random(b, d, n)
    weights = random(b, nh, 1, fp32=True)

    def topk():
        scores = (torch.bmm(q, keys).float().relu() * weights).sum(1)
        return scores.topk(k, dim=1).indices

    nheads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    width = cfg["ple_embed_dim"] // nheads
    local = b * nheads // a.tp
    table = torch.randn(65536, width, dtype=torch.bfloat16)
    ids = torch.randint(len(table), (local,))
    rows = torch.empty(local, width, dtype=table.dtype, pin_memory=not cpu)
    target = torch.empty_like(rows, device=device)

    def copy_rows():
        torch.index_select(table, 0, ids, out=rows)
        return target.copy_(rows, non_blocking=not cpu)

    ar = random(b, cfg["hidden_size"])

    def reduce_tensor():
        dist.all_reduce(ar)
        return ar

    ag = torch.full(
        (b * cfg["hidden_size"] // a.tp,),
        dist.get_rank() + 1,
        device=device,
        dtype=torch.bfloat16,
    )
    buf = [torch.empty_like(ag) for _ in range(a.tp)]

    def gather():
        dist.all_gather(buf, ag)
        return buf[dist.get_rank()]

    dims = {
        "context": a.context,
        "index_blocks": n,
        "select_blocks": k,
        "state_shape": list(state.shape),
        "index_query_shape": list(q.shape),
        "ngram_rows_per_rank": local,
        "ngram_row_bytes": width * 2,
        "ngram_table_rows": len(table),
        "ar_input_bytes": ar.numel() * 2,
        "ag_input_bytes": ag.numel() * 2,
    }
    return (
        {
            "gdn_update": update,
            "qsa_score_topk": topk,
            "ngram_row_copy": copy_rows,
            "tp_all_reduce": reduce_tensor,
            "tp_all_gather": gather,
        },
        dims,
        ar,
    )


def plan(a):
    return {
        "model": MODEL,
        "revision": REVISION,
        "world_size": a.tp,
        "target": a.target,
        "warmup": a.warmup,
        "repeats": a.repeats,
        "scope_notes": "Single recurrent step, block selection only, cached balanced host rows plus copy, synthetic message sizes. CUDA events include stream idle between submissions. No serving kernels or measured route IDs.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("cpu", "micro"))
    p.add_argument("--tp", type=int, choices=(4, 8), required=True)
    p.add_argument(
        "--target", choices=("h20-sxm-141gb", "h100-sxm-80gb"), required=True
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    a = p.parse_args()
    if min(a.rows, a.repeats) < 1 or a.warmup < 0 or a.context < 4:
        p.error("invalid probe shape")
    distributed(a, config_loader=text_config, build_ops=functions, make_plan=plan)


if __name__ == "__main__":
    main()
