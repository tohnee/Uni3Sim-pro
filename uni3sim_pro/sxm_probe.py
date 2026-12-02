"""Two-rank device probes for the pinned Qwen3-4B BF16 layout. Run with torchrun."""

import argparse
import importlib.metadata
import os
import subprocess
from itertools import accumulate
from math import ceil, isclose
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from scripts.measure_collectives import save_new
from .calibration import REVISION, VERSION
from .sxm_model import CONTRACT, GEMMS, MIXED_GRID, cases, mixed_lengths
from .sxm_sku import CATALOG


def attention_layout(case):
    op, x, batch, chunk = case
    if op in ("mixed", "mixed_layout"):
        qs, ks, _ = mixed_lengths(case)
        return list(qs), list(ks)
    if op == "prefill":
        return [x] * batch, [x] * batch
    if op == "extend":
        return [chunk] * batch, [max(x, chunk)] * batch
    if op == "decode":
        return [1] * batch, [x] * batch
    raise ValueError("unknown attention operation")


def movement(op, n):
    paths = {
        "h2d": ("h2d",),
        "d2h": ("d2h",),
        "d2h_gemm": ("d2h",),
        "duplex": ("h2d", "d2h"),
        "peer_duplex": ("peer_send", "peer_recv"),
        "cache_copy": ("device_read", "device_write"),
        "stream_copy": ("device_read", "device_write"),
    }
    return dict.fromkeys(paths.get(op, ()), n)


def overlap(values):
    """Independent streams share an event origin and end fence. Retain negative savings."""
    rows = []
    for (op, x, b, q), both in sorted(values.items()):
        if op == "duplex":
            left, right = ("h2d", x, b, q), ("d2h", x, b, q)
        elif op == "d2h_gemm":
            left, right = ("d2h", x, b, q), ("o", 16, 1, 0)
        elif op == "ag_gemm":
            left, right = ("ag", x, b, q), ("o", 16, 1, 0)
        else:
            continue
        if left not in values or right not in values:
            continue
        pair = list(zip(values[left], values[right], strict=True))
        serial = [a + b for a, b in pair]
        rows.append(
            dict(
                case=[op, x, b, q],
                isolated=[list(left), list(right)],
                serial_ns_by_rank=serial,
                combined_ns_by_rank=both,
                perfect_overlap_floor_ns_by_rank=[max(a, b) for a, b in pair],
                saved_ns_by_rank=[a - b for a, b in zip(serial, both, strict=True)],
            )
        )
    return rows


class Work:
    def __init__(self, calls, checks, reset=None):
        self.calls = calls
        self.checks = checks
        self.reset = reset

    def check(self):
        for tensor, index, expected in self.checks:
            observed = float(tensor.view(-1)[index].item())
            if not isclose(observed, expected, rel_tol=0.025, abs_tol=0.02):
                raise ValueError(f"device result at offset {index} was {observed}, expected {expected}")


def seeded_generator(torch, device, rank, operand):
    return torch.Generator(device=device).manual_seed(37000 + rank * 100 + operand)


def gemm(torch, op, rows, device, rank=0):
    k, n = GEMMS[op]
    x = torch.randn(
        (rows, k), dtype=torch.bfloat16, device=device, generator=seeded_generator(torch, device, rank, 0)
    )
    w = torch.randn((n, k), dtype=x.dtype, device=device, generator=seeded_generator(torch, device, rank, 1))
    x[-1].fill_(0.03125)
    w[-1].fill_(0.03125)
    y = torch.empty((rows, n), dtype=x.dtype, device=device)
    return Work([lambda: torch.mm(x, w.t(), out=y)], [(y, -1, k / 1024)])


def build_work(torch, dist, case, rank, fa_version, *, device=None):
    op, n, batch, chunk = case
    device = torch.device("cuda", rank) if device is None else device

    def new(shape, value=1, dtype=torch.bfloat16):
        return torch.full(shape, value, dtype=dtype, device=device)

    if op in GEMMS:
        return gemm(torch, op, n, device, rank)
    if op in ("rms", "swiglu", "add_rms", "q_norm", "k_norm", "rope", "kv_write"):
        from vllm import _custom_ops as ops

        if op == "rope":
            q, k = new((n, 2048)), new((n, 512))
            positions = torch.arange(n, device=device)
            cache = new((n, 128), 0)
            cache[:, :64] = 1
            return Work(
                [lambda: ops.rotary_embedding(positions, q, k, 128, cache, True)], [(q, -1, 1), (k, -1, 1)]
            )
        if op == "kv_write":
            k, v = new((n, 4, 128), 2), new((n, 4, 128), 3)
            kc, vc = (new((ceil(n / 16), 16, 4, 128), 0) for _ in range(2))
            slots = torch.arange(n, device=device)
            scale = new((1,), 1, torch.float32)
            offset = n * 4 * 128 - 1
            return Work(
                [lambda: ops.reshape_and_cache_flash(k, v, kc, vc, slots, "auto", scale, scale)],
                [(kc, offset, 2), (vc, offset, 3)],
            )
        if op in ("q_norm", "k_norm"):
            # Match the strided Q/K views from Qwen's fused QKV projection.
            joined = new((n, 3072))
            part = joined[:, :2048] if op == "q_norm" else joined[:, 2048:2560]
            x = part.view(n, -1, 128)
            y = torch.empty_like(x)
            w = new((128,))
            return Work([lambda: ops.rms_norm(y, x, w, 1e-6)], [(y, -1, 1)])
        if op == "add_rms":
            x, r, w = new((n, 2560)), new((n, 2560), 0), new((2560,))
            return Work([lambda: ops.fused_add_rms_norm(x, r, w, 1e-6)], [(x, -1, 1)])
        if op == "rms":
            x, weight, y = new((n, 2560)), new((2560,)), new((n, 2560), 0)
            return Work([lambda: ops.rms_norm(y, x, weight, 1e-6)], [(y, -1, 1)])
        x, y = new((n, 9728)), new((n, 4864), 0)
        return Work([lambda: torch.ops._C.silu_and_mul(y, x)], [(y, -1, 0.73106)])
    if op in ("prefill", "decode", "extend", "mixed", "mixed_layout"):
        from vllm.attention.utils.fa_utils import flash_attn_varlen_func

        qs, ks = attention_layout(case)
        batch = len(qs)
        pages = ceil(max(ks) / 16)
        table = torch.arange(batch * pages, dtype=torch.int32, device=device).reshape(batch, pages)

        def random_tensor(shape, salt):
            return torch.randn(
                shape,
                dtype=torch.bfloat16,
                device=device,
                generator=seeded_generator(torch, device, rank, salt),
            )

        qt = random_tensor((sum(qs), 16, 128), 2)
        k = random_tensor((batch * pages, 16, 4, 128), 3)
        v = random_tensor(k.shape, 4)
        v[..., 0] = rank + 1
        y = torch.empty_like(qt)
        cu = torch.tensor([0, *accumulate(qs)], dtype=torch.int32, device=device)
        used = torch.tensor(ks, dtype=torch.int32, device=device)

        def attention():
            flash_attn_varlen_func(
                qt,
                k,
                v,
                out=y,
                cu_seqlens_q=cu,
                max_seqlen_q=max(qs),
                seqused_k=used,
                max_seqlen_k=max(ks),
                softmax_scale=128**-0.5,
                causal=True,
                block_table=table,
                fa_version=fa_version,
            )

        return Work([attention], [(y, 0, rank + 1), (y, -128, rank + 1)])
    if op in ("ar", "ag", "ag_gemm"):
        if op == "ar":
            x = new((n, 2560), rank + 1)
            return Work(
                [lambda: dist.all_reduce(x, async_op=True).wait()], [(x, -1, 3)], lambda: x.fill_(rank + 1)
            )
        x, y = new((n, 75968), rank + 1), new((2 * n, 75968), 0)
        work = Work(
            [lambda: dist.all_gather_into_tensor(y, x, async_op=True).wait()], [(y, 0, 1), (y, -1, 2)]
        )
        if op == "ag_gemm":
            side = gemm(torch, "o", 16, device, rank)
            work.calls.extend(side.calls)
            work.checks.extend(side.checks)
        return work
    if op in ("cache_copy", "stream_copy", "peer_duplex"):
        x, y = new((n,), rank + 1, torch.uint8), new((n,), 0, torch.uint8)
        x.random_(0, 256, generator=seeded_generator(torch, device, rank, 5))
        x[0] = x[-1] = rank + 1
        if op != "peer_duplex":
            # Force an SM load/store kernel so Nsight can count DRAM and L2 traffic.
            return Work([lambda: torch.bitwise_xor(x, 0, out=y)], [(y, -1, rank + 1)])

        def exchange():
            ops = [dist.P2POp(dist.isend, x, 1 - rank), dist.P2POp(dist.irecv, y, 1 - rank)]
            for request in dist.batch_isend_irecv(ops):
                request.wait()

        return Work([exchange], [(y, 0, 2 - rank), (y, -1, 2 - rank)])
    work = Work([], [])
    if op in ("h2d", "duplex"):
        cpu = torch.full((n,), 17, dtype=torch.uint8, pin_memory=True)
        gpu = new((n,), 0, torch.uint8)
        work.calls.append(lambda: gpu.copy_(cpu, non_blocking=True))
        work.checks.append((gpu, -1, 17))
    if op in ("d2h", "duplex", "d2h_gemm"):
        src = new((n,), 31, torch.uint8)
        dest = torch.zeros((n,), dtype=torch.uint8, pin_memory=True)
        work.calls.append(lambda: dest.copy_(src, non_blocking=True))
        work.checks.append((dest, -1, 31))
    if op == "d2h_gemm":
        side = gemm(torch, "o", 16, device, rank)
        work.calls.extend(side.calls)
        work.checks.extend(side.checks)
    if not work.calls:
        raise ValueError(f"unknown operation {case}")
    return work


def elapsed_window_ns(anchor, lanes):
    if len(lanes) == 1:
        first, last = lanes[0]
        return round(first.elapsed_time(last) * 1e6)
    return round(
        (
            max(anchor.elapsed_time(end) for _, end in lanes)
            - min(anchor.elapsed_time(begin) for begin, _ in lanes)
        )
        * 1e6
    )


def measure(torch, dist, work, warmup, repeats):
    cuda = torch.cuda
    main = cuda.current_stream()
    streams = [main] if len(work.calls) == 1 else [cuda.Stream() for _ in work.calls]
    start, stop = (cuda.Event(enable_timing=True) for _ in range(2))
    lanes = [(cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)) for _ in streams]
    # Materialize event handles before the sampled host window.
    for event in (start, stop, *(e for pair in lanes for e in pair)):
        event.record(main)
    cuda.synchronize()
    gpu, host = [], []
    for i in range(warmup + repeats):
        if work.reset:
            work.reset()
        dist.barrier()
        main.synchronize()
        start.record(main)
        issue = monotonic_ns()
        if len(streams) == 1:
            begin, end = lanes[0]
            begin.record(main)
            work.calls[0]()
            end.record(main)
        else:
            for stream, (begin, end), call in zip(streams, lanes, work.calls, strict=True):
                with cuda.stream(stream):
                    stream.wait_event(start)
                    begin.record(stream)
                    call()
                    end.record(stream)
            for _, end in lanes:
                main.wait_event(end)
        submitted = monotonic_ns() - issue
        stop.record(main)
        stop.synchronize()
        if i >= warmup:
            gpu.append(elapsed_window_ns(start, lanes))
            host.append(submitted)
    work.check()
    return gpu, host


def telemetry(bus):
    fields = ("clocks.current.sm", "clocks.current.memory", "power.draw", "temperature.gpu", "pstate")
    record = subprocess.check_output(
        ["nvidia-smi", "-i", bus, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return dict(
        sample_host_ns=monotonic_ns(),
        **dict(zip(fields, (x.strip() for x in record.split(",")), strict=True)),
    )


def cpu_contract_cases():
    return [
        ("o", 2, 1, 0),
        ("ar", 2, 1, 0),
        ("ag", 2, 1, 0),
        ("peer_duplex", 4096, 1, 0),
        ("cache_copy", 8192, 1, 0),
    ]


def cpu_transport():
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo")
    try:
        if dist.get_world_size() != 2:
            raise ValueError("requires two processes")
        for case in cpu_contract_cases():
            work = build_work(torch, dist, case, dist.get_rank(), None, device="cpu")
            if work.reset:
                work.reset()
            for call in work.calls:
                call()
            work.check()
        if dist.get_rank() == 0:
            print("2 CPU ranks passed BF16 GEMM, AR, logits AG, peer send/receive and SM-copy expression")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=CATALOG, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "holdout"), required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.out.exists() or args.warmup < 1 or args.repeats < 2:
        raise ValueError("select a new file, warmup >=1 and repeats >=2")
    import torch
    import torch.distributed as dist
    from vllm.attention.utils.fa_utils import get_flash_attn_version
    from .tp2_cli import inventory

    if int(os.environ["WORLD_SIZE"]) != 2:
        raise ValueError("exactly two local ranks required")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if rank != dist.get_rank():
            raise ValueError("reserve both ranks on one host")
        machine = inventory(args.target)
        if not all(machine["peer_access"]):
            raise ValueError("peer test requires bidirectional P2P access")
        fa = get_flash_attn_version()
        if fa not in (2, 3) or importlib.metadata.version("vllm") != VERSION:
            raise ValueError("require pinned CUDA FlashAttention")
        dev = machine["devices"][rank]
        bus = machine["architecture"][rank]["pci_bus_id"]
        rows = []
        samples = []
        for i, case in enumerate(cases(args.split)):
            if i % 16 == 0:
                samples.append(dict(before_case=i, **telemetry(bus)))
            work = build_work(torch, dist, case, rank, fa)
            gpu, host = measure(torch, dist, work, args.warmup, args.repeats)
            rows.append(dict(rank=rank, uuid=dev["uuid"], gpu_ns=gpu, host_submit_ns=host))
            del work
        samples.append(dict(before_case=len(rows), **telemetry(bus)))
        gathered = [None, None]
        dist.all_gather_object(gathered, (rows, samples, fa, machine["devices"][rank]))
        if rank == 0:
            if any(r[2] != fa or r[3] != machine["devices"][i] for i, r in enumerate(gathered)):
                raise ValueError("rank backend or identity mismatch")
            records = [
                dict(case=list(c), ranks=[r[0][i] for r in gathered]) for i, c in enumerate(cases(args.split))
            ]
            save_new(
                args.out,
                dict(
                    schema=1,
                    contract=CONTRACT,
                    mixed_layout_grid=MIXED_GRID,
                    model_revision=REVISION,
                    target=args.target,
                    source_kind="cuda",
                    run_id=str(uuid4()),
                    split=args.split,
                    machine=machine,
                    runtime=dict(
                        vllm=VERSION,
                        attention="FLASH_ATTN",
                        fa_version=fa,
                        dtype="bfloat16",
                        tf32=torch.backends.cuda.matmul.allow_tf32,
                        mode="eager",
                        collective="torch.distributed NCCL",
                    ),
                    warmup=args.warmup,
                    repeats=args.repeats,
                    telemetry_by_rank=[r[1] for r in gathered],
                    rows=records,
                ),
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--cpu-transport"]:
        cpu_transport()
    else:
        main()
