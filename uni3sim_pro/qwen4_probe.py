"""Offline launcher for pinned Qwen4 text serving on Hopper. No torch import for plans."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from scripts.measure_collectives import save_new

from .glm_probe import hardware
from .qwen4_model import CONFIG, MODEL, REVISION

ARCH = "Qwen4MoeForConditionalGeneration"
IMAGE = "vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
LOCK = CONFIG.with_name("qwen4-checkpoint-lock.json")


def plan(a):
    path = os.getenv("QWEN4_MODEL_DIR", f"/models/{MODEL}/snapshots/{REVISION}")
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
        "--trust-remote-code",
        "--language-model-only",
        "--engram-config",
        '{"cpu_offload":true}',
        "--attention-config",
        '{"indexer_kv_dtype":"bf16"}',
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--disable-flashinfer-autotune",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--max-model-len",
        str(a.max_len),
        "--max-num-batched-tokens",
        str(a.budget),
        "--max-num-seqs",
        str(a.max_seqs),
    ]
    if os.getenv("UNI3SIM_QWEN4_JOURNAL"):
        cmd += ["--scheduler-cls", "uni3sim_pro.qwen4_scheduler.Qwen4TraceScheduler"]
    from .rank_launch import configure_hooks

    if getattr(a, "disable_custom_all_reduce", False):
        cmd += ["--disable-custom-all-reduce"]
    rank_capture = configure_hooks(cmd, "qwen4", a.tp)
    return {
        "rank_capture": rank_capture,
        "source_kind": "launch_plan",
        "model": MODEL,
        "revision": REVISION,
        "target": a.target,
        "world_size": a.tp,
        "recommended_image_linux_amd64": IMAGE,
        "ngram_placement": "host_requested",
        "speculative_decoding": False,
        "full_model_status": "experimental",
        "hardware_run_performed": False,
        "serve_argv": cmd,
        "serve_env": {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_USE_RUST_FRONTEND": "0",
            "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        },
    }


def verify_files(path, expected):
    for name, spec in expected.items():
        file = path / name
        if not file.is_file() or file.stat().st_size != spec["size"]:
            raise ValueError(f"incomplete checkpoint file {name}")
        if "git_blob" in spec:
            h = hashlib.sha1(f"blob {spec['size']}\0".encode())
            checksum = spec["git_blob"]
        else:
            h = hashlib.sha256()
            checksum = spec["sha256"]
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != checksum:
            raise ValueError(f"checkpoint digest differs for {name}")
    for pattern in ("*.safetensors", "*.py", "*.json"):
        for f in path.glob(pattern):
            if f.name not in expected:
                raise ValueError(f"unexpected checkpoint file {f.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "plan"))
    parser.add_argument(
        "--target", required=True, choices=("h20-sxm-141gb", "h100-sxm-80gb")
    )
    parser.add_argument("--tp", type=int, choices=(4, 8), required=True)
    for name in ("port", "max-len", "budget", "max-seqs"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    report = plan(a)
    if a.action == "plan":
        save_new(a.out, report)
        return
    path = Path(os.getenv("QWEN4_MODEL_DIR", ""))
    if not path.is_absolute():
        parser.error("set QWEN4_MODEL_DIR to absolute local snapshot path")
    lock = json.loads(LOCK.read_text())
    if (lock["model"], lock["revision"]) != (MODEL, REVISION):
        parser.error("lock revision differs from simulated model")
    verify_files(path, lock["files"])
    os.environ.update(report["serve_env"])
    from importlib.metadata import version

    import torch
    from vllm import ModelRegistry

    if ARCH not in ModelRegistry.get_supported_archs():
        parser.error("install vLLM with native " + ARCH)
    report.update(
        source_kind="launch_manifest",
        vllm_version=version("vllm"),
        verified_checkpoint_lock_sha256=hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        hardware=hardware(torch, a.target, a.tp),
    )
    save_new(a.out, report)
    cmd = report["serve_argv"]
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
