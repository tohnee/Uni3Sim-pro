"""Single-node capture, dry-run and analysis commands for Qwen3-4B calibration."""

import argparse
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
from time import monotonic, monotonic_ns, sleep
from uuid import uuid4

from .calibration import METRICS, MODEL, REVISION, ROOT, compare_runs, observed_client
from .metrics import score
from .vllm_client import check_plan, collect_workload, request_one
from .vllm_observation import assemble


def read(path):
    return Path(path).read_text(encoding="utf-8")


def boot_clock():
    identity = Path("/proc/sys/kernel/random/boot_id")
    return identity.read_text().strip() if identity.exists() else "local-fixture-clock"


def launch_config(a, observed=True):
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--model",
        MODEL,
        "--revision",
        REVISION,
        "--tokenizer-revision",
        REVISION,
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--pipeline-parallel-size",
        "1",
        "--distributed-executor-backend",
        "uni",
        "--enforce-eager",
        "--max-model-len",
        str(a.max_len),
        "--max-num-seqs",
        str(a.cap),
        "--max-num-batched-tokens",
        str(a.budget),
        "--block-size",
        "16",
        "--num-gpu-blocks-override",
        str(a.blocks),
        "--enable-chunked-prefill",
        "--generation-config",
        "vllm",
        "--seed",
        "37",
    ]
    if observed:
        argv += ["--scheduler-cls", "uni3sim_pro.vllm_scheduler.CalibrationScheduler"]
    if a.kv == "cpu-offload":
        connector = dict(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=dict(num_cpu_blocks=64, block_size=16),
        )
        argv += [
            "--enable-prefix-caching",
            "--disable-hybrid-kv-cache-manager",
            "--kv-transfer-config",
            json.dumps(connector),
        ]
    else:
        argv += ["--no-enable-prefix-caching"]
    return dict(
        server_argv=argv,
        hardware_run_performed=False,
        environment=dict(VLLM_USE_V1="1", VLLM_ATTENTION_BACKEND="FLASH_ATTN", VLLM_NO_USAGE_STATS="1"),
    )


def report(capture, train, backend, required, out):
    from .__main__ import save

    if out.exists():
        raise ValueError(f"output already exists: {out}")
    result = compare_runs(capture, training=train, backend=backend)
    for direction in required:
        if not result["kv"]["bytes"][direction]:
            raise ValueError(f"required measured KV direction {direction} has zero bytes")
    save(out, result)
    return result


def wait_health(proc, port, timeout):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if proc.poll() is not None:
            raise ValueError(f"vLLM server exited {proc.returncode}; inspect server.log")
        conn = HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            response.read()
            if response.status == 200:
                return
        except (OSError, HTTPException):
            pass
        finally:
            conn.close()
        sleep(0.2)
    raise ValueError("vLLM health deadline exceeded; inspect server.log")


def stop_server(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def observer_overhead(traced, control, traced_state, control_state, traced_plan, control_plan):
    if (
        traced_plan != control_plan
        or traced_state["recipe"] != control_state["recipe"]
        or traced_state["device_identity"] != control_state["device_identity"]
        or any(s["state"] != "complete" for s in (traced_state, control_state))
    ):
        raise ValueError("control and instrumented workload, device, recipe or completion status differ")
    a, b = (score(observed_client(w)[0], "inferencex") for w in (traced, control))
    return dict(
        instrumented=a,
        control=b,
        instrumented_minus_control={m: a[m] - b[m] for m in METRICS},
        instrumented_minus_control_percent={
            m: 100 * (a[m] - b[m]) / b[m] if b[m] else None for m in METRICS
        },
    )


def visible_device():
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("single-card run requires exactly one visible CUDA device")
    props = torch.cuda.get_device_properties(0)
    return dict(
        uuid=str(props.uuid), name=props.name, torch=str(torch.__version__), cuda=torch.version.cuda
    )


def gpu_inventory(out):
    # The probe process exits before the server starts or the client clock runs.
    probe = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import json; from uni3sim_pro.calibration_cli import visible_device; print(json.dumps(visible_device()))",
        ],
        cwd=ROOT,
        text=True,
    )
    diagnostics = subprocess.run(["nvidia-smi", "-q"], text=True, capture_output=True, check=True)
    (out / "nvidia-smi.txt").write_text(diagnostics.stdout)
    packages = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True
    )
    # Direct wheel URLs can contain private environment credentials.
    (out / "packages.txt").write_text(
        "\n".join(x for x in packages.stdout.splitlines() if "==" in x and "://" not in x) + "\n"
    )
    return json.loads(probe)


def managed(a, *, fixture=False, control=False):
    from .__main__ import save

    workload = json.loads(read(a.workload))
    check_plan(workload, a.max_len)
    if a.blocks * 16 < a.max_len or not 0 < a.cap <= a.budget or a.deadline <= 0:
        raise ValueError("invalid single-card block/batch capacity or deadline")
    if not fixture and platform.system() != "Linux":
        raise ValueError("GPU capture requires Linux and a visible NVIDIA CUDA GPU")
    out = a.out.resolve()
    if out.exists():
        raise ValueError(f"run directory already exists: {out}")
    if not a.port:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            a.port = sock.getsockname()[1]
    run_id = "uni3" + uuid4().hex
    from .sxm_sku import TP_TARGETS
    tp2 = getattr(a, "target", None) in TP_TARGETS
    if tp2:
        from .tp2_cli import tp2_launch, probe_inventory, merge_directory
        launch = tp2_launch(a, observed=not control)
    else:
        launch = launch_config(a, observed=not control)
    argv = launch["server_argv"]
    if fixture:
        server = "tests.tp2_loopback_server" if tp2 else "tests.vllm_loopback_server"
        argv = [sys.executable, "-m", server, str(a.port)]
    out.mkdir(parents=True)
    env = {
        **os.environ,
        **launch["environment"],
        "UNI3SIM_CAPTURE_ID": run_id,
        "UNI3SIM_CAPTURE_JOURNAL": str(out / "worker.jsonl"),
        "PYTHONPATH": os.pathsep.join((str(ROOT), os.environ.get("PYTHONPATH", ""))),
    }
    state = dict(
        run_id=run_id,
        kind="synthetic_fixture" if fixture else ("client_control" if control else "vllm_cuda"),
        argv=argv,
        clock_id=boot_clock(),
        state="starting",
        recipe=dict(
            model=MODEL,
            revision=REVISION,
            cap=a.cap,
            budget=a.budget,
            max_len=a.max_len,
            blocks=a.blocks,
            kv=a.kv,
            env=launch["environment"],
        ),
    )
    save(out / "run.json", state)
    save(out / "workload.json", workload)
    marker = dict(prompt_ids=[43, 79], output_tokens=2)
    with (out / "server.log").open("w") as log:
        proc = None
        try:
            if tp2:
                machine = "fixture" if fixture else probe_inventory(a.target, out, env)
                state["device_identity"] = machine
                state["recipe"].update(tensor_parallel=2, custom_all_reduce=a.arm, target=a.target)
                env["UNI3SIM_TP2_MACHINE"] = json.dumps(machine)
                env["UNI3SIM_TP2_ARM"] = a.arm
                env["UNI3SIM_TP2_TARGET"] = a.target
            else:
                state["device_identity"] = "fixture" if fixture else gpu_inventory(out)
            proc = subprocess.Popen(
                argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            wait_health(proc, a.port, a.deadline)
            request_one(a.port, marker, "uni3warm-" + run_id, monotonic_ns())
            window = collect_workload(a.port, workload, run_id)
            save(out / "client.json", window)
            if not control:
                request_one(a.port, marker, "uni3seal-" + run_id, monotonic_ns())
                if tp2:
                    raw = merge_directory(out, deadline=a.deadline)
                else:
                    journal = [json.loads(line) for line in read(out / "worker.jsonl").splitlines()]
                    raw = assemble(window, journal, run_id, boot_clock(), state["kind"])
                save(out / "capture.json", raw)
                if tp2 and a.kv=="cpu-offload":
                    from .calibration import kv_summary
                    save(out/"kv.json",kv_summary(raw))
                for direction in a.require_copy:
                    if not any(c["direction"] == direction for c in raw["copies"]):
                        raise ValueError(
                            "required measured KV direction " + direction + " absent; capture preserved"
                        )
            state["state"] = "complete"
        except BaseException as exc:
            state.update(state="failed", error=str(exc))
            raise
        finally:
            if proc is not None:
                stop_server(proc)
            save(out / "run.json", state)


def add_options(p):
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--kv", choices=("resident", "cpu-offload"), default="resident")
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--cap", type=int, default=2)
    p.add_argument("--budget", type=int, default=64)
    p.add_argument("--blocks", type=int, default=64)
    p.add_argument("--workload", type=Path, default=ROOT / "config/qwen-vllm-plan.json")
    p.add_argument("--deadline", type=float, default=600)
    p.add_argument("--require-copy", choices=("D2H", "H2D"), action="append", default=[])


def configure(commands):
    p = commands.add_parser("calibration", help="Qwen3-4B vLLM capture and calibrated replay")
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("plan", "capture", "control", "smoke"):
        c = sub.add_parser(name)
        add_options(c)
        if name != "plan":
            c.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--capture", type=Path, required=True)
    r.add_argument("--train", type=Path)
    r.add_argument("--backend", choices=("vllm", "conformance"), required=True)
    r.add_argument("--require-copy", choices=("D2H", "H2D"), action="append", default=[])
    r.add_argument("--out", type=Path, required=True)
    o = sub.add_parser("overhead")
    o.add_argument("--instrumented", type=Path, required=True)
    o.add_argument("--control", type=Path, required=True)
    o.add_argument("--out", type=Path, required=True)


def execute(a):
    from .__main__ import save

    if a.action == "plan":
        print(json.dumps(launch_config(a), indent=2))
        return
    if a.action in ("capture", "control"):
        if a.action == "control" and a.require_copy:
            raise ValueError("untraced control cannot require KV observations")
        managed(a, control=a.action == "control")
        return
    if a.action == "report":
        report(
            json.loads(read(a.capture)),
            json.loads(read(a.train)) if a.train else None,
            a.backend,
            a.require_copy,
            a.out,
        )
        return
    if a.action == "overhead":
        if a.out.exists():
            raise ValueError("output already exists")
        traced, control = a.instrumented, a.control
        states = [json.loads(read(folder / "run.json")) for folder in (traced, control)]
        if [s["kind"] for s in states] != ["vllm_cuda", "client_control"]:
            raise ValueError("expected a CUDA capture and an uninstrumented client control")
        args = [json.loads(read(folder / "client.json")) for folder in (traced, control)]
        plans = [json.loads(read(folder / "workload.json")) for folder in (traced, control)]
        save(a.out, observer_overhead(*args, *states, *plans))
        return
    out = a.out.resolve()
    if out.exists():
        raise ValueError(f"run directory already exists: {out}")
    out.mkdir(parents=True)
    static = json.loads(read(ROOT / "evidence/calibration/fixture.json"))
    report(static, None, "conformance", [], out / "deterministic.json")
    save(out / "cluster-plan.json", launch_config(a))
    a.out = out / "wire"
    managed(a, fixture=True)
    report(json.loads(read(a.out / "capture.json")), None, "conformance", [], out / "wire-report.json")
    print(out)
