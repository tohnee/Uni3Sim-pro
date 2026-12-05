"""Run one synchronous GLM service, client and (observed mode) replays within one allocation."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from scripts.measure_collectives import save_new
from uni3sim_pro.glm_model import MODEL
from uni3sim_pro.sxm_sku import CATALOG


def free_port(requested):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", requested))
        return probe.getsockname()[1]


def wait_ready(server, port, seconds, model=MODEL):
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(
                f"server exited with status {server.returncode}; inspect server.log"
            )
        conn = HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/v1/models")
            response = conn.getresponse()
            if response.status == 200:
                listing = json.load(response)
                if model not in {m["id"] for m in listing["data"]}:
                    raise ValueError("readiness returned an unexpected served model")
                return
        except (OSError, HTTPException):
            pass
        finally:
            conn.close()
        sleep(0.25)
    raise TimeoutError(
        f"model did not become ready within {seconds}s; inspect server.log"
    )


def stop_group(server):
    # The launcher execs vLLM and its local worker ranks inherit this group.
    pgid = server.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
        deadline = monotonic() + 10
        while monotonic() < deadline:
            server.poll()  # reap the leader before checking for remaining workers
            try:
                os.killpg(pgid, 0)
            except PermissionError:
                # A sandboxed process group can briefly be unprobeable as it exits.
                # Keep waiting; any persistent permission failure on KILL still surfaces.
                pass
            sleep(0.1)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        server.wait()


def session(args):
    if (
        min(args.budget, args.cap, args.max_len, args.startup_timeout) < 1
        or args.cap > args.budget
    ):
        raise ValueError(
            "invalid sequence cap, token budget, context length or readiness timeout"
        )
    family = args.family
    model = MODEL
    if family == "ds41":
        from uni3sim_pro.ds41_model import MODEL as model
    elif family == "qwen4":
        from uni3sim_pro.qwen4_model import MODEL as model
    journal_env = f"UNI3SIM_{family.upper()}_JOURNAL"
    gpu = os.environ.get(f"{family.upper()}_PYTHON", "python3.11")
    out = args.out.resolve()
    plan = args.plan.resolve()
    plan_data = json.loads(plan.read_text())
    if not plan_data.get("requests"):
        raise ValueError("empty arrival plan")
    port = free_port(args.port)
    out.mkdir(parents=True, exist_ok=False)
    save_new(out / "plan.json", plan_data)
    env = dict(os.environ)
    if family != "ds41" or args.mode != "observed":
        env.pop("UNI3SIM_PHASECAL", None)
    from uni3sim_pro.rank_launch import rank_env

    level = getattr(args, "capture_level", None)
    rank_session = getattr(args, "rank_capture", False) or level is not None
    rank_capture = getattr(args, "rank_capture", False) and args.mode == "observed"
    rank_env(env, rank_capture, family, light=level == "light")
    env.pop("UNI3SIM_RANK_SESSION", None)
    if rank_session:
        env["UNI3SIM_RANK_SESSION"] = "1"  # client clock metadata only
    session_metadata = {"rank_capture": rank_capture}
    if level is not None:
        from time import monotonic_ns

        session_metadata.update(
            capture_level=level,
            started_ns=monotonic_ns(),
            budget=args.budget,
            cap=args.cap,
            max_len=args.max_len,
            warmup=args.warmup,
            disable_custom_all_reduce=args.disable_custom_all_reduce,
        )
    if family == "ds41":
        session_metadata["session_id"] = uuid4().hex
        session_metadata["dspark_k"] = args.dspark_k
        session_metadata["budget"] = args.budget
        session_metadata["cap"] = args.cap
        session_metadata["max_len"] = args.max_len
        env["UNI3SIM_DS41_SESSION_ID"] = session_metadata["session_id"]
        env["UNI3SIM_DS41_K"] = str(args.dspark_k)
    if family == "qwen4":
        session_metadata["session_id"] = uuid4().hex
        env["UNI3SIM_QWEN4_SESSION_ID"] = session_metadata["session_id"]
    env.pop(journal_env, None)
    journal = out / "scheduler.jsonl"
    if args.mode == "observed":
        env[journal_env] = str(journal)
    world = str(args.tp)
    launch = [
        gpu,
        "-m",
        f"uni3sim_pro.{family}_probe",
        "serve",
        "--target",
        args.target,
        "--tp",
        world,
        "--port",
        str(port),
        "--max-len",
        str(args.max_len),
        "--budget",
        str(args.budget),
        "--max-seqs",
        str(args.cap),
        "--out",
        str(out / "server.json"),
    ]
    if family == "ds41":
        launch.extend(["--engram-placement", args.engram_placement])
        if args.dspark_k:
            launch.extend(["--dspark-k", str(args.dspark_k)])
    if getattr(args, "disable_custom_all_reduce", False):
        launch.append("--disable-custom-all-reduce")
    capture = [sys.executable, "-m", f"uni3sim_pro.{family}_capture"]
    client = out / "client.json"
    with (out / "server.log").open("x") as log:
        server = subprocess.Popen(
            launch,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_ready(server, port, args.startup_timeout, model)
            warmup = getattr(args, "warmup", False)
            paths = [out / "warmup-client.json", client] if warmup else [client]
            for path in paths:
                subprocess.run(
                    [
                        *capture,
                        "client",
                        "--port",
                        str(port),
                        "--world-size",
                        world,
                        "--max-len",
                        str(args.max_len),
                        "--plan",
                        str(out / "plan.json"),
                        "--out",
                        str(path),
                    ],
                    check=True,
                    env=env,
                )
            if server.poll() is not None:
                raise RuntimeError("server exited during measurement")
        finally:
            stop_group(server)
    if level is not None:
        session_metadata["finished_ns"] = monotonic_ns()
    manifest = json.loads((out / "server.json").read_text())
    if rank_session and manifest.get("rank_capture") is not rank_capture:
        raise ValueError("server rank capture differs from planned session")
    replay_options = []
    if family == "ds41":
        if (
            manifest["engram_placement"] not in ("host", "device")
            or manifest["prefill_policy"] != "reference"
            or manifest.get("dspark_k", 0) != args.dspark_k
        ):
            raise ValueError("unexpected DeepSeek service placement or prefill policy")
        replay_options = [
            "--engram-placement",
            manifest["engram_placement"],
            "--prefill-policy",
            "reference",
        ]
    if args.mode == "observed" and family == "ds41" and args.dspark_k:
        from uni3sim_pro.dspark_pair import join_on

        raw_drafts = journal.with_suffix(".drafts.jsonl")
        if manifest["source_kind"] == "launch_manifest" and not raw_drafts.is_file():
            raise ValueError("native DSpark service is missing its drafter journal")
        outcome = join_on(
            json.loads(client.read_text()),
            [json.loads(line) for line in journal.read_text().splitlines()],
            args.dspark_k,
            raw_drafts=[
                json.loads(line) for line in raw_drafts.read_text().splitlines()
            ]
            if raw_drafts.is_file()
            else None,
        )
        save_new(out / "trace.json", outcome)
    elif args.mode == "observed":
        trace = out / "trace.json"
        subprocess.run(
            [
                *capture,
                "join",
                "--client",
                str(client),
                "--journal",
                str(journal),
                "--out",
                str(trace),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uni3sim_pro",
                family,
                "replay",
                *replay_options,
                *(["--resource-timeline"] if getattr(args, "resource_timeline", False) else []),
                "--trace",
                str(trace),
                "--world-size",
                world,
                "--budget",
                str(args.budget),
                "--cap",
                str(args.cap),
                "--client",
                str(client),
                "--out",
                str(out / "replay.json"),
            ],
            check=True,
        )
    elif journal.exists():
        raise ValueError("control session unexpectedly produced an observed schedule")
    save_new(
        out / "session.json",
        {
            **session_metadata,
            "mode": args.mode,
            "model": model,
            "world_size": args.tp,
            "target": args.target,
            "source_kind": manifest["source_kind"],
            "hardware_run_performed": (
                manifest["source_kind"] == "launch_manifest"
                and bool(manifest.get("hardware"))
            ),
            "scheduler_observed": args.mode == "observed",
            "completed": True,
        },
    )


def main(family="glm"):
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.set_defaults(family=family)
    if family == "ds41":
        p.add_argument("--dspark-k", type=int, choices=range(6), default=0)
        p.add_argument(
            "--engram-placement", choices=("auto", "host", "device"), default="auto"
        )
    p.add_argument("mode", choices=("observed", "control"))
    p.add_argument("target", choices=tuple(CATALOG))
    p.add_argument("tp", type=int, choices=(4, 8))
    p.add_argument("out", type=Path)
    p.add_argument(
        "--plan", type=Path, default=root / "config" / f"{family}-text-plan.json"
    )
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--cap", type=int, default=4)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--startup-timeout", type=int, default=3600)
    p.add_argument(
        "--port",
        type=int,
        default=0,
        help="loopback port; zero selects a free ephemeral port",
    )

    def interrupted(signum, _):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    session(p.parse_args())


if __name__ == "__main__":
    main()
