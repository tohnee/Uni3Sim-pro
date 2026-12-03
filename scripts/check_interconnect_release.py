"""Verify the manifest, rebuild offline, exercise the shipped entry points and repackage."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from time import monotonic
from zipfile import ZipFile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(archive, directory):
    root = "Uni3Sim-pro/"
    with ZipFile(archive) as z:
        names = z.namelist()
        if (
            z.testzip()
            or len(set(names)) != len(names)
            or any(
                not name.startswith(root) or ".." in PurePosixPath(name).parts or "\\" in name
                for name in names
            )
        ):
            raise ValueError("invalid ZIP paths, duplicate paths or failed CRC")
        entries = {}
        for line in z.read(root + "MANIFEST.sha256").decode().splitlines():
            hashvalue, name = line.split("  ", 1)
            if name in entries or not re.fullmatch("[0-9a-f]{64}", hashvalue):
                raise ValueError("invalid manifest digest or duplicate")
            entries[name] = hashvalue
        if {root + k for k in entries} | {root + "MANIFEST.sha256"} != set(names):
            raise ValueError("manifest membership differs from archive")
        z.extractall(directory)
    for name, expected in entries.items():
        if digest(directory / root / name) != expected:
            raise ValueError(f"digest mismatch for {name}")
    return len(entries)


def verify_tp2_summary(actual, reference):
    if (actual != reference or actual["source_kind"] != "synthetic_fixture" or actual["hardware_run_performed"]
            or actual["target"] != "h200" or len(actual["messages"]) != 3
            or any(actual["arms"][arm]["eval_steps"] != 4 or actual["arms"][arm]["eval_calls"] != 296
                   for arm in ("on","off"))):
        raise ValueError("TP2 merged replay, metrics or evidence provenance differs from the shipped fixture")
    return {"calls_per_eval":296,"steps_per_eval":4,"ranks":2,"hardware_run_performed":False}


def verify(archive, output, jobs):
    wanted, name = (archive.parent / (archive.name + ".sha256")).read_text().strip().split("  ", 1)
    if name != archive.name or digest(archive) != wanted:
        raise ValueError("archive SHA-256 mismatch")
    env = dict(os.environ, PIP_NO_INDEX="1", GIT_ALLOW_PROTOCOL="file", PYTHONDONTWRITEBYTECODE="1")
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "UNI3SIM_PRO_FABRIC_CONFIG",
        "UNI3SIM_PRO_COLD_RESTORE",
        "PROTOBRIDGE_BINARY",
    ):
        env.pop(key, None)
    report = {
        "release": name,
        "sha256": wanted,
        "bytes": archive.stat().st_size,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "offline": True,
        "hardware_run_performed": False,
        "checks": [],
    }
    with tempfile.TemporaryDirectory(prefix="uni3sim-interconnect-accept-") as work:
        tmp = Path(work)
        report["manifest_files"] = unpack(archive, tmp)
        project = tmp / "Uni3Sim-pro"

        def run(label, argv):
            start = monotonic()
            print(label, flush=True)
            cmd = subprocess.run(argv, cwd=project, env=env, capture_output=True, text=True, check=False)
            if cmd.returncode:
                raise ValueError(label + " failed\n" + (cmd.stdout + cmd.stderr)[-5000:])
            report["checks"].append(
                {"label": label, "seconds": round(monotonic() - start, 3), "exit_code": 0}
            )
            return cmd.stdout + cmd.stderr

        py = ".venv/bin/python"
        cli = [py, "-m", "uni3sim_pro"]
        run("offline source and environment", [sys.executable, "scripts/bootstrap.py"])
        run("fresh C++ packet build", [py, "scripts/build_interconnect.py", "--jobs", str(jobs)])
        log = run("full tests with native packet execution", [py, "-m", "unittest", "discover", "-v"])
        match = re.search(r"Ran (\d+) tests in [^\n]+\s+OK\s*$", log)
        if not match:
            raise ValueError("tests failed or skipped\n" + log[-1000:])
        report["tests"] = int(match.group(1))

        def read(path):
            return json.loads((project / path).read_text())

        if (project / "uni3sim_pro/phasecal_boards.py").exists():
            for sku in ("h20-sxm-141gb","h100-sxm-80gb"):
                node="evidence/phasecal/"+sku
                dest="runs/accept-phasecal-"+sku+".json"
                run("Host Engram TP8 independent-session diagnosis "+sku,[py,"-m","uni3sim_pro.dspark_diagnosis",
                    "--train",node+"/train","--holdout",node+"/holdout","--out",dest])
                if read(dest)!=read(node+"/diagnosis.json"):
                    raise ValueError("phase calibration or independent holdout changed")
            run("Paired TP8 cross-platform comparison",[py,"-m","uni3sim_pro.phasecal_boards","--h20",
                "runs/accept-phasecal-h20-sxm-141gb.json","--h100","runs/accept-phasecal-h100-sxm-80gb.json",
                "--out","runs/accept-phasecal-boards.json"])
            report["phasecal"]=verify_phasecal_boards(read("runs/accept-phasecal-boards.json"),read("evidence/phasecal/boards.json"))
            run("Synthetic request TPOT and throughput window reconciliation",[py,"-m","uni3sim_pro.phasecal_counterexample",
                "--replay","evidence/dspark/tp8.json","--out","runs/accept-counterexample.json"])
            if read("runs/accept-counterexample.json")!=read("evidence/phasecal/original-tp8.json"):
                raise ValueError("synthetic TP8 attribution changed")

        if (project / "uni3sim_pro/dspark_replay.py").exists():
            report["dspark"] = {}
            for tp in (4,8):
                path=f"runs/accept-dspark{tp}.json"
                run(f"1017 DSpark on/off fixed/free TP{tp}", [*cli,"dspark","replay","--world-size",str(tp),
                    "--trace","evidence/dspark/arrivals-and-rounds.json","--budget","16","--cap","4","--out",path])
                report["dspark"][str(tp)] = verify_dspark(read(path),read(f"evidence/dspark/tp{tp}.json"),tp)
            run("1017 scalar probabilistic block verification", [py,"-m","uni3sim_pro.dspark_verifier",
                "--input","config/dspark-block-example.json","--out","runs/accept-block.json"])
            if read("runs/accept-block.json") != read("evidence/dspark/block-verifier.json"):
                raise ValueError("1017 probabilistic verifier output differs")
            cohort = "evidence/dspark/http/"
            run("1017 paired four-session HTTP evidence", [py,"-m","uni3sim_pro.dspark_pair",
                "--off",cohort+"off-observed","--on",cohort+"on-observed",
                "--off-control",cohort+"off-control","--on-control",cohort+"on-control","--out","runs/accept-dspark-http"])
            for artifact in ("trace","replay","comparison"):
                if read(f"runs/accept-dspark-http/{artifact}.json") != read(cohort+f"comparison/{artifact}.json"):
                    raise ValueError("paired DSpark HTTP evidence differs")

        if (project / "uni3sim_pro/ds41_model.py").exists():
            actual, references = [], []
            for tp in (4, 8):
                path = f"runs/ds41-tp{tp}.json"
                run(f"DeepSeek 1017 TP{tp} fixed and free on shared arrivals",
                    [*cli, "ds41", "replay", "--trace", "evidence/ds41/trace.json",
                     "--world-size", str(tp), "--out", path])
                actual.append(read(path))
                references.append(read(f"evidence/ds41/tp{tp}.json"))
            report["ds41"] = verify_ds41_fixtures(actual, references)
            run("DeepSeek 1017 cross-chunk host and device accounting",
                [py, "-m", "scripts.ds41_mechanisms", "--out", "runs/ds41-mechanisms.json"])
            if read("runs/ds41-mechanisms.json") != read("evidence/ds41/mechanisms.json"):
                raise ValueError("1017 cross-chunk logical work differs from the release")
            observed = "evidence/ds41/loopback-observed/"
            run("DeepSeek 1017 CPU HTTP schedule and client comparison",
                [*cli, "ds41", "replay", "--world-size", "8", "--budget", "32",
                 "--cap", "4", "--engram-placement", "device", "--trace", observed + "trace.json",
                 "--client", observed + "client.json", "--out", "runs/ds41-http.json"])
            if read("runs/ds41-http.json") != read(observed + "replay.json"):
                raise ValueError("1017 archived HTTP client comparison differs")

        if (project / "uni3sim_pro/glm_model.py").exists():
            actual, references = [], []
            for tp in (4, 8):
                name = f"tp{tp}.json"
                run(f"GLM text TP{tp} native scheduler and locked schedule",
                    [*cli, "glm", "smoke", "--world-size", str(tp), "--out", "runs/glm-" + name])
                actual.append(read("runs/glm-" + name))
                references.append(read("evidence/glm/" + name))
            report["glm"] = verify_glm_fixtures(actual, references)

        run("multiprocess TP2 journals and paired held-out replay",
            [*cli,"tp2","smoke","--target","h200","--out","runs/accept-tp2"])
        report["tp2"] = verify_tp2_summary(read("runs/accept-tp2/summary.json"),
                                           read("evidence/tp2/summary.json"))
        for target in ("h20-sxm-141gb","h100-sxm-80gb"):
            run(target+" operator holdout, DMA, AllGather and paired replay",
                ["bash","scripts/calibrate-sxm.slurm","smoke",target,"runs/"+target])
        run("compare independently fitted SXM profiles",[*cli,"sxm","compare","--h20","runs/h20-sxm-141gb/sxm-report.json",
            "--h100","runs/h100-sxm-80gb/sxm-report.json","--out","runs/sxm-comparison.json"])
        report["sxm"]=verify_sxm_fixtures(read("runs/sxm-comparison.json"),read("evidence/sxm/fixture-comparison.json"))
        if (project / "evidence/sxm/fixture-selection.json").is_file():
            run("rebuild the uninstrumented-client selection and both mixed-shape models", [
                *cli, "sxm", "select", "--session", "runs/h20-sxm-141gb/sxm-report.json",
                "runs/h100-sxm-80gb/sxm-report.json", "--quantile", "90", "--ttft-ms", "5",
                "--tpot-ms", "5", "--out", "runs/accept-selection.json",
            ])
            selection = read("runs/accept-selection.json")
            if selection != read("evidence/sxm/fixture-selection.json") or selection["hardware_run_performed"]:
                raise ValueError("paired client control or selection evidence differs")
            run("export the common eight-request arrival plan", [
                *cli, "sxm", "workload", "--out", "runs/accept-arrivals.json",
            ])
            if read("runs/accept-arrivals.json") != read("evidence/sxm/paired-workload.json"):
                raise ValueError("paired workload differs")
            for case, scope, rates in (
                ("independent", "independent", ["8"]), ("shared", "shared", ["8"]),
                ("asymmetric", "independent", ["2", "16"]),
            ):
                folder = "runs/accept-cold-" + case
                run("rebuild rank-local KV recovery " + case, [
                    *cli, "simulate", "--cap", "2", "--interconnect", "config/interconnect-h200.json",
                    "--network-backend", "roofline", "--storage", "HBF", "--topology", "cascade",
                    "--cold-links", scope, "--cold-link-gbytes-s", *rates, "--out", folder,
                ])
                reference = read("evidence/sxm/rank-restore/" + case + ".json")
                if read(folder + "/storage.json") != reference["storage"]:
                    raise ValueError("rank-local KV events differ for " + case)
                scores = read(folder + "/scores.json")["inferencex"]
                if any(scores[key] != value for key, value in reference["scores"].items()):
                    raise ValueError("rank-local KV scores differ for " + case)
            report["sxm"].update(mixed_holdout_shapes=9, paired_workload_requests=8,
                                 rank_restore_policies=3, selection_source=selection["source_kind"])
        run("predict a fresh workload from the SXM operator profile",[*cli,"sxm","predict","--profile",
            "runs/h100-sxm-80gb/profile.json","--workload","config/qwen-tp2-plan.json","--out","runs/sxm-new.json"])
        if read("runs/sxm-new.json")["trace"]["endpoint"]!="virtual_engine_zero_delivery":
            raise ValueError("SXM prediction lost the virtual timing endpoint")
        run("H20 cluster plan",["bash","scripts/calibrate-tp2.slurm","plan","h20","runs/accept-h20.json"])
        run("two-worker SSE capture",[*cli,"tp2","transport-smoke","--target","h20","--out","runs/accept-http"])
        if len(read("runs/accept-http/capture.json")["steps"])!=8:
            raise ValueError("unexpected TP2 SSE capture")

        run(
            "native Qwen3-4B TP2",
            [
                *cli,
                "simulate",
                "--interconnect",
                "config/interconnect-h200.json",
                "--network-backend",
                "packet",
                "--out",
                "runs/accept-packet",
            ],
        )
        scores = read("runs/accept-packet/scores.json")
        if scores != read("evidence/interconnect/qwen-packet/scores.json"):
            raise ValueError("native scores diverged")
        graph = read("runs/accept-packet/interconnect.json")
        if graph["kernel_count"] != 296 or len(graph["shapes"]) != 3:
            raise ValueError("native communication graph diverged")
        run("public H200 anchors", [*cli, "fabric", "anchors", "--out", "runs/accept-anchors.json"])
        report["anchor_ns"] = [r["ns"] for r in read("runs/accept-anchors.json")["rows"]]
        if report["anchor_ns"] != [38308, 1353580]:
            raise ValueError("published configuration failed to reproduce")
        run(
            "small-grid full packet audit",
            [
                *cli,
                "fabric",
                "sweep",
                "--run",
                "evidence/interconnect/qwen-roofline",
                "--grid",
                "config/interconnect-grid-small.json",
                "--scope",
                "all",
                "--out",
                "runs/accept-grid",
            ],
        )
        grid = read("runs/accept-grid/summary.json")
        if (
            grid["best"] != read("evidence/interconnect/sweep-small/summary.json")["best"]
            or grid["paired_count"] != 12
        ):
            raise ValueError("packet candidate selection changed")
        run("byte-identical source release", [py, "scripts/package.py", "--out", str(tmp / "rebuilt.zip")])
        if digest(tmp / "rebuilt.zip") != wanted:
            raise ValueError("repackaged archive differs")
        report.update(
            clean_rebuild=True,
            deterministic_repack=True,
            kernel_count=graph["kernel_count"],
            packet_shapes=len(graph["shapes"]),
            grid_paired_count=grid["paired_count"],
        )
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(output, flush=True)


def verify_phasecal_boards(actual,reference):
    if (actual!=reference or actual["world_size"]!=8 or actual["engram_placement"]!="host"
            or actual["hardware_run_performed"] or set(actual["boards"])!={"h20-sxm-141gb","h100-sxm-80gb"}
            or any(set(modes)!={"fixed","free","observed","control"} for modes in actual["boards"].values())):
        raise ValueError("phase calibration evidence or hardware provenance differs")
    return dict(world_size=8,platforms=2,gpu_sessions=0)


def verify_dspark(actual, reference, tp):
    if (actual!=reference or actual["world_size"]!=tp or actual["source_kind"]!="synthetic_fixture"
            or actual["hardware_run_performed"] or actual["revision"]!="08c8657f02291e11b6f6b63e0e16014f8e748518"):
        raise ValueError("DSpark release evidence or provenance differs")
    rolled=0
    for arm in ("off","on"):
        for mode in ("fixed","free"):
            branch=actual[arm][mode]
            if branch["scores"]["inferencex"]["output_tokens"]!=14:
                raise ValueError("DSpark counts speculative tokens as delivered output")
            for rid, events in branch["events"].items():
                output=[]
                for e in events:
                    output.extend(e["committed_ids"])
                    if "kv" in e:
                        kv=e["kv"]
                        if kv["target_after"]!=kv["target_staged"]-kv["target_rolled_back_positions"]:
                            raise ValueError("DSpark rollback watermark differs")
                        if arm=="on" and mode=="fixed":
                            rolled+=kv["target_rolled_back_positions"]
                if output!=branch["output_ids"][rid]:
                    raise ValueError("DSpark per-request token ledger differs")
    if not rolled:
        raise ValueError("DSpark release fixture no longer exercises rollback")
    return dict(committed_tokens=14,rolled_back_positions=rolled,hardware_run_performed=False)


def verify_ds41_fixtures(actual, reference):
    if actual != reference or len(actual) != 2:
        raise ValueError("1017 archived replay differs from the recomputed output")
    for tp, row in zip((4, 8), actual):
        if (row["model"] != "deepseek-ai/DeepSeek-V4.1-Flash-1017"
                or row["revision"] != "08c8657f02291e11b6f6b63e0e16014f8e748518"
                or row["hardware_run_performed"] or row["speculative_tokens"] != 0
                or row["world_size"] != tp or row["tensor_parallel"] != tp
                or row["source_kind"] != "synthetic_fixture"
                or row["workload_sha256"] != actual[0]["workload_sha256"]
                or row["schedule_sha256"] != actual[0]["schedule_sha256"]):
            raise ValueError("1017 provenance, parallelism or paired trace differs")
        for branch, count in (("fixed", 6), ("free", 4)):
            b = row[branch]
            if (len(b["steps"]) != count or b["scores"]["inferencex"]["output_tokens"] != 8
                    or b["phase_accounting"]["scheduled_tokens"] != {"prefill": 17, "decode": 5}):
                raise ValueError("1017 schedule or per-phase token accounting differs")
    return dict(world_sizes=[4, 8], fixed_steps=6, free_steps=4, output_tokens=8,
                hardware_run_performed=False)


def verify_glm_fixtures(actual, reference):
    if (actual != reference or [row["world_size"] for row in actual] != [4, 8]
        or len({row["workload_sha256"] for row in actual}) != 1
        or len({row["schedule_sha256"] for row in actual}) != 1):
        raise ValueError("GLM TP4/8 inputs or archived replay differ")
    for row in actual:
        if (row["model"] != "zai-org/GLM-5.3-Flash" or row["modality"] != "text"
            or row["speculative_tokens"] != 0 or row["hardware_run_performed"]
            or row["source_kind"] != "synthetic_fixture" or row["first_shape_difference"]["index"] != 0):
            raise ValueError("GLM fixture contract or batch divergence differs")
        for branch, count in (("fixed", 6), ("free", 3)):
            if len(row[branch]["steps"]) != count or row[branch]["scores"]["inferencex"]["output_tokens"] != 5:
                raise ValueError("GLM scenario no longer reproduces")
    return dict(world_sizes=[4, 8], fixed_steps=6, free_steps=3, output_tokens=5, gpu_sessions=0)


def verify_sxm_fixtures(actual, reference):
    targets={"h20-sxm-141gb","h100-sxm-80gb"}
    if (actual!=reference or actual["source_kind"]!="synthetic_fixture" or actual["hardware_run_performed"]
        or actual["observed_h100_over_h20"] is not None or set(actual["targets"])!=targets):
        raise ValueError("SXM offline evidence or source classification differs")
    grids = {(r["train_cells"], r["holdout_cells"]) for r in actual["targets"].values()}
    if len(grids) != 1 or next(iter(grids)) not in {(291,157), (303,166)}:
        raise ValueError("unknown or inconsistent SXM grid")
    train, holdout = grids.pop()
    for result in actual["targets"].values():
        if set(result["arms"])!={"on","off"}:
            raise ValueError("incomplete SXM operator or serving evidence")
        for arm in result["arms"].values():
            if set(arm)!={"operators","service_adjusted"} or any(set(m)!={"free","locked_profile"} for m in arm.values()):
                raise ValueError("missing SXM control or replay branch")
    return dict(targets=sorted(targets),train_cells=train,holdout_cells=holdout,hardware_run_performed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    verify(args.archive.resolve(), args.out or args.archive.with_suffix(".validation.json"), args.jobs)
