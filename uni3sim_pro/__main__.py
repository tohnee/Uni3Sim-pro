"""Command-line interface for experiments, frozen replays and storage transactions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .hierarchy import Hierarchy
from .locked import first_difference, reprice
from .metrics import score, validate
from .reference import verify
from .replay import extract
from .storage import DEFAULT_CATALOG, Device, catalog


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(f.name,path)


def scores(trace):
    validate(trace)
    report = {}
    for profile in ("inferencex","mlperf-server","mlperf-offline"):
        try:
            report[profile] = score(trace,profile)
        except ValueError as exc:
            report[profile] = {"available":False, "reason":str(exc), "official_result":False}
    return report


def simulate(a):
    repo = a.upstream.resolve()
    out = a.out.resolve()
    if out.exists():
        raise ValueError(f"run directory already exists: {out}; choose a new --out")
    if not (repo/"build/lru_sim.so").is_file():
        raise ValueError("run python scripts/prepare.py to restore and build the upstream source")
    if a.cap < 1 or a.cold_tokens < 1:
        raise ValueError("cap and cold tokens must be positive")
    workload = (a.workload or repo/"configs/evaluation/experiments/cpu_qwen3_example_workload.json").resolve()
    w = read(workload)
    lengths = dict(zip(w["request_ids"], zip(w["prompt_lengths"], [w["workload"]["output_len"]]*len(w["request_ids"])),strict=True))
    if len(lengths) != len(w["request_ids"]) or w["sampling"]["min_tokens"] != w["sampling"]["max_tokens"]:
        raise ValueError("expected unique requests and fixed output lengths in the v1 workload")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp)/"run"
        staging.mkdir()
        raw = Path(tmp)/"raw"
        raw.mkdir()
        env = os.environ.copy()
        env.pop("UNI3SIM_PRO_COLD_RESTORE",None)
        env.pop("UNI3SIM_PRO_FABRIC_CONFIG",None)
        if (a.network_backend or a.packet_binary) and not a.interconnect:
            raise ValueError("--network-backend and --packet-binary require --interconnect")
        if a.interconnect:
            from dataclasses import asdict
            from .fabric import Fabric
            from .fabric_native import default_binary, report
            design=Fabric(**read(a.interconnect))
            mode=a.network_backend or "surrogate"
            if a.packet_binary and mode!="packet":
                raise ValueError("--packet-binary requires the packet backend")
            journal=Path(tmp)/"shapes.jsonl"
            spec=Path(tmp)/"fabric.json"
            binary=(a.packet_binary or default_binary()).resolve() if mode=="packet" else None
            save(spec,dict(backend=mode,design=asdict(design),journal=str(journal),binary=str(binary) if binary else None,
                           seed=a.network_seed))
            env["UNI3SIM_PRO_FABRIC_CONFIG"]=str(spec)
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH","")
        env["PYTHONPATH"] = os.pathsep.join((str(repo), str(ROOT)))
        env["MPLCONFIGDIR"] = str(Path(tmp)/"mpl")
        if a.storage:
            config = {"medium":a.storage, "topology":a.topology, "policy":a.policy,
                      "tensor_parallel":2 if a.interconnect else 1, "link_scope":a.cold_links,
                      "link_gbytes_s":a.cold_link_gbytes_s,
                      "catalog":str(a.catalog.resolve()), "cold_tokens":a.cold_tokens,
                      "model":read(repo/"configs/model/qwen3-4b.json"), "element_bytes":2,
                      "journal":str(staging/"storage.json"), "request_ids":list(lengths),
                      "prompt_lengths":{key: lengths[key][0] for key in lengths}}
            spec = Path(tmp)/"cold.json"
            save(spec,config)
            env["UNI3SIM_PRO_COLD_RESTORE"] = str(spec)
        subprocess.run([sys.executable,str(ROOT/"scripts/run_upstream.py"),str(raw),str(a.cap),str(workload)],
                       cwd=repo,env=env,check=True)
        result = read(raw/"result.json")
        trace = extract(result,lengths)
        save(staging/"trace.json",trace)
        save(staging/"scores.json",scores(trace))
        save(staging/"workload.json",w)
        if a.interconnect:
            save(staging/"interconnect.json",report(result,design,mode,journal,a.network_seed))
        save(staging/"run.json",{"model":"Qwen3-4B", "dtype":result["model_compute_dtype"],
             "cpu_backend":result["backend"], "timing_status":result["performance_timing_status"],
             "steps":result["num_steps"], "kernel_calls":result["num_kernel_calls"],"max_requests":a.cap,
             "workload_sha256":hashlib.sha256(workload.read_bytes()).hexdigest(),
             "source_commits":{k:v["commit"] for k,v in read(ROOT/"sources/lock.json").items()},
             "patch_sha256":hashlib.sha256((ROOT/"patches/cold-restore.patch").read_bytes()).hexdigest(),
             "mode": "free_scheduler", "storage":a.storage,"topology":a.topology if a.storage else None,
             "policy":a.policy if a.storage else None,"cold_tokens":a.cold_tokens if a.storage else None,
             "catalog_sha256":hashlib.sha256(a.catalog.read_bytes()).hexdigest() if a.storage else None,
             "source_artifact":trace["source_artifact"]})
        if a.interconnect:
            meta=read(staging/"run.json")
            meta.update(interconnect_backend=mode,hardware="nvidia_h200",tensor_parallel=2,
                        interconnect_patch_sha256=hashlib.sha256((ROOT/"patches/interconnect.patch").read_bytes()).hexdigest())
            save(staging/"run.json",meta)
        if a.storage:
            if not (staging/"storage.json").exists():
                raise ValueError("upstream did not execute the storage hook")
            save(staging/"media.json",read(a.catalog))
        if a.keep_raw:
            raw.rename(staging/"upstream-result")
        staging.rename(out)
    print(out)


def memrun(a):
    profiles = catalog(a.catalog)
    data = read(a.input)
    device = Device(profiles[a.medium])
    results = [device.access(op["op"],op["addr"],op["bytes"],op["at_ns"]) for op in data]
    return {"medium":a.medium,"calibration":"uncalibrated_research_scenario", "transactions":results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="command",required=True)
    from . import calibration_cli, ds41_cli, dspark_replay, fabric_cli, glm_cli, sxm_cli, tp2_cli
    calibration_cli.configure(commands)
    fabric_cli.configure(commands)
    tp2_cli.configure(commands)
    sxm_cli.configure(commands)
    glm_cli.configure(commands)
    from . import qwen4_cli
    ds41_cli.configure(commands)
    qwen4_cli.configure(commands)
    dspark_replay.configure(commands)
    sim=commands.add_parser("simulate",help="run the pinned Qwen3-4B CPU simulation")
    sim.add_argument("--upstream",type=Path,default=ROOT/"upstream/uni3sim")
    sim.add_argument("--cap",type=int,default=2)
    sim.add_argument("--workload",type=Path)
    sim.add_argument("--interconnect",type=Path,help="H200 TP2 fabric JSON; keeps the original TP1 default")
    sim.add_argument("--network-backend",choices=("roofline","surrogate","packet"))
    sim.add_argument("--packet-binary",type=Path)
    sim.add_argument("--network-seed",type=int,default=1)
    sim.add_argument("--keep-raw",action="store_true")
    sim.add_argument("--storage",choices=catalog().keys())
    sim.add_argument("--cold-links", choices=("independent","shared"), default="independent",
                     help="rank-local paths or a common FIFO uplink for cold restores")
    sim.add_argument("--cold-link-gbytes-s", type=float, nargs="+",
                     help="explicit uplink GB/s, one shared rate or one per independent rank")
    sim.add_argument("--topology",choices=["peer","cascade"],default="peer")
    sim.add_argument("--policy",choices=["once","each-decode"],default="once")
    sim.add_argument("--cold-tokens",type=int,default=4)
    sim.add_argument("--catalog",type=Path,default=DEFAULT_CATALOG)
    sub={"simulate":sim}
    for name,options in {"replay":("trace",),"locked":("trace","costs"),"compare":("left","right"),
                         "memory":("input",),"supply":(),"reference":()}.items():
        tool=sub[name]=commands.add_parser(name)
        for key in options:
            tool.add_argument("--"+key,type=Path,required=True)
    for tool in sub.values():
        tool.add_argument("--out",type=Path,required=True)
    for name in ("memory","supply"):
        sub[name].add_argument("--medium",required=True,choices=catalog().keys())
        sub[name].add_argument("--catalog",type=Path,default=DEFAULT_CATALOG)
    supply=sub["supply"]
    supply.add_argument("--mode",required=True,choices=["direct","promote","restore","joint"])
    supply.add_argument("--topology",choices=["peer","cascade"],default="peer")
    supply.add_argument("--address",type=int,default=0)
    supply.add_argument("--bytes",type=int,default=8192)
    supply.add_argument("--hot-bytes",type=int,default=0)
    a=p.parse_args()
    if a.command=="dspark":
        dspark_replay.execute(a)
        return
    if a.command=="qwen4":
        qwen4_cli.execute(a)
        return
    if a.command=="ds41":
        ds41_cli.execute(a)
        return
    if a.command=="glm":
        glm_cli.execute(a)
        return
    if a.command=="sxm":
        sxm_cli.execute(a)
        return
    if a.command=="tp2":
        tp2_cli.execute(a)
        return
    if a.command=="fabric":
        fabric_cli.execute(a)
        return
    if a.command=="calibration":
        calibration_cli.execute(a)
        return
    if a.command=="simulate":
        simulate(a)
        return
    if a.command=="reference":
        data=verify(ROOT/"research")
    elif a.command=="memory":
        data=memrun(a)
    elif a.command=="supply":
        h=Hierarchy(a.medium,a.topology,catalog(a.catalog))
        data=h.supply(a.mode,a.address,a.bytes,0,hot_bytes=a.hot_bytes)
    elif a.command=="locked":
        data=reprice(read(a.trace),read(a.costs))
    elif a.command=="compare":
        data=first_difference(read(a.left),read(a.right))
    else:
        data=scores(read(a.trace))
    save(a.out,data)
    print(a.out)


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as e:
        raise SystemExit(str(e))
