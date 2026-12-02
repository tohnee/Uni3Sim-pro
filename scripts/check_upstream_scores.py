"""Differential comparison with the original InferenceX reducer and LoadGen C++."""

import argparse
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uni3sim_pro.metrics import score


def compare(trace):
    source=ROOT/"sources/reference-scorers"
    metrics=runpy.run_path(str(source/"inferencex_metrics.py"))["calculate_metrics"]
    inp, outputs, native = [], [], []
    final_id=trace["final_query_id"]
    ordered=[r for r in trace["requests"] if r["id"]!=final_id]+[r for r in trace["requests"] if r["id"]==final_id]
    for r in ordered:
        choices=r["chunks"]
        n=sum(k for _,k in choices)
        if r["status"]!="ok" or n<2 or not choices:
            raise ValueError("differential fixture requires complete streaming events and at least two tokens")
        first=r.get("infx_first_choice_ns",choices[0][0])
        last=r.get("infx_last_choice_ns",choices[-1][0])
        inp.append(("",r["input_tokens"],n))
        outputs.append(SimpleNamespace(success=True,output_tokens=n,ttft=(first-r["issue_ns"])/1e9,
                        latency=(last-r["issue_ns"])/1e9,itl=[(y[0]-x[0])/1e9 for x,y in zip(choices,choices[1:])]))
        native.append(f'{r["scheduled_ns"]} {r.get("loadgen_first_token_ns",choices[0][0])} {r["complete_ns"]} {n}')
    start=trace["window_start_ns"]
    inf,_=metrics(inp,outputs,(trace["window_end_ns"]-start)/1e9,None,[],[90,99],{})
    actual={"output_tok_s":float(inf.output_throughput)}
    for q, ttft in inf.percentiles_ttft_ms:
        actual[f"p{q}_ttft_ns"]=float(ttft)*1e6
    for q, tpot in inf.percentiles_tpot_ms:
        actual[f"p{q}_tpot_ns"]=float(tpot)*1e6
    inf_score=score(trace,"inferencex")
    if any(not math.isclose(v,inf_score[k],abs_tol=1e-6) for k,v in actual.items()):
        raise ValueError("InferenceX reduction disagrees with project scorer")

    loadgen=source/"loadgen"
    with tempfile.TemporaryDirectory() as scratch:
        tmp=Path(scratch)
        (tmp/"mlperf_conf.h").write_text('const char* mlperf_conf = '+json.dumps((loadgen/"mlperf.conf").read_text())+';\n')
        binary=tmp/"score"
        units=["results.cc","logging.cc","early_stopping.cc","test_settings_internal.cc","utils.cc"]
        subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O1","-pthread","-I",str(tmp),
                        "-I",str(loadgen),str(ROOT/"scripts/loadgen_score.cc"),*(str(loadgen/u) for u in units),
                        "-o",str(binary)],check=True)
        header=f'{len(ordered)} {start} {ordered[-1]["complete_ns"]}'
        proc=subprocess.run([str(binary)],input="\n".join([header,*native])+"\n",
                            text=True,capture_output=True,check=True,timeout=30)
    fields={}
    for line in proc.stdout.splitlines():
        if ":" in line:
            key,val=line.split(":",1)
            fields[key.strip()]=val.strip()
    official={"output_tok_s":float(fields["Completed tokens per second"]),
              "p99_ttft_ns":int(fields["99.00 percentile first token latency (ns)"]),
              "p99_tpot_ns":int(fields["99.00 percentile time to output token (ns)"])}
    ours=score(trace,"mlperf-server")
    if not math.isclose(official["output_tok_s"],ours["output_tok_s"],abs_tol=0.0051) or any(
            official[k]!=ours[k] for k in ("p99_ttft_ns","p99_tpot_ns")):
        raise ValueError("LoadGen callback accounting disagrees with project scorer")
    return {"passed":True,"inferencex":actual,"loadgen":official,
            "qualification":"fixed virtual timestamps; native metric functions, no SUT accuracy or compliant run"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=compare(json.loads(a.trace.read_text()))
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(data,indent=2)+"\n")
    print(a.out)
