"""Two local HTTP services, eight synthetic rank processes and real journal analysis."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from shlex import quote

ROOT = Path(__file__).resolve().parents[1]


def portable(folder):
    """Prepare a compact synthetic archive by masking local paths and the host boot ID."""
    if json.loads((folder / "comparison.json").read_text())["hardware_run_performed"]:
        raise ValueError("portable rewriting is only for CPU fixtures")
    launch = folder / "launch.json"
    report = json.loads(launch.read_text())
    clocks = set()
    for mode in ("control", "observed"):
        client = json.loads((folder / mode / "client.json").read_text())
        clocks.add(client["clock_domain"])
        argv = report[mode]["serve_argv"]
        argv[0] = "<service-python>"
        argv[argv.index("serve") + 1] = "<snapshot>"
    launch.write_text(json.dumps(report, indent=2) + "\n")
    for f in folder.rglob("*.json*"):
        s = f.read_text()
        for domain in clocks:
            s = s.replace(domain, "cpu-loopback-host")
        if f.name == "replay.json":
            s = json.dumps(json.loads(s), separators=(",", ":")) + "\n"
        f.write_text(s)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("ds41", "qwen4"))
    p.add_argument("out", type=Path)
    p.add_argument("--control-first", action="store_true")
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--portable", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        server = Path(tmp) / "loopback"
        server.write_text(
            "#!/bin/bash\nset -eu\nshift 2\nexec "
            + quote(sys.executable)
            + f' -m tests.glm_loopback_server --family {a.family} "$@"\n'
        )
        server.chmod(0o755)
        env = dict(os.environ)
        env["SIM_PYTHON"] = sys.executable
        env[f"{a.family.upper()}_PYTHON"] = str(server)
        subprocess.run(
            [
                "bash",
                "scripts/unified-hopper.slurm",
                a.family,
                "h20-sxm-141gb",
                "8",
                str(a.out.resolve()),
                "--rank-capture",
                "--startup-timeout",
                "30",
                "--plan",
                "config/rank-smoke-plan.json",
                *(["--warmup"] if a.warmup else []),
                *(["--control-first"] if a.control_first else []),
            ],
            check=True,
            cwd=ROOT,
            env=env,
        )
    if a.portable:
        portable(a.out)


if __name__ == "__main__":
    main()
