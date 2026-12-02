"""Build the pinned native packet simulator outside its source tree."""

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.jobs < 1:
        p.error("jobs must be positive")
    cmake = shutil.which("cmake")
    if not cmake:
        p.error("CMake >=3.20 is required (e.g. pip install cmake ninja in a build environment)")
    src = ROOT / "upstream/uni3sim/third_party/protobridge"
    if not (src / "scratch/gpu-cluster-sim.cc").is_file():
        p.error("run scripts/bootstrap.py first")
    build = ROOT / "runs/protobridge-build"
    out = ROOT / "runs/protobridge-bin"
    generator = ["-G", "Ninja"] if shutil.which("ninja") and not (build / "CMakeCache.txt").exists() else []
    subprocess.run(
        [
            cmake,
            "-S",
            str(src),
            "-B",
            str(build),
            *generator,
            "-DNS3_ENABLED_MODULES=gpu-cluster",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DNS3_OUTPUT_DIRECTORY={out}",
            "-DNS3_TESTS=OFF",
            "-DNS3_EXAMPLES=OFF",
            "-DNS3_WARNINGS_AS_ERRORS=OFF",
        ],
        check=True,
    )
    subprocess.run(
        [cmake, "--build", str(build), "--target", "scratch_gpu-cluster-sim", "--parallel", str(a.jobs)],
        check=True,
    )
    print(next((out / "scratch").glob("*gpu-cluster-sim*")))


if __name__ == "__main__":
    main()
