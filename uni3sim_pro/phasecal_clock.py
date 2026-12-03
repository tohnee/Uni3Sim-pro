"""Identify the boot clock shared by local clients, engine and worker processes."""

import os
import platform
import subprocess
from functools import lru_cache
from pathlib import Path
from uuid import UUID


@lru_cache(maxsize=16)
def clock_domain(session_id=None):
    if platform.system() == "Linux":
        return str(UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
    if platform.system() == "Darwin":
        # The desktop sandbox can block sysctl. Fixture processes are spawned by
        # a single launcher on the same Mac and carry its generated session ID.
        boot = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"],
            text=True,
            capture_output=True,
            check=False,
        )
        if boot.returncode == 0:
            return str(UUID(boot.stdout.strip()))
        local = session_id or os.environ.get("UNI3SIM_DS41_SESSION_ID")
        if local:
            return "darwin-loopback:" + local
    raise RuntimeError("phase calibration requires a same-boot monotonic clock")
