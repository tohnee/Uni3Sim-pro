"""Physical board contracts. Catalog peaks are descriptive and never enter the timing fit."""

import json
import re
from pathlib import Path

CATALOG = json.loads((Path(__file__).resolve().parents[1] / "config/sxm-targets.json").read_text())
TP_TARGETS = ("h20", "h200", *CATALOG)


def matches_family(name, target):
    family = CATALOG.get(target, {}).get("family", target)
    return (
        target in TP_TARGETS
        and re.search(r"(?<![a-z0-9])" + family + r"(?![a-z0-9])", name.lower()) is not None
    )


def verify_board(target, device, architecture):
    spec = CATALOG[target]
    capacity = device["memory_bytes"]
    # Capacity cross-check covers decimal/binary labeling and driver-reserved memory.
    # The PCI product ID independently distinguishes PCIe, SXM, NVL and the 96 GB H20.
    if (
        not matches_family(device["name"], target)
        or str(architecture.get("pci_device_id", "")).lower() != spec["pci_device_id"]
        or architecture.get("compute_capability") != spec["compute_capability"]
        or not spec["nominal_gb"] * 10**9 * 0.95 <= capacity <= spec["nominal_gb"] * 2**30 * 1.03
    ):
        raise ValueError(f"GPU name, PCI product ID, capacity or compute capability disagrees with {target}")
    return spec
