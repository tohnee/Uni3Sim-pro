"""Opt-in cold KV staging barrier for the depth-one, device-only upstream scheduler."""

import json
from pathlib import Path

from .hierarchy import Hierarchy, kv_bytes_per_token
from .metrics import integer
from .storage import catalog


class ColdRestore:
    def __init__(self, config_path):
        cfg = json.loads(Path(config_path).read_text())
        self.geometry = kv_bytes_per_token(cfg["model"], cfg["element_bytes"])
        token_limit = integer(cfg["cold_tokens"], "cold prefix tokens", 1)
        self.medium = cfg["medium"]
        self.topology = cfg["topology"]
        self.policy = cfg["policy"]
        if self.policy not in {"once", "each-decode"}:
            raise ValueError("unknown cold staging policy")
        self.hierarchy = Hierarchy(self.medium, self.topology, catalog(cfg.get("catalog")))
        self.report_file = Path(cfg["journal"])
        self.transfers = []
        self.regions = {}
        next_address = 0
        for key in cfg["request_ids"]:
            prompt_length = integer(cfg["prompt_lengths"][key], "prompt length")
            prefix_tokens = min(token_limit, prompt_length)
            self.regions[key] = (next_address, prefix_tokens)
            region_bytes = prefix_tokens * self.geometry
            next_address += ((region_bytes + 4095) // 4096) * 4096

    def ready(self, step, start_s):
        origin = round(start_s * 1e9)
        end = origin
        for request in step.schedule.requests:
            if request.phase != "decode":
                continue
            key = request.request_id
            addr, prefix_tokens = self.regions[key]
            n = min(prefix_tokens, request.computed_tokens)
            if not n:
                continue
            size = n * self.geometry
            result = self.hierarchy.supply("promote", addr, size, origin, force=self.policy == "each-decode")
            end = max(end, result["end_ns"])
            if result["events"]:
                self.transfers.append(dict(request_id=key, step_id=step.schedule.step_id,
                                           address=addr, bytes=size, issued_ns=origin, **result))
        return max(start_s, end / 1e9)

    def finish(self):
        data = {"schema": 1, "calibration": "uncalibrated_research_scenario",
                "medium": self.medium, "topology": self.topology, "policy": self.policy,
                "kv_bytes_per_token": self.geometry, "transfers": self.transfers}
        self.report_file.write_text(json.dumps(data, indent=2) + "\n")
