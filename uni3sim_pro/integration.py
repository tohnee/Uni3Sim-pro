"""Opt-in cold KV staging barrier for the depth-one, device-only upstream scheduler."""

import json
from heapq import heappop, heappush
from pathlib import Path

from .hierarchy import Hierarchy, TransferLink, kv_bytes_per_token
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
        self.tp = integer(cfg.get("tensor_parallel", 1), "tensor parallel", 1)
        if cfg["model"]["num_key_value_heads"] % self.tp:
            raise ValueError("cold restore requires equally sharded KV heads")
        self.rank_bytes = self.geometry // self.tp
        self.scope = cfg.get("link_scope", "independent")
        rates = cfg.get("link_gbytes_s") or [128]
        if self.scope not in {"independent", "shared"} or len(rates) not in (1, self.tp):
            raise ValueError("expected a common link rate or one rate per independent owner")
        if self.scope == "shared" and len(rates) != 1:
            raise ValueError("a shared link has one bandwidth")
        shared = TransferLink(rates[0], name="shared") if self.scope == "shared" else None
        profiles = catalog(cfg.get("catalog"))
        self.paths = []
        for rank in range(self.tp):
            link = shared
            if link is None and (self.topology == "cascade" or cfg.get("link_gbytes_s")):
                link = TransferLink(rates[rank % len(rates)], name=f"rank-{rank}")
            self.paths.append(Hierarchy(self.medium, self.topology, profiles, link=link))
        self.report_file = Path(cfg["journal"])
        self.transfers = []
        self.regions = {}
        next_address = 0
        for key in cfg["request_ids"]:
            prompt_length = integer(cfg["prompt_lengths"][key], "prompt length")
            prefix_tokens = min(token_limit, prompt_length)
            self.regions[key] = (next_address, prefix_tokens)
            region_bytes = prefix_tokens * self.rank_bytes
            next_address += ((region_bytes + 4095) // 4096) * 4096

    def ready(self, step, start_s):
        origin = round(start_s * 1e9)
        end = origin
        tasks = []
        for request in step.schedule.requests:
            if request.phase != "decode":
                continue
            key = request.request_id
            addr, prefix_tokens = self.regions[key]
            n = min(prefix_tokens, request.computed_tokens)
            if not n:
                continue
            tasks.append((key, addr, n * self.rank_bytes))

        # Each owner has one copy engine. Arbitrate a shared uplink by the
        # actual completion of its source reads, including later requests.
        queue = []
        def issue(rank, index):
            nonlocal end
            while index < len(tasks):
                _, addr, size = tasks[index]
                pending = self.paths[rank].prepare_promotion("promote", addr, size, origin,
                                                            self.policy == "each-decode")
                if pending["events"]:
                    heappush(queue, (pending["end_ns"], rank, index, pending))
                    break
                end = max(end, pending["end_ns"])
                index += 1

        for rank in range(self.tp):
            issue(rank, 0)
        while queue:
            _, rank, index, pending = heappop(queue)
            key, addr, size = tasks[index]
            result = self.paths[rank].finish_promotion(addr, size, pending)
            self.transfers.append(dict(request_id=key, step_id=step.schedule.step_id, rank=rank,
                                       address=addr, bytes=size, issued_ns=origin, **result))
            end = max(end, result["end_ns"])
            issue(rank, index + 1)
        return max(start_s, end / 1e9)

    def finish(self):
        data = {"schema": 1, "calibration": "uncalibrated_research_scenario",
                "medium": self.medium, "topology": self.topology, "policy": self.policy,
                "tensor_parallel": self.tp, "link_scope": self.scope,
                "kv_bytes_per_token": self.geometry, "kv_bytes_per_token_per_rank": self.rank_bytes,
                "transfers": self.transfers}
        self.report_file.write_text(json.dumps(data, indent=2) + "\n")
