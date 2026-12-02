"""KV supply paths. Returned events use one absolute virtual nanosecond clock."""

from math import ceil

from .metrics import integer
from .storage import Device, catalog, numeric


def kv_bytes_per_token(model, element_bytes):
    elements = (integer(model["num_hidden_layers"], "layers", 1)
                * integer(model["num_key_value_heads"], "KV heads", 1)
                * integer(model["head_dim"], "head dimension", 1))
    return 2 * elements * integer(element_bytes, "element bytes", 1)


class Hierarchy:
    def __init__(self, medium, topology, profiles=None, bridge_GB_s=128, bridge_latency_ns=30):
        if topology not in {"peer", "cascade"}:
            raise ValueError("unknown topology")
        p = profiles if profiles is not None else catalog()
        self.source_name = medium
        self.source = Device(p[medium])
        self.hot = Device(p["HBM"])
        self.backing = Device(p["DDR"])
        self.cascade = topology == "cascade"
        self.bridge_rate = numeric(bridge_GB_s, "bridge GB/s")
        self.bridge_latency = integer(bridge_latency_ns, "bridge latency")
        self.bridge_free = self.copy_free = 0
        self.resident = {}

    def supply(self, mode, address, size, at_ns, *, hot_bytes=0, force=False):
        integer(address, "address")
        integer(size, "size", 1)
        integer(at_ns, "issue time")
        integer(hot_bytes, "hot bytes")
        if mode not in {"direct", "promote", "restore", "joint"} or hot_bytes > size:
            raise ValueError("invalid supply plan")
        if hot_bytes and mode != "joint":
            raise ValueError("only a joint supply has a hot partition")
        promoting = mode in {"promote", "restore"}
        src = self.backing if mode == "restore" else self.source
        source_name = "DDR" if mode == "restore" else self.source_name
        key = (source_name, address, size)
        if promoting and key in self.resident and not force:
            return {"end_ns": max(at_ns, self.resident[key]), "events": []}

        issue = max(at_ns, self.copy_free) if promoting else at_ns
        if hot_bytes:
            self.hot._check("read", address, hot_bytes, issue)
        if size > hot_bytes:
            src._check("read", address + hot_bytes, size-hot_bytes, issue)
        if promoting and address + size > self.hot.capacity:
            raise ValueError("destination region outside HBM")
        events = []
        if hot_bytes:
            r = self.hot.access("read", address, hot_bytes, issue)
            events.append(dict(r, medium="HBM", operation="read", address=address))
        if size > hot_bytes:
            offset, length = address + hot_bytes, size - hot_bytes
            r = src.access("read", offset, length, issue)
            events.append(dict(r, medium=source_name, operation="read", address=offset))
            ready = r["end_ns"]
            if self.cascade:
                start = max(ready, self.bridge_free)
                ready = start + self.bridge_latency + ceil(length / self.bridge_rate)
                self.bridge_free = ready
                events.append(dict(medium="bridge", operation="forward", address=offset,
                                   issue_ns=start, end_ns=ready, requested_bytes=length))
            if promoting:
                r = self.hot.access("write", address, size, ready)
                events.append(dict(r, medium="HBM", operation="write", address=address))
                self.copy_free = self.resident[key] = r["end_ns"]
        return {"events": events, "end_ns": max(e["end_ns"] for e in events)}
