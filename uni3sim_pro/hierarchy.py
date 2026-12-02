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
    def __init__(self, medium, topology, profiles=None, bridge_GB_s=128, bridge_latency_ns=30, *, link=None):
        if topology not in {"peer", "cascade"}:
            raise ValueError("unknown topology")
        p = profiles if profiles is not None else catalog()
        self.source_name = medium
        self.source = Device(p[medium])
        self.hot = Device(p["HBM"])
        self.backing = Device(p["DDR"])
        self.link = link if link is not None else (TransferLink(bridge_GB_s, bridge_latency_ns) if topology == "cascade" else None)
        self.copy_free = 0
        self.resident = {}

    def prepare_promotion(self, mode, address, size, at_ns, force):
        src = self.backing if mode == "restore" else self.source
        name = "DDR" if mode == "restore" else self.source_name
        key = (name, address, size)
        if key in self.resident and not force:
            return {"events": [], "end_ns": max(at_ns, self.resident[key])}
        if address + size > self.hot.capacity:
            raise ValueError("destination region outside HBM")
        read = src.access("read", address, size, max(at_ns, self.copy_free))
        return {"events": [dict(read, medium=name, operation="read", address=address)], "end_ns": read["end_ns"]}

    def finish_promotion(self, address, size, pending):
        events = pending["events"]
        if not events:
            return pending
        ready = pending["end_ns"]
        if self.link:
            events.append(self.link.transfer(address, size, ready))
            ready = events[-1]["end_ns"]
        write = self.hot.access("write", address, size, ready)
        events.append(dict(write, medium="HBM", operation="write", address=address))
        self.copy_free = self.resident[events[0]["medium"], address, size] = write["end_ns"]
        return {"events": events, "end_ns": write["end_ns"]}

    def supply(self, mode, address, size, at_ns, *, hot_bytes=0, force=False):
        integer(address, "address")
        integer(size, "size", 1)
        integer(at_ns, "issue time")
        integer(hot_bytes, "hot bytes")
        if mode not in {"direct", "promote", "restore", "joint"} or hot_bytes > size:
            raise ValueError("invalid supply plan")
        if hot_bytes and mode != "joint":
            raise ValueError("only a joint supply has a hot partition")
        if mode in {"promote", "restore"}:
            pending = self.prepare_promotion(mode, address, size, at_ns, force)
            return self.finish_promotion(address, size, pending)
        issue = at_ns
        if hot_bytes:
            self.hot._check("read", address, hot_bytes, issue)
        if size > hot_bytes:
            self.source._check("read", address + hot_bytes, size-hot_bytes, issue)
        events = []
        if hot_bytes:
            r = self.hot.access("read", address, hot_bytes, issue)
            events.append(dict(r, medium="HBM", operation="read", address=address))
        if size > hot_bytes:
            offset, length = address + hot_bytes, size - hot_bytes
            r = self.source.access("read", offset, length, issue)
            events.append(dict(r, medium=self.source_name, operation="read", address=offset))
            if self.link:
                events.append(self.link.transfer(offset, length, r["end_ns"]))
        return {"events": events, "end_ns": max(e["end_ns"] for e in events)}


class TransferLink:
    """A single directed FIFO resource, optionally shared across rank-local hierarchies."""
    def __init__(self, gbytes_s, latency_ns=30, name=None):
        self.rate = numeric(gbytes_s, "bridge GB/s")
        self.latency = integer(latency_ns, "bridge latency")
        self.name = name
        self.free_ns = 0

    def transfer(self, address, size, ready_ns):
        start = max(ready_ns, self.free_ns)
        self.free_ns = start + self.latency + ceil(size / self.rate)
        event = dict(medium="bridge", operation="forward", address=address,
                     issue_ns=start, end_ns=self.free_ns, requested_bytes=size)
        if self.name is not None:
            event["resource"] = self.name
        return event
