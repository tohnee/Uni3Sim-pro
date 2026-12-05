"""Price synchronous batches with explicit state dependencies on a shared calendar."""

from dataclasses import asdict
from functools import lru_cache
from math import ceil, isfinite

from .fabric import REV, Fabric, Operation, estimate
from .fabric_timeline import timeline
from .metrics import integer

FIELDS = ("flops", "hbm_bytes", "host_bytes", "logical_tx_bytes")
RESOURCES = {
    "gpu": {"kind": "compute"},
    "host": {"kind": "compute"},
    "fabric": {"kind": "fabric"},
}


def message_backend(spec):
    """Build a reusable price function for isolated collective invocations."""
    if spec is None:
        return {"backend": "bandwidth"}, None
    if isinstance(spec, dict) and spec.get("backend") == "tp8_sizes":
        if set(spec) != {"backend", "prices"} or not isinstance(spec["prices"], list):
            raise ValueError("expected exact TP8 prices")
        lookup = {}
        group = tuple(range(8))
        for row in spec["prices"]:
            key = (row["kind"], integer(row["input_bytes"], "message size", 1))
            if key[0] not in ("all_reduce", "all_gather") or key in lookup:
                raise ValueError("unknown or duplicate TP8 price")
            lookup[key] = integer(row["ns"], "group duration", 1)
        return (
            spec,
            lambda op: (
                lookup.get((op.kind, op.payload_bytes)) if op.ranks == group else None
            ),
        )
    if not isinstance(spec, dict) or set(spec) - {"design", "backend", "seed"}:
        raise ValueError(
            "expected a message model with backend, design and optional seed"
        )
    backend = spec.get("backend")
    if backend not in ("baseline", "surrogate", "packet"):
        raise ValueError("unknown message backend")
    design = Fabric(**spec.get("design", {}))
    info = {"backend": backend, "design": asdict(design), "source_commit": REV}
    if backend == "packet":
        from .fabric_native import default_binary
        from .packet import PacketEngine

        engine = PacketEngine(default_binary())
        seed = integer(spec.get("seed", 1), "seed", 1)
        info.update(binary_sha256=engine.binary_sha256, seed=seed)
        return info, lambda op: engine.run(op, design, seed)["ns"]
    return info, lru_cache(maxsize=8192)(lambda op: estimate(op, design, backend))


class StateTimeline:
    """One instance per replay branch. Each batch drains before the next begins."""

    def __init__(self, world, rates):
        self.world = integer(world, "world size", 1)
        self.rates = dict(rates)
        for k in (
            "compute_tflops",
            "hbm_gbytes_s",
            "host_gbytes_s",
            "link_gbytes_s",
            "step_launch_ns",
        ):
            v = self.rates.get(k)
            if (
                type(v) not in (int, float)
                or not isfinite(v)
                or (v < 0 if k == "step_launch_ns" else v <= 0)
            ):
                raise ValueError(f"invalid rate or launch cost {k}")
        self.index = 0
        self.writers = {}
        self.message_price = None

    def new_step(self):
        return StepGraph(self)

    def price(self, op):
        if self.message_price:
            value = self.message_price(op)
            if value is not None:
                return value
        senders = 1 if op.kind in ("remote_read", "send_recv") else len(op.ranks)
        return ceil(op.logical_tx_bytes / (senders * self.rates["link_gbytes_s"]))


class StepGraph:
    def __init__(self, engine):
        self.engine = engine
        self.index = engine.index
        self.nodes = {}
        self.writers = engine.writers.copy()
        self.readers = {}

    def _references(self, refs):
        result = {}
        for ref in refs:
            rid, state, owner, rank, version = ref
            if not all(isinstance(x, str) and x for x in (rid, state)):
                raise ValueError("state identity requires a request ID and state name")
            integer(owner, "owner layer", -1)
            integer(rank, "replica rank", -1)
            if rank >= self.engine.world:
                raise ValueError("replica outside TP group")
            key = (rid, state, owner, rank)
            if key in result:
                raise ValueError(f"repeated state key {key}")
            result[key] = integer(version, "state version")
        return result

    def _bind(self, event_id, reads, writes, deps):
        for state, version in reads.items():
            current = self.writers.get(state)
            if current is None or current[0] != version:
                raise ValueError(
                    f"unpublished or stale state {state} at version {version}"
                )
            deps[current[1]] = None
        for state, version in writes.items():
            old = self.writers.get(state)
            if old:
                if version <= old[0]:
                    raise ValueError(f"non-increasing version of {state}")
                deps[old[1]] = None
            for reader in self.readers.get(state, ()):
                deps[reader] = None
        # Install only after the whole event has been validated. Previous batches
        # are drained, so only current-batch readers can delay an overwrite.
        for state in reads:
            self.readers.setdefault(state, []).append(event_id)
        for state, version in writes.items():
            self.writers[state] = (version, event_id)
            self.readers.pop(state, None)

    def add(
        self,
        name,
        resource,
        *,
        after=(),
        reads=(),
        writes=(),
        flops=0,
        hbm_bytes=0,
        host_bytes=0,
        operation=None,
        meta=None,
    ):
        key = f"{self.index}:{name}"
        if not isinstance(name, str) or not name or key in self.nodes:
            raise ValueError(f"invalid or duplicate event {key}")
        for value, label in zip((flops, hbm_bytes, host_bytes), FIELDS):
            integer(value, label)
        if (
            resource not in RESOURCES
            or (resource != "host" and host_bytes)
            or (resource != "gpu" and (flops or hbm_bytes))
            or (resource == "fabric") != (operation is not None)
        ):
            raise ValueError(f"inconsistent demand for resource {resource}")
        if operation is not None and (
            not isinstance(operation, Operation)
            or max(operation.ranks) >= self.engine.world
        ):
            raise ValueError("invalid collective or participant outside TP group")
        dependencies = dict.fromkeys(after)
        if any(dep not in self.nodes for dep in dependencies):
            raise ValueError(f"unknown predecessor for {key}")
        op = asdict(operation) if operation else None
        if op:
            op["ranks"] = list(operation.ranks)
        reading, writing = self._references(reads), self._references(writes)
        self._bind(key, reading, writing, dependencies)
        self.nodes[key] = {
            "id": key,
            "name": name,
            "resource": resource,
            "after": list(dependencies),
            "flops": flops,
            "hbm_bytes": hbm_bytes,
            "host_bytes": host_bytes,
            "logical_tx_bytes": operation.logical_tx_bytes if operation else 0,
            "operation": op,
            "meta": meta or {},
            "reads": [[*k, v] for k, v in reading.items()],
            "writes": [[*k, v] for k, v in writing.items()],
        }
        return key

    def _task(self, node):
        rates, world = self.engine.rates, self.engine.world
        task = {
            "id": node["id"],
            "resource": node["resource"],
            "after": [dep for dep in node["after"] if dep in self.nodes],
            "at_ns": ceil(rates["step_launch_ns"]),
        }
        if node["resource"] == "fabric":
            task["op"] = node["operation"]
        else:
            task["duration_ns"] = ceil(
                max(
                    node["flops"] / (world * rates["compute_tflops"] * 1000),
                    node["hbm_bytes"] / (world * rates["hbm_gbytes_s"]),
                    node["host_bytes"] / rates["host_gbytes_s"],
                )
            )
        return task

    def finish(self, release=(), *, expected=None):
        if self.engine.index != self.index:
            raise ValueError("step graph has already been superseded")
        tasks = [self._task(node) for node in self.nodes.values()]
        result = timeline({"resources": RESOURCES, "nodes": tasks}, self.engine.price)
        finished = {}
        previous = {}
        busy = dict.fromkeys(RESOURCES, 0)
        for event in result["events"]:
            key, res = event["id"], event["resource"]
            node = self.nodes[key]
            last = previous.get(res)
            candidates = [dep for dep in node["after"] if dep in finished]
            if last:
                candidates.append(last)
            predecessor = max(
                candidates, key=lambda dep: finished[dep]["end_ns"], default=None
            )
            finished[key] = dict(
                node,
                resource_predecessor=last,
                critical_predecessor=predecessor,
                ready_ns=event["ready_ns"],
                queue_ns=event["queue_ns"],
                start_ns=event["start_ns"],
                end_ns=event["end_ns"],
            )
            previous[res] = key
            busy[res] += event["end_ns"] - event["start_ns"]
        key = max(finished, key=lambda dep: finished[dep]["end_ns"])
        path = []
        while key:
            path.append(key)
            key = finished[key]["critical_predecessor"]
        totals = {k: sum(node[k] for node in finished.values()) for k in FIELDS}
        if expected is not None and totals != expected:
            raise ValueError(
                f"work conservation failed: expected {expected}, graph has {totals}"
            )
        released = set(release)
        self.engine.writers = {
            k: v for k, v in self.writers.items() if k[0] not in released
        }
        self.engine.index += 1
        return {
            "schema": 1,
            "index": self.index,
            "duration_ns": result["end_ns"],
            "released_requests": sorted(released),
            "live_state_keys": len(self.engine.writers),
            "launch_ns": ceil(self.engine.rates["step_launch_ns"]),
            "busy_ns": busy,
            "critical_path": path[::-1],
            "totals": totals,
            "events": list(finished.values()),
        }


def summarize(steps):
    """Account for busy time and one critical path per synchronous batch."""
    busy = dict.fromkeys(RESOURCES, 0)
    critical = dict(busy, launch=0)
    totals = dict.fromkeys(FIELDS, 0)
    messages = {}
    priced = 0
    events = 0
    for step in steps:
        g = step["resource_timeline"]
        path = set(g["critical_path"])
        priced += g["duration_ns"]
        critical["launch"] += g["launch_ns"]
        events += len(g["events"])
        for k in busy:
            busy[k] += g["busy_ns"][k]
        for k in totals:
            totals[k] += g["totals"][k]
        for event in g["events"]:
            if event["id"] in path:
                critical[event["resource"]] += event["end_ns"] - event["start_ns"]
            if event["operation"]:
                kind = event["operation"]["kind"]
                messages[kind] = messages.get(kind, 0) + 1
    return {
        "busy_ns": busy,
        "critical_ns": critical,
        "totals": totals,
        "messages": messages,
        "priced_ns": priced,
        "event_count": events,
    }
