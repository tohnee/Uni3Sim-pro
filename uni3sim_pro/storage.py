"""Addressed media transactions with separate bank, channel and package calendars."""

from collections import defaultdict, deque
from heapq import heapify, heappop, heappush
import json
from math import ceil, isfinite
from pathlib import Path

from .metrics import integer


DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "config" / "media.json"


def catalog(path=None):
    data = json.loads(Path(path or DEFAULT_CATALOG).read_text())
    if data["schema"] != 1:
        raise ValueError("unknown catalog schema")
    return data["profiles"]


def numeric(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"invalid {name}")
    if value < 0 or (not zero and value == 0):
        raise ValueError(f"invalid {name}")
    return value


def refreshed_service(start, work, period, blackout):
    """Periodic rank blackout starts at period, never at time zero."""
    if not period or not blackout:
        return start + work, 0
    now = start
    remaining = work
    while remaining:
        slot, phase = divmod(now, period)
        if slot and phase < blackout:
            now += blackout - phase
        active = min(remaining, period - now % period)
        now += active
        remaining -= active
    return now, now - start - work


class Device:
    def __init__(self, profile):
        self.p = profile
        self.kind = profile["family"]
        if self.kind not in {"dram", "sram", "hbf", "nand", "ssd"}:
            raise ValueError("unknown storage family")
        for key in ("channels", "dies", "banks_per_die", "capacity_per_die_bytes",
                    "unit_bytes", "row_bytes", "block_pages", "host_granule", "queue_depth"):
            integer(profile[key], key, 1)
        self.t = profile["timing"]
        self.pkg = profile["package"]
        self.process = profile["process"]
        for k, v in self.t.items():
            integer(v, k)
        for k in ("width_bits_per_channel", "mt_s", "efficiency", "shared_GB_s", "thermal_derate"):
            numeric(self.pkg[k], k)
        for k in ("time_scale", "voltage_v", "reference_voltage_v", "media_pj_per_bit", "link_pj_per_bit"):
            numeric(self.process[k], k)
        numeric(self.pkg["hop_ns_per_die"], "die hop", zero=True)
        numeric(profile["write_amplification"], "write amplification")
        self.unit = profile["unit_bytes"]
        self.channels = profile["channels"]
        self.dies = profile["dies"]
        self.banks = profile["banks_per_die"]
        self.capacity = self.dies * profile["capacity_per_die_bytes"]
        if (profile["row_bytes"] % self.unit or self.unit % profile["host_granule"]
                or self.capacity % self.unit or self.pkg["efficiency"] > 1 or self.pkg["thermal_derate"] > 1
                or profile["write_amplification"] < 1
                or (self.t["refresh_busy_ns"] and self.t["refresh_busy_ns"] >= self.t["refresh_interval_ns"])):
            raise ValueError("inconsistent geometry, refresh, bandwidth or write amplification")
        if self.kind == "hbf" and (self.unit, profile["host_granule"]) != (4096, 64):
            raise ValueError("HBF v0.7 uses 4 KiB DLU and 64 B host read alignment")
        self.channel_rate = self.pkg["width_bits_per_channel"] * self.pkg["mt_s"] / 8000 * self.pkg["efficiency"]
        self.shared_rate = self.pkg["shared_GB_s"] * self.pkg["thermal_derate"]
        self.bank_free = defaultdict(int)
        self.channel_free = [0] * self.channels
        self.channel_op = [None] * self.channels
        self.fabric_free = 0
        self.return_channel_free = [0] * self.channels
        self.return_fabric_free = 0
        self.activations = defaultdict(lambda: deque(maxlen=4))
        self.rows = {}
        self.cache = defaultdict(lambda: deque(maxlen=2))
        self.programmed = set()
        self.next_hbf_write = [0] * self.channels
        self.slots = [0] * profile["queue_depth"]
        heapify(self.slots)
        self.last_issue = -1

    def _location(self, page):
        if self.kind == "nand":
            lane = page // self.p["block_pages"]
        else:
            lane = page
        channel = lane % self.channels
        local = lane // self.channels
        if self.kind == "hbf":
            local //= self.p["block_pages"]
        die = local // self.banks % self.dies
        bank = (channel, die, local % self.banks)
        row = page // (self.channels * self.dies * self.banks * (self.p["row_bytes"] // self.unit))
        return channel, bank, row

    def _bus(self, channel, at, size, op):
        reverse = self.kind == "hbf" and op == "read"
        lanes = self.return_channel_free if reverse else self.channel_free
        fabric = self.return_fabric_free if reverse else self.fabric_free
        switch = self.kind != "hbf" and self.channel_op[channel] not in (None, op)
        begin = max(at, lanes[channel] + (self.t["turnaround_ns"] if switch else 0))
        # Cut-through link: each independent channel and the shared package link
        # serialize bytes on their own calendar. Endpoint completes after both.
        channel_end = begin + ceil(size / self.channel_rate)
        fabric_end = max(begin, fabric) + ceil(size / self.shared_rate)
        lanes[channel] = max(channel_end, fabric_end)
        self.channel_op[channel] = op
        if reverse:
            self.return_fabric_free = fabric_end
        else:
            self.fabric_free = fabric_end
        return lanes[channel]

    def _check(self, op, addr, size, at):
        integer(addr, "address")
        integer(size, "size", 1)
        integer(at, "issue time")
        if at < self.last_issue or addr + size > self.capacity or op not in ("read", "write", "erase"):
            raise ValueError("invalid operation, address range or submission order")
        granule = self.p["host_granule"]
        if addr % granule or size % granule:
            raise ValueError("unsupported host alignment")
        if op == "erase":
            block = self.unit * self.p["block_pages"]
            if self.kind != "nand" or addr % block or size != block:
                raise ValueError("raw NAND erase requires one whole aligned block")
        if op == "write" and self.kind in ("hbf", "nand"):
            if addr % self.unit or size % self.unit:
                raise ValueError("whole aligned program pages required")
            pages = range(addr // self.unit, (addr + size) // self.unit)
            if self.kind == "nand" and any(page in self.programmed for page in pages):
                raise ValueError("erase block before reprogramming a page")
            if self.kind == "hbf":
                expected = self.next_hbf_write.copy()
                for page in pages:
                    ch = page % self.channels
                    if page // self.channels != expected[ch]:
                        raise ValueError("nonsequential HBF channel-local program")
                    expected[ch] += 1

    def access(self, op, address, size, at_ns):
        self._check(op, address, size, at_ns)
        self.last_issue = at_ns
        admit = max(at_ns, heappop(self.slots)) if self.kind == "ssd" else at_ns
        arrival = admit + self.t["controller_ns"]
        stats = dict(requested_bytes=size, link_bytes=0, media_bytes=0, transactions=0,
                     row_hits=0, page_hits=0, erase_ops=0, wake_ns=0, refresh_stall_ns=0, activation_stall_ns=0,
                     issue_ns=at_ns, admit_ns=admit, end_ns=arrival)
        first, last = address // self.unit, (address + size - 1) // self.unit
        if op == "erase":
            ch, bank, _ = self._location(first)
            self.programmed.difference_update(range(first, last+1))
            end = max(arrival, self.bank_free[bank]) + ceil(self.t["erase_ns"] * self.process["time_scale"])
            self.bank_free[bank] = end
            stats.update(erase_ops=1, end_ns=end, media_bytes=size, transactions=1)
        else:
            for page in range(first, last + 1):
                length = min(address + size, (page+1)*self.unit) - max(address, page*self.unit)
                self._page(op, page, length, arrival, stats)
        if self.kind == "ssd":
            heappush(self.slots, stats["end_ns"])
        scale = (self.process["voltage_v"] / self.process["reference_voltage_v"]) ** 2
        stats["energy_pj"] = 8 * scale * (stats["media_bytes"] * self.process["media_pj_per_bit"]
                                         + stats["link_bytes"] * self.process["link_pj_per_bit"])
        return stats

    def _page(self, op, page, length, arrival, stats):
        ch, bank, row = self._location(page)
        old_end = self.bank_free[bank]
        link = self.unit if self.kind in {"dram", "sram"} else length
        at = self._bus(ch, arrival, link, op) if op == "write" else arrival
        start = max(at, old_end)
        service = self.t["read_ns" if op == "read" else "write_ns"]
        media = self.unit
        if self.kind == "dram":
            period = self.t["refresh_interval_ns"]
            last_row = self.rows.get(bank)
            if period and start // period != old_end // period:
                last_row = None
            if self.t["idle_entry_ns"] and old_end and start-old_end >= self.t["idle_entry_ns"]:
                service += self.t["wake_ns"]
                stats["wake_ns"] += self.t["wake_ns"]
                last_row = None
            if row == last_row:
                stats["row_hits"] += 1
            else:
                # Bank conflict precharge precedes ACT. Activation current limits
                # are shared by the banks of the same channel/die rank.
                start += self.t["precharge_ns"] if last_row is not None else 0
                history = self.activations[bank[:2]]
                act = start
                if history:
                    act = max(act, history[-1] + self.t.get("act_gap_ns", 0))
                if len(history) == 4:
                    act = max(act, history[0] + self.t.get("four_act_window_ns", 0))
                stats["activation_stall_ns"] += act - start
                start = act
                history.append(act)
                service += self.t["activate_ns"]
            self.rows[bank] = row
        elif self.kind == "hbf":
            cache = self.cache[bank]
            if op == "read":
                if page in cache:
                    stats["page_hits"] += 1
                    media = service = 0
                    cache.remove(page)
                cache.append(page)
            else:
                self.next_hbf_write[ch] += 1
                if page // self.channels % self.p["block_pages"] == 0:
                    stats["erase_ops"] += 1
                    service += self.t["erase_ns"]
                    cache.clear()
                if page in cache:
                    cache.remove(page)
        elif self.kind == "nand" and op == "write":
            self.programmed.add(page)
        elif self.kind == "ssd" and op == "write":
            service *= self.p["write_amplification"]
            media = ceil(media * self.p["write_amplification"])
            if length != self.unit:
                service += self.t["read_ns"]
                media += self.unit
        work = ceil(service * self.process["time_scale"] + bank[1] * self.pkg["hop_ns_per_die"])
        end, stall = refreshed_service(start, work, self.t["refresh_interval_ns"], self.t["refresh_busy_ns"])
        self.bank_free[bank] = end
        if op == "read":
            end = self._bus(ch, end, link, op)
        stats["transactions"] += 1
        stats["link_bytes"] += link
        stats["media_bytes"] += media
        stats["refresh_stall_ns"] += stall
        stats["end_ns"] = max(stats["end_ns"], end)
