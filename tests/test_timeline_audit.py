"""Independent consistency checks on serialized timeline reports."""

import json
import unittest

from uni3sim_pro.qwen4_cli import simulate, smoke_input


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = json.dumps(simulate(smoke_input(), 8))

    def setUp(self):
        from scripts.audit_state_timelines import audit

        self.audit = audit
        self.report = json.loads(self.archive)
        self.g = self.report["fixed"]["steps"][0]["resource_timeline"]
        self.events = self.g["events"]

    def test_counts_both_drained_schedules(self):
        rows = self.audit(self.report)
        for mode in ("fixed", "free"):
            self.assertEqual(
                rows[mode]["events"],
                self.report[mode]["resource_summary"]["event_count"],
            )
            self.assertEqual(rows[mode]["remaining_state_keys"], 0)
            self.assertGreater(rows[mode]["reads"], 0)

    def test_corrupt_absolute_origin(self):
        self.g["origin_ns"] += 1
        with self.assertRaisesRegex(ValueError, "origin"):
            self.audit(self.report)

    def test_corrupt_resource_time(self):
        e = next(x for x in self.events if x["resource_predecessor"])
        e["start_ns"] = 0
        with self.assertRaisesRegex(ValueError, "start"):
            self.audit(self.report)

    def test_corrupt_state_version(self):
        next(x for x in self.events if x["reads"])["reads"][0][-1] += 1
        with self.assertRaisesRegex(ValueError, "version"):
            self.audit(self.report)

    def test_corrupt_message_payload(self):
        next(x for x in self.events if x["operation"])["operation"][
            "payload_bytes"
        ] += 1
        with self.assertRaisesRegex(ValueError, "bytes"):
            self.audit(self.report)

    def test_overwrite_requires_direct_dependency_on_outstanding_reader(self):
        step = self.report["fixed"]["steps"][0]
        state = [step["members"][0]["id"], "audit_scratch", 0, 0]
        nodes = {e["name"]: e for e in self.events}
        producer = nodes["embedding"]
        reader = nodes["embedding_reduce"]
        overwrite = nodes["L0.gdn_projection"]
        producer["writes"].append([*state, 1])
        reader["reads"].append([*state, 1])
        overwrite["writes"].append([*state, 2])
        overwrite["after"].append(producer["id"])
        with self.assertRaisesRegex(ValueError, "reader wait"):
            self.audit(self.report)

    def test_corrupt_critical_path(self):
        self.g["critical_path"].pop()
        with self.assertRaisesRegex(ValueError, "critical"):
            self.audit(self.report)

    def test_missing_release(self):
        self.report["free"]["steps"][-1]["resource_timeline"]["released_requests"] = []
        with self.assertRaisesRegex(ValueError, "release"):
            self.audit(self.report)
