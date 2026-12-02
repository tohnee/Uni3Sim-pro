import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from uni3sim_pro.integration import ColdRestore


class ColdPrefixTests(unittest.TestCase):
    def test_only_prompt_tokens_can_be_in_a_preexisting_cold_copy(self):
        with TemporaryDirectory() as temp:
            spec = Path(temp) / "spec.json"
            spec.write_text(json.dumps({
                "model": {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128},
                "element_bytes": 2, "cold_tokens": 64, "medium": "HBF",
                "topology": "peer", "policy": "once", "request_ids": ["short", "long"],
                "prompt_lengths": {"short": 2, "long": 4}, "journal": str(Path(temp) / "log.json")
            }))
            restore = ColdRestore(spec)
            for i, (key, computed) in enumerate((("short", 2), ("short", 3), ("long", 4), ("long", 5))):
                request = SimpleNamespace(request_id=key, phase="decode", computed_tokens=computed)
                step = SimpleNamespace(schedule=SimpleNamespace(step_id=str(i), requests=[request]))
                restore.ready(step, i / 1000)
            self.assertEqual([(t["request_id"], t["bytes"]) for t in restore.transfers],
                             [("short", 2 * 147456), ("long", 4 * 147456)])
            short, long = restore.transfers
            self.assertEqual(long["address"], short["address"] + short["bytes"])
