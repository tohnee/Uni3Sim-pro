import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def invoke(self, *args):
        result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT,
                                capture_output=True, text=True, env=dict(os.environ))
        self.assertEqual(result.returncode, 0, result.stderr[:2400] or result.stdout[-1600:])
        return result.stdout

    def test_offline_prepare_recovers_clean_gitlink_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            where=Path(directory)/"upstream"
            for _ in range(2):
                self.invoke("scripts/prepare.py","--dest",where)
            for p,sha in ((where,"ec4c797f3009f918b21df66555118e39430b8e46"),
                          (where/"third_party/protobridge","408d4703a86535dc6d2242a88fa64036b6ea92bd")):
                self.assertEqual(subprocess.check_output(["git","-C",str(p),"rev-parse","HEAD"],text=True).strip(),sha)
            self.assertTrue((where/"build/lru_sim.so").is_file())
            self.assertTrue((where/"configs/model/qwen3-4b.json").is_file())

    def test_preparation_preserves_existing_user_files_on_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            where=Path(directory)/"work"
            where.mkdir()
            saved=where/"user-data"
            saved.write_text("keep")
            r=subprocess.run([sys.executable,"scripts/prepare.py","--dest",where],cwd=ROOT,capture_output=True)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(saved.read_text(),"keep")
            self.assertFalse((where/".git").exists())
            self.assertTrue((ROOT/"scripts/prepare.py").exists())

    def test_real_qwen_replay_baseline_and_storage_feedback_into_later_scheduling(self):
        with tempfile.TemporaryDirectory() as directory:
            temp=Path(directory)
            self.invoke("scripts/prepare.py")
            for name,args in (("original",[]),("cold",["--storage","HBF"])):
                self.invoke("-m","uni3sim_pro","simulate","--cap",1,"--out",temp/name,*args)
            raw=json.loads((temp/"original/trace.json").read_text())
            cold=json.loads((temp/"cold/trace.json").read_text())
            self.assertEqual([len(x["steps"]) for x in raw["requests"]],[4,4])
            self.assertEqual(raw["requests"][1]["steps"][0]["start_ns"],18017037)
            self.assertEqual(raw["requests"][1]["chunks"][0][0],22534397)
            self.assertGreater(cold["requests"][1]["steps"][0]["start_ns"],18017037)
            self.assertEqual([sum(c for _,c in r["chunks"]) for r in cold["requests"]],[4,4])
            ledger=json.loads((temp/"cold/storage.json").read_text())
            self.assertEqual(len(ledger["transfers"]),2)
            self.assertEqual(sum(t["bytes"] for t in ledger["transfers"]),1179648)
            self.invoke("-m","uni3sim_pro","replay","--trace",temp/"original/trace.json","--out",temp/"rescore.json")
            ss=json.loads((temp/"rescore.json").read_text())
            self.assertEqual(ss, json.loads((temp/"original/scores.json").read_text()))
            self.assertAlmostEqual(ss["mlperf-server"]["output_tok_s"],222.01209,places=4)
