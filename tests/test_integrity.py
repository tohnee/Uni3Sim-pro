import subprocess
import os
import unittest
from pathlib import Path
from tests.test_replay import artifact
from uni3sim_pro.replay import extract


class IntegrityTests(unittest.TestCase):
    def test_request_cannot_emit_after_its_claimed_completion(self):
        d=artifact()
        d['metrics']['requests']['x']['latency_s']=0.5
        with self.assertRaises(ValueError): extract(d,{'x':(4,4)})

    def test_step_cannot_start_before_request_arrival(self):
        d=artifact()
        d['execution_artifact']['schedule_trace']['entries'][0]['start_time_s']=0.05
        with self.assertRaises(ValueError): extract(d,{'x':(4,4)})

    def test_prepare_registers_native_submodule_so_git_can_manage_it(self):
        root=Path(__file__).resolve().parents[1]
        import sys
        subprocess.run([sys.executable,"scripts/prepare.py"],cwd=root,check=True,capture_output=True)
        result=subprocess.check_output(["git","-C",str(root/"upstream/uni3sim"),"submodule","status"],text=True)
        self.assertTrue(result.startswith(" 408d4703"),result)

    def test_hydration_leaves_only_the_research_patches_in_source_provenance(self):
        root=Path(__file__).resolve().parents[1]
        import sys
        env=dict(os.environ,PATH=str(Path(sys.executable).parent)+":"+os.environ["PATH"])
        subprocess.run([sys.executable,"scripts/prepare.py"],cwd=root,check=True,capture_output=True,env=env)
        changes=subprocess.check_output(["git","-C",str(root/"upstream/uni3sim"),"status","--porcelain"],
                                        text=True,env=env).splitlines()
        self.assertEqual(changes,[" M src/kernel/predictors/communication.py",
                                  " M src/serving/backend/vllm.py",
                                  " M src/serving/backend/vllm_scheduler_process.py",
                                  " M src/serving/schedule/single_pool_engine.py"])
