import sys
from pathlib import Path
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from control_delay_workflow import resolve,validate_identity
from control_delay import TargetDelayBuffer,NumpyTargetDelay,step_count,recipe,validate


class ControlDelayTests(unittest.TestCase):
    def test_substep_timing_and_torch_numpy_agree(self):
        # Actions A/B issued at 0/20 ms; a 10-ms delay applies them at 10/30 ms.
        b=TargetDelayBuffer(3,1,4);lags=torch.tensor([0,2,4]);b.reset(torch.arange(3),lags)
        queues=[NumpyTargetDelay(np.array([9.],dtype=np.float32),int(d)) for d in lags]
        traces=[]
        for tick in range(12):
            targets=torch.full((3,1),float(1+tick//4))
            actual=b.push(targets,torch.full((3,1),9.)).numpy()
            want=np.stack([q.push(t.numpy()) for q,t in zip(queues,targets)])
            np.testing.assert_array_equal(actual,want);traces.append(actual[:,0])
        np.testing.assert_array_equal(np.array(traces)[:,1],[9,9,1,1,1,1,2,2,2,2,3,3])

    def test_partial_reset_lazily_fills_new_pose_without_cross_episode_leak(self):
        b=TargetDelayBuffer(2,1,3);b.reset(torch.arange(2),torch.tensor([3,3]))
        for _ in range(6):b.push(torch.tensor([[10.],[20.]]),torch.zeros(2,1))
        b.reset(torch.tensor([0]),torch.tensor([3]))
        output=[]
        for _ in range(4):output.append(b.push(torch.tensor([[30.],[40.]]),torch.tensor([[7.],[8.]])).clone())
        self.assertEqual([float(x[0]) for x in output],[7,7,7,30])
        self.assertEqual([float(x[1]) for x in output],[20,20,20,40])

    def test_delay_is_duration_not_number_of_playback_steps(self):
        for dt in [.005,.0025]:
            q=NumpyTargetDelay(np.zeros(1),step_count(.015,dt))
            trace=[float(q.push(np.ones(1))[0]) for _ in range(round(.04/dt))]
            self.assertAlmostEqual(trace.index(1.)*dt,.015)
        for delay,dt in [(-.01,.005),(.003,.005),(float('nan'),.005),(.02,0)]:
            with self.assertRaises(ValueError):step_count(delay,dt)

    def test_resume_inherits_and_rejects_silent_protocol_changes(self):
        self.assertIsNone(resolve())
        self.assertIsNone(resolve(saved={'task':'legacy'}))
        spec=resolve('on');validate_identity(spec)
        self.assertEqual(resolve(saved={'control_delay':spec}),spec)
        for args in [dict(mode='off'),dict(mode='on',max_ms=40)]:
            with self.assertRaisesRegex(ValueError,'new run'):resolve(saved={'control_delay':spec},**args)
        with self.assertRaisesRegex(ValueError,'new run'):resolve('on',saved={'task':'legacy'})
        with self.assertRaises(ValueError):validate_identity({**spec,'implementation_sha256':'bad'})
        with self.assertRaises(ValueError):validate({**recipe(),'reset_fill':'zeros'})
        with self.assertRaises(ValueError):resolve('off',max_ms=20)

    def test_zero_delay_is_exact_identity(self):
        b=TargetDelayBuffer(2,3,0);q=NumpyTargetDelay(np.zeros(3),0)
        for _ in range(10):
            t=torch.randn(2,3);torch.testing.assert_close(b.push(t,torch.randn(2,3)),t,rtol=0,atol=0)
            np.testing.assert_array_equal(q.push(t[0].numpy()),t[0].numpy())

if __name__=='__main__':unittest.main()
