import sys,unittest
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from history_workflow import resolve,validate_identity
from actor_history import TorchActorHistory,NumpyActorHistory,recipe,validate


class HistoryTests(unittest.TestCase):
    def test_torch_numpy_sequence_stores_noisy_samples_oldest_first(self):
        rng=np.random.default_rng(123)
        a=TorchActorHistory(1);b=NumpyActorHistory()
        samples=[]
        for tick in range(9):
            value=rng.normal(size=300).astype(np.float32);samples.append(value.copy())
            out=a.observe(torch.from_numpy(value[None]),tick).numpy()[0]
            np.testing.assert_array_equal(out,b.observe(value,tick))
            want=np.stack([samples[max(0,tick+j)][67:160] for j in [-4,-3,-2,-1]])
            np.testing.assert_array_equal(out[300:].reshape(4,93),want)
            # New arbitrary noise on a second query is ignored at this clock.
            again=rng.normal(size=300).astype(np.float32)
            np.testing.assert_array_equal(out,b.observe(again,tick))
            np.testing.assert_array_equal(out,a.observe(torch.from_numpy(again[None]),tick).numpy()[0])

    def test_off_uses_current_information_at_same_dimension(self):
        b=TorchActorHistory(2,'off')
        for t in range(5):
            x=torch.randn(2,300);out=b.observe(x,t)
            self.assertEqual(out.shape,(2,672))
            torch.testing.assert_close(out[:,300:].reshape(2,4,93),x[:,None,67:160].expand(-1,4,-1),rtol=0,atol=0)

    def test_partial_reset_same_clock_clears_only_selected_history(self):
        b=TorchActorHistory(2)
        for t in range(6):b.observe(torch.full((2,300),float(t)),t)
        before=b.snapshot()[1].clone();b.reset(torch.tensor([0]))
        out=b.observe(torch.full((2,300),99.),5)
        torch.testing.assert_close(b.frames[0],torch.full((5,93),99.))
        torch.testing.assert_close(b.frames[1],before)
        self.assertEqual(float(out[1,0]),5.)

    def test_preview_and_returned_arrays_cannot_corrupt_live_history(self):
        b=TorchActorHistory(1);x=torch.randn(1,300);out=b.observe(x,0);before=b.snapshot()
        b.preview(torch.randn(1,300));torch.testing.assert_close(b.frames,before)
        out[:]=100;torch.testing.assert_close(b.observe(x,0)[:,:300],x)

    def test_snapshot_restore_does_not_push_current_frame_twice(self):
        b=NumpyActorHistory();values=[]
        for t in range(7):
            value=np.full(300,t,dtype=np.float32);values.append(value);expected=b.observe(value,t)
        c=NumpyActorHistory();c.restore(b.frames,0)
        np.testing.assert_array_equal(c.observe(values[-1],0),expected)
        next_value=np.full(300,7,dtype=np.float32)
        np.testing.assert_array_equal(c.observe(next_value,1),b.observe(next_value,7))
        with self.assertRaises(ValueError):c.restore(np.zeros((4,93)))

    def test_resume_identity_and_layout_are_strict(self):
        spec=resolve();validate_identity(spec)
        self.assertEqual(resolve(saved={'actor_history':spec}),spec)
        for mode in ['off']:
            with self.assertRaisesRegex(ValueError,'new run'):resolve(mode,saved={'actor_history':spec})
        with self.assertRaisesRegex(ValueError,'new run'):resolve(saved={'task':'legacy'})
        for key,val in [('past_frames',5),('proprio_slice',[58,151]),('critic_dimension',500),('noise','clean')]:
            with self.assertRaises(ValueError):validate({**recipe(),key:val})
        with self.assertRaises(ValueError):validate_identity({**spec,'implementation_sha256':'changed'})

if __name__=='__main__':unittest.main()
