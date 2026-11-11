import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/utils'))
from adaptive_tolerance import AdaptiveTolerance


def good():
    return dict(completion_rate=1., moving_reference_frames=100, static_reference_frames=20,
        moving_frame_coverage=1., static_frame_coverage=1., moving_position_mse_m2=.001,
        static_position_mse_m2=.001, static_failures=0)


class ToleranceTests(unittest.TestCase):
    def ready(self):
        c=AdaptiveTolerance();c.observe_evaluation(good());c.observe_evaluation(good());return c

    def test_requires_two_successful_evaluations_and_warmup(self):
        c=AdaptiveTolerance();c.observe_evaluation(good())
        c.step(.001,1,0,100);self.assertEqual(c.std,.3)
        c.observe_evaluation(good());c.step(.001,1,0,20);self.assertEqual(c.std,.3)
        c.step(.001,1,0,100);self.assertLess(c.std,.3)

    def test_slow_monotonic_contraction_and_floor(self):
        c=self.ready();previous=c.std
        for i in range(1000):
            c.step(.0001,1,0,100+i)
            self.assertLessEqual(c.std,previous);self.assertGreaterEqual(c.std,previous*.995-1e-12)
            self.assertGreaterEqual(c.std,.1);previous=c.std
        self.assertAlmostEqual(c.std,.1)

    def test_failure_bad_coverage_and_nonfinite_error_hold_width(self):
        c=self.ready()
        for mse,coverage,failures in [(.001,.1,0),(.001,1,.2),(float('nan'),1,0),(None,1,0)]:
            old=c.state_dict();c.step(mse,coverage,failures,100)
            self.assertEqual(c.std,old['std']);self.assertEqual(c.ema_mse,old['ema_mse'])

    def test_static_degradation_and_failure_close_gate(self):
        for changes in [dict(static_position_mse_m2=.01),dict(static_failures=1),dict(completion_rate=.5)]:
            c=self.ready();c.observe_evaluation({**good(),**changes})
            self.assertFalse(c.eval_ready)
            c.step(.001,1,0,200);self.assertEqual(c.std,.3)

    def test_no_moving_frames_never_activates(self):
        c=AdaptiveTolerance()
        for i in range(5):c.observe_evaluation({**good(),'moving_reference_frames':0})
        self.assertFalse(c.eval_ready)

    def test_resume_reproduces_controller_trajectory(self):
        a=self.ready()
        for i in range(70):a.step(.001,1,0,i+100)
        b=AdaptiveTolerance();b.load_state_dict(a.state_dict())
        for i in range(70):
            a.step(.0005,1,0,i+170);b.step(.0005,1,0,i+170)
            self.assertEqual(a.state_dict(),b.state_dict())
        with self.assertRaises(ValueError):AdaptiveTolerance({'minimum_std':.15}).load_state_dict(a.state_dict())


if __name__=='__main__':unittest.main()
