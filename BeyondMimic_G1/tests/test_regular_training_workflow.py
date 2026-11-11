"""Queue objective forwarding and annotation preparation on cached NPZ resume."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from regular_training_workflow import add_training_options, annotation_commands, training_options, training_recipe
import run_four_actions as queue


class RegularWorkflowTests(unittest.TestCase):
    def test_default_and_explicit_modes_forward_without_resolving_resume_objective(self):
        parser = argparse.ArgumentParser()
        add_training_options(parser)
        self.assertEqual(training_options(parser.parse_args([]).adaptive_tolerance),
                         ['--adaptive_tolerance', 'auto'])
        for mode in ('auto', 'on', 'off'):
            args = parser.parse_args(['--adaptive_tolerance', mode])
            self.assertEqual(training_options(args.adaptive_tolerance), ['--adaptive_tolerance', mode])
        with self.assertRaises(ValueError):
            training_options('invalid')

    def test_new_regular_runs_default_to_delay_but_can_disable_it(self):
        parser = argparse.ArgumentParser()
        add_training_options(parser)
        mode = parser.parse_args([]).control_delay
        entry, flags = training_recipe(ROOT, mode)
        self.assertEqual(entry.name, 'train_control_delay.py')
        self.assertTrue(entry.is_file())
        self.assertEqual(flags, ['--control_delay', 'on'])
        self.assertEqual(training_recipe(ROOT, 'off')[1], ['--control_delay', 'off'])

    def test_saved_runs_retain_entry_and_cannot_silently_change_delay(self):
        cases = [({'temporal_history_encoder': {'protocol':'v1'}, 'actor_history': {'mode':'on'},
                   'control_delay': {'max_ms':20}}, 'train_temporal_history.py', ['--control_delay','auto']),
                 ({'actor_history': {'mode':'off'}, 'control_delay': {'max_ms':20}},
                  'train_history_reference.py', ['--control_delay','auto']),
                 ({}, 'train_local.py', []),
                 ({'future_contact_reference': {'mode':'on'}}, 'train_contact_future.py', []),
                 ({'control_delay': {'max_ms':20}, 'future_contact_reference': {'mode':'on'}},
                  'train_delayed_contact_future.py', ['--control_delay','auto']),
                 ({'control_delay': {'max_ms':20}}, 'train_control_delay.py', ['--control_delay','auto']),
                 ({'delay_training_code_sha256':'fixture'}, 'train_control_delay.py', ['--control_delay','auto'])]
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);(run/'last.pt').touch()
            for signature, name, flags in cases:
                (run/'run_info.json').write_text(json.dumps({'signature':signature}))
                entry, actual=training_recipe(ROOT, 'auto', run)
                self.assertEqual(entry.name,name);self.assertEqual(actual,flags)
                self.assertTrue(entry.is_file())
                changed='off' if signature.get('control_delay') else 'on'
                with self.assertRaisesRegex(ValueError,'new run'):
                    training_recipe(ROOT,changed,run)

    def test_preparation_uses_same_final_npz_for_both_annotations(self):
        motion = Path('/external/action/beyondmimic/motion.npz')
        commands = annotation_commands(ROOT, '/python', motion)
        self.assertEqual([phase for phase, _ in commands], ['contact_labels', 'activity_labels'])
        for _, argv in commands:
            self.assertTrue(Path(argv[1]).is_file())
            self.assertEqual(argv[-2:], ['--motion_file', motion])

    def test_resume_at_training_revalidates_annotations_without_reconverting_npz(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            process = Mock(pid=123)
            process.poll.return_value = 0
            with patch.object(queue, 'resume_phase', 'training'), \
                 patch.object(queue, 'state', {}), patch.object(queue, 'child', None), \
                 patch.object(queue, 'status'), patch.object(queue.time, 'sleep'), \
                 patch.object(queue.subprocess, 'Popen', return_value=process) as launch:
                queue.command('npz', ['must-not-run'], ROOT, run)
                self.assertEqual(launch.call_count, 0)
                for phase, argv in annotation_commands(ROOT, '/python', run/'motion.npz'):
                    queue.command(phase, argv, ROOT, run)
                self.assertEqual(launch.call_count, 2)

    def test_resume_forwards_auto_and_checkpoint_together(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run/'last.pt').touch()
            process = Mock(pid=123)
            process.poll.return_value = 0
            with patch.object(queue, 'resume_phase', 'training'), \
                 patch.object(queue, 'state', {}), patch.object(queue, 'child', None), \
                 patch.object(queue, 'status'), patch.object(queue.time, 'sleep'), \
                 patch.object(queue.subprocess, 'Popen', return_value=process) as launch:
                queue.command('training', ['python', 'train_local.py', *training_options('auto')], ROOT, run)
                self.assertEqual(launch.call_args.args[0][-4:],
                                 ['--adaptive_tolerance', 'auto', '--resume', str(run/'last.pt')])


if __name__ == '__main__':
    unittest.main()
