"""Run with Isaac Sim Python; no simulator, GPU, or W&B connection is needed."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / 'source/whole_body_tracking/whole_body_tracking/utils'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


runner = module('local_checkpoint_runner', UTILS / 'checkpoint_runner.py')


class CheckpointTests(unittest.TestCase):
    def test_reset_returns_fresh_reference_without_advancing_time_or_sampler(self):
        command = SimpleNamespace(frame=7, sampler=13, reference='old')
        events = []

        def reset():
            events.append('reset')
            command.frame = 42
            return 'stale observations', {}

        def refresh():
            events.append('refresh')
            command.reference = f'reference at {command.frame}'

        def observations():
            events.append('observations')
            return command.reference

        command.refresh_reference = refresh
        env = SimpleNamespace(reset=reset, get_observations=observations,
            unwrapped=SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: command)))
        self.assertEqual(runner.reset_motion_env(env), 'reference at 42')
        self.assertEqual(events, ['reset', 'refresh', 'observations'])
        self.assertEqual((command.frame, command.sampler), (42, 13))

    def test_only_reset_protocol_upgrade_is_allowed(self):
        old = {'eval_protocol': 1, 'motion_sha256': 'same', 'num_envs': 4096}
        current = {**old, 'eval_protocol': 2}
        self.assertTrue(runner.requires_evaluation_upgrade(old, current))
        self.assertFalse(runner.requires_evaluation_upgrade(current, current))
        self.assertEqual(old['eval_protocol'], 1)
        with self.assertRaisesRegex(ValueError, 'settings do not match'):
            runner.requires_evaluation_upgrade(old, {**current, 'motion_sha256': 'changed'})

    def test_protocol_upgrade_promotes_last_and_preserves_its_resume_state(self):
        old_signature = {'eval_protocol': 1, 'motion': 'same'}
        current_signature = {**old_signature, 'eval_protocol': 2}
        infos = {'checkpoint_version': 1, 'signature': old_signature,
            'completed_iterations': 1000, 'learning_rate': .001, 'best_metrics': {'old': True},
            'best_iteration': 700, 'last_eval_iteration': 1000, 'total_timesteps': 100,
            'total_time': 10, 'motion_sampler': torch.ones(2), 'rng_state': {}}
        with tempfile.TemporaryDirectory() as temp:
            last, best = Path(temp) / 'last.pt', Path(temp) / 'best.pt'
            torch.save({'infos': infos, 'actor_state_dict': 'last', 'optimizer_state_dict': 'latest optimizer'}, last)
            torch.save({'infos': {**infos, 'completed_iterations': 700}, 'actor_state_dict': 'best',
                'optimizer_state_dict': 'older optimizer'}, best)
            obj = object.__new__(runner.LocalCheckpointRunner)
            obj.signature = current_signature
            obj.device = 'cpu'
            obj.alg = mock.MagicMock()
            obj.alg.optimizer.state = {'unchanged': 1}
            obj.logger = SimpleNamespace(tot_timesteps=0)
            sampler = torch.zeros(2)
            obj.env = SimpleNamespace(unwrapped=SimpleNamespace(device='cpu',
                command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(device='cpu', bin_failed_count=sampler))))
            obj.evaluate = mock.Mock(side_effect=[
                {'completion_rate': .8, 'mean_progress': .8, 'mean_position_error': .1},
                {'completion_rate': .9, 'mean_progress': .9, 'mean_position_error': .1}])
            with mock.patch.object(runner.OnPolicyRunner, 'load'), mock.patch.object(runner, 'restore_rng'):
                obj.load_resume(str(last))
            calls = obj.alg.load.call_args_list
            self.assertEqual([call.args[0]['actor_state_dict'] for call in calls], ['best', 'last', 'last'])
            self.assertTrue(all(call.args[1] == {'actor': True, 'critic': True} for call in calls))
            self.assertEqual(obj.current_learning_iteration, 1000)
            self.assertEqual(obj.best_iteration, 1000)
            self.assertEqual(obj.best_metrics['completion_rate'], .9)
            for path in (best, last):
                saved = torch.load(path, weights_only=False)
                self.assertEqual(saved['actor_state_dict'], 'last')
                self.assertEqual(saved['optimizer_state_dict'], 'latest optimizer')
                self.assertEqual(saved['infos']['signature'], current_signature)
                self.assertEqual(saved['infos']['best_iteration'], 1000)
            self.assertEqual({p.name for p in Path(temp).iterdir()}, {'best.pt', 'last.pt'})

    def test_recheck_keeps_older_best_when_latest_is_worse_or_tied(self):
        signature = {'eval_protocol': 2}
        metrics = {'completion_rate': .9, 'mean_progress': .9, 'mean_position_error': .1}
        for latest_score in (.8, .9):
            with self.subTest(latest_score=latest_score), tempfile.TemporaryDirectory() as temp:
                best, last = Path(temp) / 'best.pt', Path(temp) / 'last.pt'
                def payload(iteration, marker):
                    return {'actor_state_dict': marker, 'optimizer_state_dict': marker + ' optimizer',
                        'infos': {'checkpoint_version': 1, 'signature': signature,
                            'completed_iterations': iteration}}
                evaluated = {best: (payload(700, 'older'), metrics),
                    last: (payload(1000, 'latest'), {**metrics, 'completion_rate': latest_score})}
                result = runner.reconcile_checkpoint_ranking(evaluated, signature)
                self.assertEqual(result['best_iteration'], 700)
                self.assertEqual(torch.load(best, weights_only=False)['actor_state_dict'], 'older')
                latest = torch.load(last, weights_only=False)
                self.assertEqual(latest['actor_state_dict'], 'latest')
                self.assertEqual(latest['optimizer_state_dict'], 'latest optimizer')
                self.assertEqual(latest['infos']['completed_iterations'], 1000)
                self.assertEqual(latest['infos']['best_iteration'], 700)

    def test_failed_save_preserves_previous_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'last.pt'
            runner.atomic_torch_save({'iter': 7}, path)
            original = path.read_bytes()

            def partial_write_then_fail(data, stream):
                stream.write(b'incomplete checkpoint')
                raise OSError('simulated full disk')

            with mock.patch.object(runner.torch, 'save', side_effect=partial_write_then_fail):
                with self.assertRaises(OSError):
                    runner.atomic_torch_save({'iter': 8}, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).iterdir()), [path])
            self.assertEqual(torch.load(path, weights_only=False)['iter'], 7)
            runner.atomic_torch_save({'iter': 9}, path)
            self.assertEqual(torch.load(path, weights_only=False)['iter'], 9)

    def test_best_prefers_completion_then_progress_then_tracking(self):
        def score(completion, progress, error):
            return runner.evaluation_rank({'completion_rate': completion,
                'mean_progress': progress, 'mean_position_error': error})
        self.assertGreater(score(1, 1, .3), score(.5, .9, .01))
        self.assertGreater(score(0, .8, .3), score(0, .2, .01))
        self.assertGreater(score(1, 1, .1), score(1, 1, .2))
        with self.assertRaises(ValueError):
            score(1, 1, float('nan'))

    def test_resume_rejects_different_motion_or_training_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'last.pt'
            torch.save({'infos': {'checkpoint_version': 1, 'signature': {'motion': 'original'}}}, path)
            obj = object.__new__(runner.LocalCheckpointRunner)
            obj.signature = {'motion': 'changed'}
            with self.assertRaisesRegex(ValueError, 'settings do not match'):
                obj.load_resume(str(path))

    def test_wandb_resume_uses_existing_run(self):
        writer_module = module('local_wandb_writer', UTILS / 'wandb_writer.py')
        fake = mock.MagicMock()
        fake.run.id = 'existing-run-id'
        fake.run.entity = 'test-entity'
        fake.run.url = 'offline-test'
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(sys.modules, {'wandb': fake}):
            writer = writer_module.LocalWandbLogWriter(temp, 'test-project',
                resume_run_id='existing-run-id', resume_entity='test-entity')
            try:
                self.assertEqual(fake.init.call_args.kwargs['id'], 'existing-run-id')
                self.assertEqual(fake.init.call_args.kwargs['resume'], 'must')
                self.assertEqual(writer.run_id, 'existing-run-id')
                writer.store_config({}, {'iterations': 1000})
                self.assertTrue(fake.config.update.call_args.kwargs['allow_val_change'])
            finally:
                writer.close()


if __name__ == '__main__':
    unittest.main()
