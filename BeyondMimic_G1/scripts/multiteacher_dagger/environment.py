"""One continuous MuJoCo state, independent teacher adapters and causal labels.

Deployment loads reference metadata and ONE student. It does not open expert
checkpoints, call expert networks, or reset physics at skill switches.
"""
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch

from multiteacher_dagger.model import NAMES, pack_observation
from mujoco_scheduler import Dispatcher, align_motion
from play_mujoco import Simulation, build_model
from contact_future_workflow import validate_payload
from temporal_history_workflow import validate_export_metadata
from control_delay_workflow import validate_identity as validate_delay_identity
from transition_interpolation import ControlBoundary, quintic_blend


class ReferenceSimulation(Simulation):
    """The existing observation/reset math, without constructing any teacher actor."""
    def __init__(self, reference, shared_model):
        import mujoco as mj
        self.mj = mj
        self.meta = meta = copy.deepcopy(reference['metadata'])
        if meta.get('actor_history') is not None:
            raise ValueError('This DAgger version does not support history teachers')
        self.history_spec = self.actor_history = None
        self._history_tick = 0
        self.delay_spec = validate_delay_identity(meta.get('control_delay'))
        self.delay_override_ms = None
        self.delay_rng = np.random.default_rng(42)
        self.target_delay = None
        self.current_delay_ms = 0.
        motion_path = Path(meta['motion_file'])
        if hashlib.sha256(motion_path.read_bytes()).hexdigest() != meta['motion_sha256']:
            raise ValueError('Student reference motion changed')
        with np.load(motion_path, allow_pickle=False) as data:
            self.motion = {key: data[key] for key in data.files}
        if str(self.motion['quaternion_order'].item()) != 'xyzw' or list(self.motion['joint_names']) != meta['joint_names']:
            raise ValueError('Student reference ordering changed')
        if not np.isclose(float(self.motion['fps'].item())*meta['control_dt'], 1):
            raise ValueError('Student reference clock changed')
        self.future = validate_export_metadata(meta)
        self.root_future = meta.get('future_root_reference')
        self.contact_future = meta.get('future_contact_reference')
        self.future_contact_data = (validate_payload(self.contact_future, reference.get('future_contact_data'))
                                    if self.contact_future is not None else None)
        self.model = shared_model if shared_model is not None else build_model(meta)
        self.data = mj.MjData(self.model)
        self.joint_ids = np.array([self.model.joint(n).id for n in meta['joint_names']])
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids]
        self.root_id = self.model.body('pelvis').id
        self.anchor_id = self.model.body(meta['anchor_body_name']).id
        names = list(self.motion['body_names'])
        self.ref_root = names.index('pelvis')
        self.ref_anchor = names.index(meta['anchor_body_name'])
        if self.root_future is not None:
            self.ref_future_root = names.index(self.root_future['body_name'])
        self.body_ids = np.array([self.model.body(n).id for n in meta['body_names']])
        self.ref_body_ids = np.array([names.index(n) for n in meta['body_names']])
        self.default = np.asarray(meta['default_joint_pos'])
        self.action_scale = np.asarray(meta['action_scale'])
        self.frames = len(self.motion['joint_pos'])
        self.substeps = round(meta['control_dt']/self.model.opt.timestep)
        self.previous_action = np.zeros(29, dtype=np.float32)
        self.actor = None


class DaggerDispatcher(Dispatcher):
    def __init__(self, paths=None, standing_bundle=None, references=None, student=None,
                 beta=1., recorder=None, seed=42, transition_seconds=1.5, control_delay_ms=None):
        if not 0 <= beta <= 1:
            raise ValueError('Teacher probability beta must be in [0,1]')
        self.references = references
        self.reference_model = None
        self.student = student
        self.beta = beta
        self.recorder = recorder
        self.rng = np.random.default_rng(seed)
        self.teacher_queries = 0
        self.student_steps = 0
        self.teacher_steps = 0
        self.last_observation = None
        if references is not None:
            if set(references) != set(NAMES) or student is None:
                raise ValueError('Deployment needs five references and one student')
            paths = {name: name for name in NAMES if name != 'standing'}
            standing_bundle = 'standing'
        super().__init__(paths, transition_seconds, standing_bundle, 'quintic', control_delay_ms)
        self.hash_to_name = {sim.meta['motion_sha256']: name for name, sim in self.policies.items()}
        if set(self.policies) != set(NAMES):
            raise ValueError('Expected standing and the four pinned action teachers')
        for i, sim in enumerate(self.policies.values()):
            sim.delay_rng = np.random.default_rng(seed+i+1)
            if sim.actor is not None:
                sim.actor.requires_grad_(False)

    def load_policy(self, path):
        if self.references is None:
            return super().load_policy(path)
        sim = ReferenceSimulation(self.references[path], self.reference_model)
        if self.reference_model is None:
            self.reference_model = sim.model
        return sim

    def export_references(self):
        result = {}
        for name, sim in self.policies.items():
            contacts = sim.future_contact_data
            result[name] = {'metadata': copy.deepcopy(sim.meta), 'future_contact_data':
                            None if contacts is None else {k: torch.from_numpy(v.copy()) for k, v in contacts.items()}}
        return result

    def event(self, kind, **values):
        # Keep a report without flooding the trainer's terminal with every episode.
        self.events.append({'step': self.steps, 'event': kind, **values})

    def _name(self, sim):
        return self.hash_to_name[sim.meta['motion_sha256']]

    def _observation(self, source, source_frame, target, target_frame, alpha, offset, gain):
        for sim in (source, target):
            sim.previous_action[:] = self.issued_action
        source_obs = source.observation(source_frame)
        target_obs = target.observation(target_frame)
        phases = [source_frame/max(1, len(source.motion['joint_pos'])-1),
                  target_frame/max(1, len(target.motion['joint_pos'])-1)]
        history = (np.stack(self.control_history)-self.base.default)/self.base.action_scale
        elapsed = ((self.blend_tick+1)*self.dt/self.transition_steps/self.dt
                   if self.state in ('transition', 'returning') else 0.)
        obs = pack_observation(source_obs, target_obs, NAMES.index(self._name(source)),
                               NAMES.index(self._name(target)), self.state, phases, alpha, elapsed,
                               gain, offset, history, self.delay_steps*self.base.model.opt.timestep/.02)
        return obs, source_obs, target_obs

    def _teacher(self, sim, observation):
        with torch.inference_mode():
            action = sim.actor(torch.from_numpy(observation[None])).numpy()[0]
        self.teacher_queries += 1
        clip = sim.meta['clip_actions']
        return action if clip is None else np.clip(action, -clip, clip)

    def _execute(self, obs, label, group, phase):
        teacher_control = label is not None and (self.student is None or self.rng.random() < self.beta)
        if teacher_control:
            action = label
            self.teacher_steps += 1
        else:
            if self.student is None:
                raise ValueError('A student is required for student-controlled steps')
            with torch.inference_mode():
                action = self.student(torch.from_numpy(obs[None])).cpu().numpy()[0]
            self.student_steps += 1
        if not np.isfinite(action).all() or (label is not None and not np.isfinite(label).all()):
            raise RuntimeError('Nonfinite student action or teacher label')
        self.last_observation = obs.copy()
        if self.recorder is not None:
            if label is None:
                raise ValueError('Cannot collect DAgger labels without teachers')
            self.recorder(obs, label, group, phase)
        # The label is the issued normalized command, BEFORE the shared delay FIFO.
        super().pd_step(self.base.default+self.base.action_scale*action)

    def policy_step(self, sim, frame):
        obs, original, _ = self._observation(sim, frame, sim, frame, 1., np.zeros(29), 1.)
        label = self._teacher(sim, original) if self.references is None else None
        phase = frame/max(1, len(sim.motion['joint_pos'])-1)
        self._execute(obs, label, f'{self.state}:{self._name(sim)}', phase)
        sim.previous_action[:] = self.issued_action

    def blended_step(self, target, alpha):
        source = self.standing
        source.motion = align_motion(source.original_motion, source.ref_root, source.data)
        if self._control_boundary is None:
            self._control_boundary = ControlBoundary(np.stack(self.control_history), self.dt,
                                                     min(.3, self.transition_steps*self.dt/3))
        seconds = (self.blend_tick+1)*self.dt
        gain = float(quintic_blend(seconds/self._control_boundary.seconds))
        offset = (self._control_boundary.apply(self.base.default, seconds)-self.base.default)/self.base.action_scale
        obs, source_obs, target_obs = self._observation(source, self.standing_frame, target, 0, alpha, offset, gain)
        label = None
        if self.references is None:
            raw = (1-alpha)*self._teacher(source, source_obs)+alpha*self._teacher(target, target_obs)
            # Keep the original scheduler's FP operation order. Algebraically
            # equivalent affine rearrangement can accumulate closed-loop drift.
            desired = self.base.default+self.base.action_scale*raw
            label = (self._control_boundary.apply(desired, seconds)-self.base.default)/self.base.action_scale
        name = self._name(source) if self.state == 'returning' else self._name(target)
        self._execute(obs, label, f'{self.state}:{name}', self.blend_tick/max(1, self.transition_steps-1))
        target.previous_action[:] = self.issued_action
        source.previous_action[:] = self.issued_action


def rollout(dispatcher, actions, idle_seconds=3., max_steps=20000):
    """One episode; never reset or teleport between the requested actions."""
    start_time = float(dispatcher.base.data.time)
    start_completed = len(dispatcher.completed)
    start_failures = len(dispatcher.failed)
    start_student = dispatcher.student_steps
    start_teacher = dispatcher.teacher_steps
    start_resets = dispatcher.manual_resets
    if actions:
        dispatcher.command(','.join(actions))
    idle = 0
    minimum_height = float('inf')
    for _ in range(max_steps):
        dispatcher.tick()
        minimum_height = min(minimum_height, float(dispatcher.base.data.xpos[dispatcher.base.root_id, 2]))
        if dispatcher.state == 'fault':
            break
        done = (dispatcher.state == 'idle' and not dispatcher.pending
                and len(dispatcher.completed)-start_completed >= len(actions))
        idle = idle+1 if done else 0
        if idle*dispatcher.dt >= idle_seconds:
            break
    completed = dispatcher.completed[start_completed:]
    failures = dispatcher.failed[start_failures:]
    return {'actions': list(actions), 'completed': completed, 'failed': failures,
            'passed': not failures and completed == list(actions) and idle*dispatcher.dt >= idle_seconds,
            'idle_seconds': idle*dispatcher.dt, 'simulation_seconds': float(dispatcher.base.data.time)-start_time,
            'minimum_root_height': minimum_height, 'student_steps': dispatcher.student_steps-start_student,
            'teacher_steps': dispatcher.teacher_steps-start_teacher,
            'resets_within_episode': dispatcher.manual_resets-start_resets,
            'final_state': dispatcher.state}
