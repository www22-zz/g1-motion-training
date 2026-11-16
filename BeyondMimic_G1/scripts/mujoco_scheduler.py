"""Interactive, continuous-state dispatcher for exported G1 motion policies."""
import argparse
from collections import deque
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from play_mujoco import Simulation
from transition_interpolation import quintic_blend, ControlBoundary
from control_delay import step_count


ACTIONS = {
    'squat': ('squat', ['深蹲', '蹲', '蹲一下', 'squat']),
    'jump': ('Jumping_Jack_and_Squat', ['开合跳深蹲', '开合跳', 'jump', 'jumping_jack_and_squat']),
    'highkneelift': ('High_Knee_Lift', ['高抬腿', '抬腿', 'highkneelift', 'high_knee_lift']),
    'dancing': ('Dancing', ['跳舞', '舞蹈', 'dancing', 'dance']),
}


class SharedTargetHistory:
    """One actuator FIFO on the physics clock, retained across policy switches."""
    def __init__(self, initial, max_delay_steps):
        self.history = np.repeat(np.asarray(initial)[None], max_delay_steps + 1, axis=0)
        self.cursor = 0

    def push(self, target, delay_steps):
        if not 0 <= delay_steps < len(self.history):
            raise ValueError('Delay exceeds the shared actuator history')
        self.history[self.cursor] = target
        value = self.history[(self.cursor-delay_steps) % len(self.history)].copy()
        self.cursor = (self.cursor+1) % len(self.history)
        return value


class CommandInbox:
    """Append-only commands; ignore old commands when starting a new session."""
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = path.with_suffix('.lock').open('a+')
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise ValueError('这个指令文件已有调度器使用，请先退出旧窗口。')
        self.file = path.open('a+', encoding='utf-8')
        self.file.seek(0, 2)

    def poll(self):
        lines = []
        while True:
            offset = self.file.tell()
            line = self.file.readline()
            if not line.endswith('\n'):
                self.file.seek(offset)
                return lines
            if line.strip():
                lines.append(line.strip())

    def close(self):
        self.file.close()
        self.lock.close()


def parse_command(text):
    text = text.strip().lower()
    controls = {'停止': 'stop', '停': 'stop', '站立': 'stop', '站好': 'stop',
                'stop': 'stop', '状态': 'status', 'status': 'status',
                '退出': 'quit', 'quit': 'quit', 'exit': 'quit',
                '重置': 'reset', 'reset': 'reset', '帮助': 'help', 'help': 'help'}
    if text in controls:
        return controls[text], []
    parts = re.split(r'然后|接着|再|[,，;；→]|\bthen\b', text)
    result = []
    for part in parts:
        part = re.sub(r'^(请|帮我|先|做|来)+', '', part.strip()).strip()
        match = re.fullmatch(r'(.+?)(?:\s*(\d+)\s*(?:次|遍|times)?)?', part)
        if not match:
            raise ValueError('请输入动作名称，或输入“帮助”。')
        name, count = match.groups()
        name = re.sub(r'(一次|一下)$', '', name).strip()
        action = next((key for key, (_, aliases) in ACTIONS.items() if name in aliases), None)
        if action is None:
            raise ValueError(f'不认识的动作：{part}。支持深蹲、开合跳、高抬腿、跳舞。')
        n = int(count or 1)
        if not 1 <= n <= 20:
            raise ValueError('每次指令支持 1 到 20 次。')
        result.extend([action] * n)
    return 'enqueue', result


def align_motion(original, root_index, data):
    """Translate and yaw-align the reference, never change physical state."""
    motion = {key: value.copy() for key, value in original.items()}
    ref = original['body_quat_w'][0, root_index]
    current = data.qpos[3:7][[1, 2, 3, 0]]
    def yaw(q):
        r = Rotation.from_quat(q).as_matrix()
        return np.arctan2(r[1, 0], r[0, 0])
    rotation = Rotation.from_euler('z', yaw(current) - yaw(ref))
    origin = original['body_pos_w'][0, root_index].copy()
    translation = data.qpos[:3].copy()
    # Keep reference heights relative to the floor, not the current root height.
    origin[2] = translation[2] = 0
    positions = original['body_pos_w']
    motion['body_pos_w'] = rotation.apply((positions - origin).reshape(-1, 3)).reshape(positions.shape) + translation
    quats = original['body_quat_w']
    motion['body_quat_w'] = (rotation * Rotation.from_quat(quats.reshape(-1, 4))).as_quat().reshape(quats.shape)
    for key in ('body_lin_vel_w', 'body_ang_vel_w'):
        values = original[key]
        motion[key] = rotation.apply(values.reshape(-1, 3)).reshape(values.shape)
    return motion


def standing_copy(sim, frame):
    result = copy.copy(sim)
    result.previous_action = sim.previous_action.copy()
    keys = ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')
    result.original_motion = {key: (value[frame:frame + 1].copy() if key in keys else value.copy())
                              for key, value in sim.motion.items()}
    for key in ('joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'):
        result.original_motion[key][:] = 0
    result.motion = result.original_motion
    if getattr(sim, 'contact_future', None) is not None:
        # A held pose must also hold its own contact reference, rather than
        # looking ahead into the original moving clip from frame zero.
        result.future_contact_data = {key: value[frame:frame + 1].copy()
                                      for key, value in sim.future_contact_data.items()}
    return result


class Dispatcher:
    def load_policy(self, path):
        """Load one expert. Independent student runtimes may supply references only."""
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        sim = Simulation(bundle, Path(bundle['metadata']['motion_file']))
        sim.check_probes(bundle['probes'])
        return sim

    def __init__(self, paths, transition_seconds=1.5, standing_bundle=None, transition_curve='quintic',
                 control_delay_ms=None):
        if transition_curve not in ('quintic', 'cubic_legacy'):
            raise ValueError('Unknown transition curve')
        self.transition_curve = transition_curve
        paths = dict(paths)
        if standing_bundle is not None:
            paths['standing'] = standing_bundle
        self.policies = {}
        for name, path in paths.items():
            sim = self.load_policy(path)
            if sim.history_spec is not None:
                raise ValueError('History policies require standalone play_mujoco.py; dispatcher history handoff is not implemented.')
            self.policies[name] = sim
            print(f'POLICY_READY {name} {path}', flush=True)
        self.base = self.policies.get('squat', next(iter(self.policies.values())))
        self.idle_controller = self.policies.get('standing')
        for sim in self.policies.values():
            for key in ('urdf', 'joint_names', 'body_names', 'anchor_body_name', 'control_dt', 'physics_dt',
                        'default_joint_pos', 'stiffness', 'damping', 'armature', 'effort_limit', 'action_scale'):
                if sim.meta[key] != self.base.meta[key]:
                    raise ValueError(f'Policies have incompatible robot configuration: {key}')
            # One model and one data object for the entire session.
            sim.model, sim.data = self.base.model, self.base.data
            sim.original_motion = copy.deepcopy(sim.motion)
        self.base.motion = self.base.original_motion
        initial = self.idle_controller or self.base
        initial.reset(0)  # Only initial placement; subsequent switches never reset.
        self.control_delay_ms = control_delay_ms
        self.max_delay_steps = max((step_count(sim.delay_spec['max_ms']/1000, self.base.model.opt.timestep)
                                    for sim in self.policies.values() if sim.delay_spec is not None), default=0)
        if control_delay_ms is not None:
            for sim in self.policies.values():
                if sim.delay_spec is not None:
                    step_count(control_delay_ms/1000, sim.delay_spec['training_physics_dt'])
                    if not sim.delay_spec['min_ms'] <= control_delay_ms <= sim.delay_spec['max_ms']:
                        raise ValueError('Delay override must stay inside the trained delay range')
        self.target_history = SharedTargetHistory(self.base.data.ctrl.copy(), self.max_delay_steps)
        self.delay_steps = 0
        self.issued_target = self.base.data.ctrl.copy()
        self.issued_action = initial.previous_action.copy()
        self.dt = self.base.meta['control_dt']
        self.transition_steps = max(2, round(transition_seconds / self.dt))
        self._control_boundary = None
        self.control_history = deque([self.base.data.ctrl.copy() for _ in range(3)], maxlen=3)
        self.pending = deque()
        self.state = 'idle'
        self.active = None
        self.frame = 0
        self.hold = self.base.motion['joint_pos'][0].copy()
        self.standing = standing_copy(initial, 0)
        self.standing_frame = 0
        self.events = []
        self.completed = []
        self.failed = []
        self.steps = 0
        self.idle_ticks = 0
        self.physics_steps = 0
        self.idle_physics_steps = 0
        self.manual_resets = 0
        print('IDLE_MODE', self.idle_physics, flush=True)

    @property
    def idle_physics(self):
        return 'continuous' if self.idle_controller is not None else 'paused'

    def stand_after_action(self, previous):
        if self.transition_curve == 'cubic_legacy':
            template = copy.copy(self.idle_controller)
            template.motion = self.idle_controller.original_motion
            self.standing = standing_copy(template, 0)
            self.standing.motion = align_motion(self.standing.original_motion, self.standing.ref_root, self.base.data)
            self.standing.previous_action[:] = previous
            self.standing_frame = 0
            self.state, self.active, self.idle_ticks = 'idle', None, 0
            self.delay_steps = 0
            self.event('waiting', physics=self.idle_physics)
            return
        source = self.policies[self.active]
        self.standing = standing_copy(source, min(self.frame, source.frames-1))
        self.standing_frame = 0
        template = copy.copy(self.idle_controller)
        template.motion = self.idle_controller.original_motion
        self.return_target = standing_copy(template, 0)
        self.return_target.motion = align_motion(self.return_target.original_motion, self.return_target.ref_root, self.base.data)
        self.return_target.previous_action[:] = previous
        self.blend_tick = 0
        self._control_boundary = None
        self.state, self.active = 'returning', None
        self.event('returning_to_standing')

    def stable(self):
        sim = self.base
        feet = {sim.model.body(name).id for name in ('left_ankle_roll_link', 'right_ankle_roll_link')}
        support = set()
        for contact in sim.data.contact[:sim.data.ncon]:
            if contact.dist > .002:
                continue
            body1, body2 = sim.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if 0 in (body1, body2):
                body = int(body2 if body1 == 0 else body1)
                if body in feet:
                    support.add(body)
        return (len(support) == 2 and np.linalg.norm(sim.data.qvel[:2]) < .1
                and np.linalg.norm(sim.data.qvel[3:6]) < .3
                and sim.data.xmat[sim.root_id].reshape(3, 3)[2, 2] > .98)

    def event(self, kind, **values):
        entry = {'step': self.steps, 'event': kind, **values}
        self.events.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    def command(self, text):
        command, actions = parse_command(text)
        if command == 'enqueue':
            missing = [name for name in actions if name not in self.policies]
            if missing:
                raise ValueError(f'策略尚未加载：{missing}')
            if self.state == 'fault':
                raise ValueError('检测到失稳，请输入“重置”后再下指令。')
            if len(self.pending) + len(actions) > 100:
                raise ValueError('队列最多容纳 100 个动作。')
            self.pending.extend(actions)
            self.event('queued', actions=actions)
        elif command == 'stop':
            self.pending.clear()
            self.event('stop_requested', detail='当前动作完成后站立，清空后续动作')
        elif command == 'reset':
            self.pending.clear()
            initial = self.idle_controller or self.base
            initial.motion = initial.original_motion
            initial.reset(0)
            self.target_history = SharedTargetHistory(self.base.data.ctrl.copy(), self.max_delay_steps)
            self.delay_steps = 0
            self.issued_target = self.base.data.ctrl.copy()
            self.issued_action = initial.previous_action.copy()
            self.hold = self.base.motion['joint_pos'][0].copy()
            self.standing, self.standing_frame = standing_copy(initial, 0), 0
            self.state, self.active, self.idle_ticks = 'idle', None, 0
            self.control_history = deque([self.base.data.ctrl.copy() for _ in range(3)], maxlen=3)
            self.manual_resets += 1
            self.event('manual_reset')
        elif command == 'status':
            self.event('status', state=self.state, action=self.active, frame=self.frame,
                       pending=list(self.pending), completed=self.completed, failed=self.failed,
                       idle_physics=self.idle_physics, simulation_time=float(self.base.data.time))
        elif command == 'help':
            print('指令：深蹲 / 开合跳 / 高抬腿 / 跳舞 / 跳舞2次 / 先深蹲然后跳舞 / 停止 / 状态 / 重置 / 退出\n'
                  '开合跳执行训练的整段开合跳深蹲组合；停止会等待当前动作结束。重置会重新放置机器人。', flush=True)
        return command != 'quit'

    def begin(self, name):
        self.active = name
        # Repeating an action must retain the old terminal reference for blending.
        self.standing = copy.copy(self.standing)
        self.standing.previous_action = self.standing.previous_action.copy()
        sim = self.policies[name]
        if sim.delay_spec is None:
            self.delay_steps = 0
            delay_ms = 0.
        else:
            delay_ms = self.control_delay_ms
            if delay_ms is None:
                spec = sim.delay_spec
                delay_ms = float(sim.delay_rng.integers(spec['min_steps'], spec['max_steps']+1)
                                 * spec['training_physics_dt'] * 1000)
            self.delay_steps = step_count(delay_ms/1000, self.base.model.opt.timestep)
        # Change the read lag, never discard past commands or reset physical state.
        # Keep this action's lag through the return blend, then return to zero-lag idle.
        sim.motion = align_motion(sim.original_motion, sim.ref_root, self.base.data)
        self.frame = 0
        self.blend_tick = 0
        self._control_boundary = None
        self.state = 'transition'
        self.event('transition', action=name, control_delay_ms=delay_ms)

    def pd_step(self, target):
        sim = self.base
        self.issued_target = np.asarray(target).copy()
        self.issued_action = (self.issued_target-sim.default)/sim.action_scale
        for _ in range(sim.substeps):
            sim.data.ctrl[:] = self.target_history.push(self.issued_target, self.delay_steps)
            sim.mj.mj_step(sim.model, sim.data)
        sim.mj.mj_forward(sim.model, sim.data)

    def policy_step(self, sim, frame):
        # previous_action means the last issued command, including with transport delay.
        sim.previous_action[:] = self.issued_action
        with torch.inference_mode():
            action = sim.actor(torch.from_numpy(sim.observation(frame)[None])).numpy()[0]
        clip = sim.meta['clip_actions']
        if clip is not None:
            action = np.clip(action, -clip, clip)
        if not np.isfinite(action).all():
            raise RuntimeError('Non-finite policy action')
        self.pd_step(sim.default+sim.action_scale*action)
        sim.previous_action[:] = self.issued_action
        if not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all():
            raise RuntimeError('Non-finite MuJoCo state')

    def blended_step(self, target, alpha):
        source = self.standing
        source.motion = align_motion(source.original_motion, source.ref_root, source.data)
        # Previous action must describe what was actually applied to this robot.
        previous = self.issued_action.copy()
        actions = []
        for sim, frame in ((source, self.standing_frame), (target, 0)):
            sim.previous_action[:] = previous
            with torch.inference_mode():
                action = sim.actor(torch.from_numpy(sim.observation(frame)[None])).numpy()[0]
            clip = sim.meta['clip_actions']
            if clip is not None:
                action = np.clip(action, -clip, clip)
            actions.append(action)
        action = (1 - alpha) * actions[0] + alpha * actions[1]
        # Match the applied target's boundary motion as well as the blend weight;
        # forcing a held first target would abruptly discard existing velocity.
        if self.transition_curve != 'cubic_legacy':
            if self._control_boundary is None:
                history = np.stack(self.control_history)
                self._control_boundary = ControlBoundary(history, self.dt, min(.3, self.transition_steps*self.dt/3))
            desired = self.base.default+self.base.action_scale*action
            applied = self._control_boundary.apply(desired, (self.blend_tick+1)*self.dt)
            action = (applied-self.base.default)/self.base.action_scale
        if not np.isfinite(action).all():
            raise RuntimeError('Non-finite transition action')
        self.pd_step(self.base.default + self.base.action_scale * action)
        target.previous_action[:] = action
        source.previous_action[:] = action

    def fallen(self):
        sim = self.base
        return (not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all()
                or sim.data.xpos[sim.root_id, 2] < 0.35
                or sim.data.xmat[sim.root_id].reshape(3, 3)[2, 2] < 0.5)

    def tick(self):
        before = self.base.data.time
        if self.state == 'idle' and self.pending and self.idle_ticks >= 25:
            self.begin(self.pending.popleft())
        if self.state in ('transition', 'returning'):
            returning = self.state == 'returning'
            if self.transition_curve == 'cubic_legacy':
                t = min(1.0, (self.blend_tick+1) / self.transition_steps)
                alpha = t*t*(3-2*t)
            else:
                t = min(1.0, self.blend_tick / (self.transition_steps-1))
                alpha = quintic_blend(t)
            target = self.return_target if returning else self.policies[self.active]
            self.blended_step(target, alpha)
            self.blend_tick += 1
            if t == 1:
                target.previous_action[:] = self.issued_action
                if returning:
                    self.standing, self.standing_frame = target, 0
                    self.state, self.idle_ticks = 'idle', 0
                    self.delay_steps = 0
                    self.event('waiting', physics=self.idle_physics)
                else:
                    self.state = 'playing'
                    self.event('started', action=self.active)
        elif self.state == 'playing':
            sim = self.policies[self.active]
            self.policy_step(sim, self.frame)
            self.frame += 1
            reasons, _ = sim.tracking_failure(self.frame)
            if reasons:
                self.fault(reasons)
            elif self.frame >= sim.frames - 1:
                self.completed.append(self.active)
                self.event('completed', action=self.active)
                self.hold = sim.data.ctrl.copy()
                if self.idle_controller is not None:
                    self.stand_after_action(sim.previous_action)
                else:
                    self.standing, self.standing_frame = standing_copy(sim, self.frame), 0
                    self.state, self.active, self.idle_ticks = 'idle', None, 0
                    self.event('waiting', physics=self.idle_physics)
        else:
            if self.state == 'idle' and self.idle_controller is not None:
                self.policy_step(self.standing, 0)
                self.idle_physics_steps += 1
                self.idle_ticks = self.idle_ticks + 1 if self.stable() else 0
                goal = self.standing.motion['body_pos_w'][0, self.standing.ref_root, :2]
                if np.linalg.norm(self.base.data.qpos[:2] - goal) > .25:
                    self.fault(['standing_drift'])
            elif self.state != 'fault':
                # Explicit fallback for sessions without a verified standing expert.
                self.idle_ticks += 1
        if self.state != 'fault' and self.fallen():
            self.fault(['unstable_pose'])
        self.steps += 1
        if self.base.data.time > before:
            self.physics_steps += 1
            self.control_history.append(self.issued_target.copy())

    def fault(self, reasons):
        self.failed.append({'action': self.active, 'frame': self.frame, 'reasons': reasons})
        self.event('failed', action=self.active, frame=self.frame, reasons=reasons)
        self.pending.clear()
        self.hold = self.base.data.qpos[self.base.qpos_ids].copy()
        self.state = 'fault'


def discover_paths(root):
    result = {}
    for name, (folder, _) in ACTIONS.items():
        runs = sorted((root / folder).glob('run_*/mujoco/best.pt'))
        if runs:
            result[name] = runs[-1]
    return result


def verified_standing(bundle, report):
    data = json.loads(report.read_text())
    if (not data.get('passed') or data.get('seconds', 0) < 120 or len(data.get('cases', [])) < 8
            or data.get('bundle_sha256') != hashlib.sha256(bundle.read_bytes()).hexdigest()):
        raise ValueError('站立策略未通过匹配权重的八起点、120 秒验收，请先运行 standing/evaluate.py。')
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-root', type=Path, default=Path('/home/wzq/motion_models/experts'))
    parser.add_argument('--bundle', action='append', default=[], help='Override: squat=/absolute/bundle.pt')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--steps', type=int, default=0, help='Finite control steps; required for headless.')
    parser.add_argument('--commands', default='', help='Initial command, e.g. 深蹲,高抬腿,开合跳')
    parser.add_argument('--transition-seconds', type=float, default=1.5)
    parser.add_argument('--control-delay-ms', type=float,
                        help='Override delay within the trained range for delayed actions only; default samples each action.')
    parser.add_argument('--transition-curve', choices=['quintic', 'cubic_legacy'], default='quintic',
                        help='quintic: C2 envelope and blended return; cubic_legacy: old switching for comparison')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--standing-bundle', type=Path)
    parser.add_argument('--standing-report', type=Path)
    parser.add_argument('--pause-idle', action='store_true', help='Explicit paused-waiting fallback.')
    parser.add_argument('--command-file', type=Path,
                        default=Path('/home/wzq/motion_data/_system/queues/mujoco_scheduler_commands.txt'))
    args = parser.parse_args()
    if args.steps < 0 or args.transition_seconds <= 0 or (args.headless and not args.steps):
        parser.error('Headless requires positive --steps; transition duration must be positive.')
    torch.set_num_threads(1)
    paths = discover_paths(args.models_root)
    selection = args.models_root / 'standing/selected_policy.json'
    selected = None
    if not args.pause_idle and args.standing_bundle is None and selection.is_file():
        selected = json.loads(selection.read_text())
        # Keep the validated experts pinned; newer unrelated exports are not replacements.
        paths.update({name: Path(path) for name, path in selected.get('action_bundles', {}).items()})
    for value in args.bundle:
        name, sep, path = value.partition('=')
        if not sep or name not in ACTIONS:
            parser.error('--bundle must be action=/path with action squat, jump, highkneelift or dancing')
        paths[name] = Path(path)
    if not paths:
        parser.error('No exported MuJoCo bundles found.')
    if args.pause_idle and args.standing_bundle:
        parser.error('--pause-idle cannot be combined with --standing-bundle.')
    if selected is not None:
        args.standing_bundle = Path(selected['bundle'])
        args.standing_report = Path(selected['validation_report'])
        for name, expected in selected.get('action_bundle_sha256', {}).items():
            if name not in paths or hashlib.sha256(paths[name].read_bytes()).hexdigest() != expected:
                parser.error('动作策略已变化，请重新验证连续切换后更新 standing/selected_policy.json。')
    if args.standing_bundle is not None:
        if args.standing_report is None:
            parser.error('--standing-bundle requires --standing-report.')
        verified_standing(args.standing_bundle, args.standing_report)
    inbox = CommandInbox(args.command_file)
    dispatcher = Dispatcher(paths, args.transition_seconds, args.standing_bundle, args.transition_curve,
                            control_delay_ms=args.control_delay_ms)
    missing = sorted(set(ACTIONS) - set(paths))
    if missing:
        print(f'UNAVAILABLE {missing}', flush=True)
    dispatcher.command('帮助')
    if args.commands:
        dispatcher.command(args.commands)
    incoming = queue.Queue()
    def read_input():
        while True:
            try:
                incoming.put(input('指令> '))
            except EOFError:
                return
    if not args.headless:
        threading.Thread(target=read_input, daemon=True).start()
    viewer = None
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(dispatcher.base.model, dispatcher.base.data)
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -20, 135
    running = True
    try:
        while running and (not args.steps or dispatcher.steps < args.steps) and (viewer is None or viewer.is_running()):
            tic = time.perf_counter()
            for command in inbox.poll():
                incoming.put(command)
            while not incoming.empty():
                try:
                    running = dispatcher.command(incoming.get_nowait())
                    if not running:
                        break
                except ValueError as exc:
                    print(str(exc), flush=True)
            if not running:
                break
            dispatcher.tick()
            if dispatcher.steps % 25 == 0:
                status = {'pid': os.getpid(), 'state': dispatcher.state, 'action': dispatcher.active,
                          'frame': dispatcher.frame, 'pending': list(dispatcher.pending),
                          'completed': dispatcher.completed, 'failed': dispatcher.failed,
                          'idle_physics': dispatcher.idle_physics, 'updated_unix': time.time(),
                          'simulation_time': float(dispatcher.base.data.time)}
                status_path = args.command_file.with_suffix('.status.json')
                temporary = status_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
                temporary.replace(status_path)
            if viewer is not None:
                viewer.cam.lookat[:] = [*dispatcher.base.data.qpos[:2], 0.8]
                viewer.sync()
                time.sleep(max(0, dispatcher.dt - (time.perf_counter() - tic)))
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
        inbox.close()
        status_path = args.command_file.with_suffix('.status.json')
        status_path.write_text(json.dumps({'pid': os.getpid(), 'state': 'exited', 'updated_unix': time.time()}) + '\n')
        report = {'steps': dispatcher.steps, 'completed': dispatcher.completed, 'failed': dispatcher.failed,
                  'transition_curve': dispatcher.transition_curve,
                  'control_delay_ms_override': args.control_delay_ms,
                  'state': dispatcher.state, 'pending': list(dispatcher.pending),
                  'idle_physics': dispatcher.idle_physics, 'simulation_time': dispatcher.base.data.time,
                  'physics_steps': dispatcher.physics_steps, 'idle_physics_steps': dispatcher.idle_physics_steps,
                  'manual_resets': dispatcher.manual_resets,
                  'standing_bundle': str(args.standing_bundle) if args.standing_bundle else None,
                  'bundles': {k: str(v) for k, v in paths.items()}, 'events': dispatcher.events}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print('SCHEDULER_FINISHED', json.dumps(report, ensure_ascii=False), flush=True)
    return 1 if dispatcher.failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
