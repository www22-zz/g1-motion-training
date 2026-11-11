"""Standalone physical MuJoCo playback of an export_mujoco.py bundle.

CPU PyTorch inference, 50 Hz policy, torque-limited position actuators. Reference
poses are used only for the initial state/reset and observations, never to move
the simulated robot at each step. No training or checkpoint writes occur here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

from contact_future_workflow import validate_payload
from temporal_history_workflow import validate_export_metadata
from actor_history import NumpyActorHistory
from temporal_history import (MODEL_CLASS as TEMPORAL_MODEL_CLASS, validate as validate_temporal,
                              make_history_modules, normalize_received, temporal_forward)
from control_delay import NumpyTargetDelay, step_count
from control_delay_workflow import validate_identity as validate_delay_identity
from future_contact_reference import contact_window_numpy
from future_root_reference import root_vertical_numpy
from future_reference import joint_delta_numpy


class PortableActor(torch.nn.Module):
    def __init__(self, state, config):
        super().__init__()
        self.temporal = config['class_name'] == TEMPORAL_MODEL_CLASS
        if config['class_name'] not in ('MLPModel', TEMPORAL_MODEL_CLASS) or config['activation'] != 'elu' or not config['obs_normalization']:
            raise ValueError('Only the local normalized ELU MLP actor is supported.')
        if self.temporal:
            validate_temporal(config.get('encoder_spec'))
            if list(config['hidden_dims']) != [512, 256, 128] or state['mlp.0.weight'].shape[1] != 300:
                raise ValueError('Invalid temporal actor current-state MLP')
        sizes = [state['mlp.0.weight'].shape[1], *config['hidden_dims'], state['mlp.6.weight'].shape[0]]
        layers = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(torch.nn.Linear(n_in, n_out))
            if i < len(sizes) - 2:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers)
        self.mlp.load_state_dict({k.removeprefix('mlp.'): v for k, v in state.items() if k.startswith('mlp.')})
        self.register_buffer('mean', state['obs_normalizer._mean'])
        self.register_buffer('std', state['obs_normalizer._std'])
        self.input_dimension = 672 if self.temporal else sizes[0]
        if self.temporal:
            if self.mean.shape != (1, 300) or self.std.shape != (1, 300):
                raise ValueError('Temporal actor must share current-state normalization across time')
            self.history_encoder, self.history_projection = make_history_modules()
            for name in ('history_encoder', 'history_projection'):
                getattr(self, name).load_state_dict({k.removeprefix(name+'.'): v for k, v in state.items()
                                                    if k.startswith(name+'.')}, strict=True)
        self.eval()

    def forward(self, obs):
        if self.temporal:
            return temporal_forward(self.mlp, self.history_encoder, self.history_projection,
                                    normalize_received(obs, self.mean, self.std))
        return self.mlp((obs - self.mean) / (self.std + 1e-2))


def playback_physics_dt(meta, requested=None):
    """Keep the exported control clock; refine only MuJoCo integration."""
    source_dt = float(meta['physics_dt'])
    control_dt = float(meta['control_dt'])
    dt = min(source_dt, 0.0025) if requested is None else float(requested)
    if not all(np.isfinite(x) and x > 0 for x in (source_dt, control_dt, dt)):
        raise ValueError('Physics and control intervals must be finite and positive.')
    steps = control_dt / dt
    if round(steps) < 1 or not np.isclose(steps, round(steps), rtol=0, atol=1e-8):
        raise ValueError('Control interval must be an integer number of physics steps.')
    return dt


def build_model(meta, physics_dt=None):
    import mujoco as mj
    urdf = Path(meta['urdf'])
    if 'urdf_sha256' in meta and hashlib.sha256(urdf.read_bytes()).hexdigest() != meta['urdf_sha256']:
        raise ValueError('Robot description differs from the exported bundle.')
    collision_shape = meta.get('collision_shape', 'capsule')
    if collision_shape not in ('capsule', 'cylinder'):
        raise ValueError('Unsupported collision shape.')
    package = urdf.parents[2]
    tree = ET.parse(urdf)
    root = tree.getroot()
    for mesh in root.iter('mesh'):
        name = mesh.get('filename')
        if name.startswith('package://unitree_description/'):
            mesh.set('filename', str(package / name.removeprefix('package://unitree_description/')))
    extension = ET.SubElement(root, 'mujoco')
    ET.SubElement(extension, 'compiler', discardvisual='false', fusestatic='false')
    fixed = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'converted.xml'
        mj.mj_saveLastXML(str(path), fixed)
        root = ET.parse(path).getroot()
    ET.SubElement(root, 'option', timestep=str(playback_physics_dt(meta, physics_dt)), integrator='implicitfast',
                  gravity='0 0 -9.81', iterations='100')
    world = root.find('worldbody')
    ET.SubElement(world.find("body[@name='pelvis']"), 'freejoint', name='floating_base')
    # Visual-only floor treatment; retain the original collision plane/friction.
    assets = root.find('asset')
    if assets is None:
        assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'texture', name='playback_floor_checker', type='2d',
                  builtin='checker', width='512', height='512',
                  rgb1='0.035 0.075 0.14', rgb2='0.10 0.19 0.31')
    ET.SubElement(assets, 'material', name='playback_floor_material',
                  texture='playback_floor_checker', texuniform='true', texrepeat='2 2',
                  reflectance='0.35', shininess='0.5', specular='0.4')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='20 20 0.1',
                  material='playback_floor_material', friction='0.8 0.02 0.001')
    ET.SubElement(world, 'light', pos='0 -2 5', dir='0 0 -1', directional='true',
                  ambient='0.2 0.2 0.22', diffuse='0.8 0.8 0.8', specular='0.3 0.3 0.3')
    joints = {j.get('name'): j for j in root.iter('joint')}
    actuators = ET.SubElement(root, 'actuator')
    for i, name in enumerate(meta['joint_names']):
        joints[name].set('armature', str(meta['armature'][i]))
        limit = meta['effort_limit'][i]
        ET.SubElement(actuators, 'position', name=name, joint=name,
                      kp=str(meta['stiffness'][i]), kv=str(meta['damping'][i]),
                      forcelimited='true', forcerange=f'{-limit} {limit}')
    # Legacy bundles retain their capsule conversion. New audited exports state
    # the actual spawned geometry explicitly (this host currently uses cylinders).
    for geom in root.iter('geom'):
        if geom.get('type') == 'cylinder' and collision_shape == 'capsule':
            geom.set('type', 'capsule')
        if geom.get('contype', '1') != '0' and geom.get('name') != 'floor':
            geom.set('group', '3')
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class Simulation:
    def __init__(self, bundle, motion_path, physics_dt=None, control_delay_ms=None, delay_seed=42):
        import mujoco as mj
        self.mj = mj
        self.meta = meta = bundle['metadata']
        self.history_spec = meta.get('actor_history')
        self.actor_history = NumpyActorHistory(self.history_spec['mode']) if self.history_spec is not None else None
        if self.history_spec is not None and type(self).observation is not Simulation.observation:
            raise ValueError('History policies require sensor noise in current_observation(), before caching; do not override observation().')
        self._history_tick = 0
        self.delay_spec = validate_delay_identity(meta.get('control_delay'))
        self.delay_override_ms = control_delay_ms
        self.delay_rng = np.random.default_rng(delay_seed)
        if control_delay_ms is not None:
            step_count(control_delay_ms / 1000, float(physics_dt) if physics_dt is not None else playback_physics_dt(meta))
        self.target_delay = None
        self.current_delay_ms = 0.
        if meta['format_version'] != 1:
            raise ValueError('Unsupported bundle version.')
        if hashlib.sha256(motion_path.read_bytes()).hexdigest() != meta['motion_sha256']:
            raise ValueError('Motion differs from the exported checkpoint data.')
        with np.load(motion_path, allow_pickle=False) as data:
            self.motion = {key: data[key] for key in data.files}
        if str(self.motion['quaternion_order'].item()) != 'xyzw':
            raise ValueError('Expected IsaacLab 3 xyzw motion.')
        if list(self.motion['joint_names']) != meta['joint_names']:
            raise ValueError('Motion joint ordering differs from the export.')
        if not np.isclose(float(self.motion['fps'].item()) * meta['control_dt'], 1.0):
            raise ValueError('Motion/control rates differ.')
        self.model = build_model(meta, physics_dt)
        self.data = mj.MjData(self.model)
        self.future = validate_export_metadata(meta)
        self.root_future = meta.get('future_root_reference')
        self.contact_future = meta.get('future_contact_reference')
        self.future_contact_data = (validate_payload(self.contact_future, bundle.get('future_contact_data'))
                                    if self.contact_future is not None else None)
        if self.contact_future is not None and self.contact_future['frame_count'] != len(self.motion['joint_pos']):
            raise ValueError('Portable contact reference length differs from the motion')
        self.actor = PortableActor(bundle['actor_state_dict'], meta['actor_config'])
        expected_dimension = 160 + (self.future['dimension'] if self.future else 0) + (self.root_future['dimension'] if self.root_future else 0) + (self.contact_future['dimension'] if self.contact_future else 0) + (self.history_spec['dimension'] if self.history_spec else 0)
        if self.actor.input_dimension != expected_dimension:
            raise ValueError('Actor input dimension does not match the observation metadata')
        self.joint_ids = np.array([self.model.joint(n).id for n in meta['joint_names']])
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids]
        self.root_id = self.model.body('pelvis').id
        self.anchor_id = self.model.body(meta['anchor_body_name']).id
        names = list(self.motion['body_names'])
        self.ref_root = names.index('pelvis')
        if self.root_future is not None:
            self.ref_future_root = names.index(self.root_future['body_name'])
            for key in ('body_pos_w', 'body_lin_vel_w'):
                if self.motion[key].shape != (len(self.motion['joint_pos']), len(names), 3) or not np.isfinite(self.motion[key][:, self.ref_future_root]).all():
                    raise ValueError('Invalid portable root reference data')
        self.ref_anchor = names.index(meta['anchor_body_name'])
        self.body_ids = np.array([self.model.body(n).id for n in meta['body_names']])
        self.ref_body_ids = np.array([names.index(n) for n in meta['body_names']])
        self.default = np.asarray(meta['default_joint_pos'])
        self.action_scale = np.asarray(meta['action_scale'])
        self.frames = len(self.motion['joint_pos'])
        self.substeps = round(meta['control_dt'] / self.model.opt.timestep)
        if not np.isclose(self.substeps * self.model.opt.timestep, meta['control_dt']):
            raise ValueError('Control interval must be an integer number of physics steps.')
        if self.model.nq != 36 or self.model.nv != 35 or self.model.nu != 29:
            raise ValueError('Expected floating-base 29-joint G1.')
        self.previous_action = np.zeros(29, dtype=np.float32)

    def set_state(self, root_pose, root_com_velocity, joint_pos, joint_vel):
        from scipy.spatial.transform import Rotation
        mj, data = self.mj, self.data
        mj.mj_resetData(self.model, data)
        data.qpos[:3] = root_pose[:3]
        data.qpos[3:7] = np.asarray(root_pose[3:7])[[3, 0, 1, 2]]
        data.qpos[self.qpos_ids] = joint_pos
        rotation = Rotation.from_quat(root_pose[3:7]).as_matrix()
        world_omega = np.asarray(root_com_velocity[3:])
        # MuJoCo free translation is link-origin velocity; Isaac's alias is COM velocity.
        data.qvel[:3] = root_com_velocity[:3] - np.cross(world_omega, rotation @ self.model.body_ipos[self.root_id])
        data.qvel[3:6] = rotation.T @ world_omega
        data.qvel[self.qvel_ids] = joint_vel
        self.previous_action[:] = 0
        self._history_tick = 0
        if self.actor_history is not None: self.actor_history.reset()
        data.ctrl[:] = joint_pos
        mj.mj_forward(self.model, data)
        selected_ms = self.delay_override_ms
        if selected_ms is None and self.delay_spec is not None:
            ticks = self.delay_rng.integers(self.delay_spec['min_steps'], self.delay_spec['max_steps'] + 1)
            selected_ms = float(ticks * self.delay_spec['training_physics_dt'] * 1000)
        self.current_delay_ms = 0. if selected_ms is None else float(selected_ms)
        self.target_delay = (None if selected_ms is None else
            NumpyTargetDelay(data.qpos[self.qpos_ids].copy(), step_count(selected_ms / 1000, float(self.model.opt.timestep))))

    def reset(self, frame):
        motion = self.motion
        self.set_state(np.r_[motion['body_pos_w'][frame, self.ref_root], motion['body_quat_w'][frame, self.ref_root]],
                       np.r_[motion['body_lin_vel_w'][frame, self.ref_root], motion['body_ang_vel_w'][frame, self.ref_root]],
                       motion['joint_pos'][frame], motion['joint_vel'][frame])

    def current_observation(self, frame):
        from scipy.spatial.transform import Rotation
        data, meta, motion = self.data, self.meta, self.motion
        root_rotation = data.xmat[self.root_id].reshape(3, 3)
        anchor_rotation = data.xmat[self.anchor_id].reshape(3, 3)
        target_rotation = Rotation.from_quat(motion['body_quat_w'][frame, self.ref_anchor]).as_matrix()
        position = anchor_rotation.T @ (motion['body_pos_w'][frame, self.ref_anchor] - data.xpos[self.anchor_id])
        orientation = (anchor_rotation.T @ target_rotation)[:, :2].reshape(-1)
        omega = data.qvel[3:6]
        com_velocity_b = root_rotation.T @ data.qvel[:3] + np.cross(omega, self.model.body_ipos[self.root_id])
        obs = np.concatenate((motion['joint_pos'][frame], motion['joint_vel'][frame], position, orientation,
                               com_velocity_b, omega, data.qpos[self.qpos_ids] - self.default,
                               data.qvel[self.qvel_ids], self.previous_action)).astype(np.float32)
        if self.future is not None:
            obs = np.concatenate([obs, joint_delta_numpy(motion['joint_pos'], frame,
                self.future['offsets_frames'], self.future['mode']=='on')])
        if getattr(self, 'root_future', None) is not None:
            obs = np.concatenate([obs, root_vertical_numpy(
                motion['body_pos_w'][:, self.ref_future_root, 2],
                motion['body_lin_vel_w'][:, self.ref_future_root, 2], frame,
                self.root_future['offsets_frames'], self.root_future['mode']=='on')])
        if getattr(self, 'contact_future', None) is not None:
            if len(self.future_contact_data['mask']) != len(motion['joint_pos']):
                raise ValueError('Contact and kinematic playback reference lengths differ')
            obs = np.concatenate([obs, contact_window_numpy(
                self.future_contact_data['mask'], self.future_contact_data['weight'], frame,
                self.contact_future['offsets_frames'], self.contact_future['mode']=='on')])
        return obs

    def observation(self, frame):
        # Sensor corruption belongs in current_observation(), before history.
        # Cache once per control frame, so readers never resample old noise.
        history = getattr(self, 'actor_history', None)
        if history is not None and history.ready(self._history_tick):
            return history.cached.copy()
        current = self.current_observation(frame)
        return current if history is None else history.observe(current, self._history_tick)

    def check_probes(self, probes):
        import copy
        delay_rng_state = copy.deepcopy(self.delay_rng.bit_generator.state)
        results = []
        for probe in probes:
            self.set_state(*(np.asarray(probe[k]) for k in ('root_pose', 'root_com_velocity', 'joint_pos', 'joint_vel')))
            self.previous_action[:] = np.asarray(probe.get('previous_action', np.zeros(29)))
            if self.actor_history is not None:
                frames = probe.get('actor_history_frames')
                if frames is None: raise ValueError('History probes require a causal history snapshot')
                self.actor_history.restore(np.asarray(frames), self._history_tick)
            obs = self.observation(probe['frame'])
            reference = probe['obs'].numpy()[0]
            with torch.inference_mode():
                act = self.actor(torch.from_numpy(obs[None])).numpy()
            results.append({'frame': probe['frame'], 'observation_max_error': float(np.max(np.abs(obs - reference))),
                            'action_max_error': float(np.max(np.abs(act - probe['action'].numpy())))})
        if any(p['observation_max_error'] > 2e-4 or p['action_max_error'] > 2e-3 for p in results):
            raise ValueError(f'Isaac/MuJoCo observation parity failed: {results}')
        self.delay_rng.bit_generator.state = delay_rng_state
        return results

    def step(self, frame):
        obs = self.observation(frame)
        with torch.inference_mode():
            action = self.actor(torch.from_numpy(obs[None])).numpy()[0]
        if not np.isfinite(action).all():
            raise RuntimeError('Non-finite policy action.')
        clip = self.meta['clip_actions']
        if clip is not None:
            action = np.clip(action, -clip, clip)
        self.previous_action[:] = action
        target = self.default + self.action_scale * action
        if self.target_delay is None:
            self.data.ctrl[:] = target
        for _ in range(self.substeps):
            if self.target_delay is not None:
                self.data.ctrl[:] = self.target_delay.push(target)
            self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)
        self._history_tick += 1
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError('Non-finite MuJoCo state.')

    def tracking_failure(self, frame):
        from scipy.spatial.transform import Rotation
        settings = self.meta['termination']
        anchor_height = abs(self.data.xpos[self.anchor_id, 2] - self.motion['body_pos_w'][frame, self.ref_anchor, 2])
        reference_rotation = Rotation.from_quat(self.motion['body_quat_w'][frame, self.ref_anchor]).as_matrix()
        # z component of inverse-rotated unit gravity, exactly as bad_anchor_ori.
        gravity_error = abs(reference_rotation[2, 2] - self.data.xmat[self.anchor_id].reshape(3, 3)[2, 2])
        names = list(self.motion['body_names'])
        errors = [abs(self.data.xpos[self.model.body(name).id, 2] -
                      self.motion['body_pos_w'][frame, names.index(name), 2])
                  for name in settings['end_effector_names']]
        reasons = []
        if anchor_height > settings['anchor_height']:
            reasons.append('anchor_height')
        if gravity_error > settings['anchor_gravity_z']:
            reasons.append('anchor_orientation')
        if max(errors) > settings['end_effector_height']:
            reasons.append('end_effector_height')
        return reasons, float(anchor_height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--motion_file', type=Path)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--steps', type=int, default=0, help='0: continuously repeat; headless default: one clip.')
    parser.add_argument('--start_frame', type=int, default=0)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--physics_dt', type=float, help='MuJoCo step in seconds; default: at most 0.0025. Use 0.005 to reproduce the old playback.')
    parser.add_argument('--control_delay_ms', type=float, help='Fixed delay in ms, including for legacy policies; default inherits bundle, legacy defaults zero.')
    parser.add_argument('--delay_seed', type=int, default=42, help='Seed for per-episode delay sampling.')
    args = parser.parse_args()
    torch.set_num_threads(1)
    bundle = torch.load(args.bundle, map_location='cpu', weights_only=True)
    motion_path = args.motion_file or Path(bundle['metadata']['motion_file'])
    sim = Simulation(bundle, motion_path, physics_dt=args.physics_dt, control_delay_ms=args.control_delay_ms, delay_seed=args.delay_seed)
    if not 0 <= args.start_frame < sim.frames - 1 or args.steps < 0:
        parser.error('Invalid start frame or step count.')
    parity = sim.check_probes(bundle['probes'])
    print('ISAAC_MUJOCO_PARITY_PASS', json.dumps(parity), flush=True)
    print('PHYSICAL_POLICY_PLAYBACK: CPU inference; torque-limited PD; no per-frame pose writeback.', flush=True)
    print(f'PLAYBACK_TIMING physics_dt={sim.model.opt.timestep} control_dt={sim.meta["control_dt"]} substeps={sim.substeps} exported_physics_dt={sim.meta["physics_dt"]}', flush=True)
    sim.reset(args.start_frame)
    print('CONTROL_DELAY ' + json.dumps({'recipe':sim.delay_spec, 'override_ms':args.control_delay_ms, 'first_episode_ms':sim.current_delay_ms}), flush=True)
    viewer = None
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 135
        reference_center = np.median(sim.motion['body_pos_w'][:, sim.ref_root], axis=0)
        viewer.cam.lookat = [reference_center[0], reference_center[1], 0.8]
    limit = args.steps or (sim.frames - 1 - args.start_frame if args.headless else float('inf'))
    total, frame, attempts, completions, failures = 0, args.start_frame, 0, 0, 0
    errors = []
    try:
        while total < limit and (viewer is None or viewer.is_running()):
            tic = time.perf_counter()
            sim.step(frame)
            frame += 1
            total += 1
            reasons, anchor_error = sim.tracking_failure(frame)
            fallen = bool(reasons)
            error = float(np.linalg.norm(sim.data.xpos[sim.body_ids] - sim.motion['body_pos_w'][frame, sim.ref_body_ids], axis=-1).mean())
            errors.append(error)
            if fallen or frame >= sim.frames - 1:
                attempts += 1
                failures += int(fallen)
                completions += int(not fallen)
                print(f'MUJOCO_ATTEMPT {attempts} result={"FAILED" if fallen else "COMPLETED"} '
                      f'frame={frame}/{sim.frames - 1} anchor_height_error={anchor_error:.4f} '
                      f'mean_world_body_error_m={np.mean(errors):.4f} failure_reasons={reasons}', flush=True)
                sim.reset(args.start_frame)
                frame = args.start_frame
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0, sim.meta['control_dt'] - (time.perf_counter() - tic)))
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
    report = {'bundle': str(args.bundle.resolve()), 'steps': total, 'completed_attempts': completions,
              'physics_dt': sim.model.opt.timestep, 'exported_physics_dt': sim.meta['physics_dt'],
              'control_dt': sim.meta['control_dt'], 'substeps': sim.substeps,
              'control_delay': sim.delay_spec, 'delay_override_ms': args.control_delay_ms, 'delay_seed': args.delay_seed,
              'failed_attempts': failures, 'mean_world_body_error_m': float(np.mean(errors)) if errors else None,
              'parity': parity, 'note': 'MuJoCo contact/solver dynamics differ from PhysX; no deployment guarantee.'}
    print('MUJOCO_FINISHED', json.dumps(report), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
