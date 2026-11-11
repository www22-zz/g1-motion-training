"""Bounded integration checks; no actor, optimizer, or PPO update is created."""
import copy
import json
from pathlib import Path

import numpy as np
import torch


def environment_differences(current, baseline):
    """Compare effective environment settings, allowing only explicit instrumentation."""
    current = json.loads(json.dumps(current, default=str))
    baseline = copy.deepcopy(baseline)
    for side in ('left', 'right'):
        current['scene'].pop(side+'_ground_contact', None)
    for key in ('contact_monitor', 'reference_contact_mismatch'):
        current['rewards'].pop(key, None)
    command = current['commands']['motion']
    for key in ('contact_labels', 'contact_urdf', 'contact_force_threshold'):
        command.pop(key, None)
    command['class_type'] = baseline['commands']['motion']['class_type']
    # The bounded smoke scene may have fewer environments and a different device.
    current['scene']['num_envs'] = baseline['scene']['num_envs']
    current['scene']['terrain']['num_envs'] = baseline['scene']['terrain']['num_envs']
    current['sim']['device'] = baseline['sim']['device']
    result = []

    def visit(a, b, prefix=''):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                if key not in a or key not in b:
                    result.append(prefix+key)
                else:
                    visit(a[key], b[key], prefix+key+'.')
        elif a != b:
            result.append(prefix.rstrip('.'))
    visit(current, baseline)
    return result


def geometry_audit(env, command):
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = env.sim.stage
    results = {}
    for j, side in enumerate(('left', 'right')):
        robot_prim = stage.GetPrimAtPath('/World/envs/env_0/Robot')
        roots = [p for p in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
                 if p.GetName() == f'{side}_ankle_roll_link' and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(roots) != 1:
            raise AssertionError(f'Cannot resolve unique {side} foot prim: {roots}')
        root = roots[0]
        values = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Cylinder):
                cylinder = UsdGeom.Cylinder(prim)
                values.append([float(cylinder.GetHeightAttr().Get())/2, float(cylinder.GetRadiusAttr().Get())])
        expected = command.cylinders[j, :, 6:8].cpu().numpy()
        got = np.asarray(values)
        if got.shape != expected.shape:
            children = [(str(p.GetPath()), str(p.GetTypeName()),
                         {name: str(p.GetAttribute(name).Get()) for name in ('radius', 'height', 'axis') if p.HasAttribute(name)})
                        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())]
            raise AssertionError(f'{side} cylinder count/shape mismatch: {got.shape}, {expected.shape}; prims={children}')
        # Radius/length multiset audit, followed by a world-transform audit below.
        expected_order = np.lexsort((expected[:, 0], expected[:, 1]))
        got_order = np.lexsort((got[:, 0], got[:, 1]))
        if not np.allclose(got[got_order], expected[expected_order], atol=1e-6):
            raise AssertionError(f'{side} spawned cylinder dimensions differ: {values}')
        # Compare local cylinder centre and axis against label geometry, including
        # URDF import rotation. Quaternion sign is irrelevant for the cylinder axis.
        actual_shapes = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Cylinder):
                cap = UsdGeom.Cylinder(prim)
                matrix = UsdGeom.Xformable(prim).GetLocalTransformation()
                centre = np.asarray(matrix.ExtractTranslation())
                axis = {'X': (1.,0.,0.), 'Y': (0.,1.,0.), 'Z': (0.,0.,1.)}[str(cap.GetAxisAttr().Get())]
                from pxr import Gf
                direction = np.asarray(matrix.TransformDir(Gf.Vec3d(*axis)))
                actual_shapes.append((centre, direction))
        unmatched = list(range(len(actual_shapes)))
        for shape in command.cylinders[j].cpu().numpy():
            matches = [k for k in unmatched if np.allclose(actual_shapes[k][0], shape[:3], atol=1e-6)
                       and np.isclose(abs(np.dot(actual_shapes[k][1], shape[3:6])), 1, atol=1e-5)]
            if not matches:
                raise AssertionError(f'{side} cylinder transform mismatch')
            unmatched.remove(matches[0])
        results[side] = {'cylinders': len(values), 'dimensions_and_transforms_match': True}
    return results


def smoke_check(env, wrapped, steps, run_info):
    from whole_body_tracking.utils.checkpoint_runner import reset_motion_env
    command = env.command_manager.get_term('motion')
    baseline = json.loads((Path(run_info['baseline_run'])/'run_info.json').read_text())
    differences = environment_differences(run_info['environment'], baseline['environment'])
    if differences:
        raise AssertionError(f'Unexpected baseline environment differences: {differences}')
    audit = geometry_audit(env, command)
    reference = command.motion
    # Include support, peak left/right lift, and maximum bilateral clearance.
    source = np.load(command.cfg.contact_labels)
    h = source['sole_clearance_m']
    choices = [0, int(np.argmax(h[:,0])), int(np.argmax(h[:,1])), int(np.argmax(h.min(1)))]
    starts = torch.tensor([choices[i % len(choices)] for i in range(env.num_envs)], device=env.device)
    command.set_evaluation_starts(starts)
    reset_motion_env(wrapped)
    initial = command.capture_contact()
    expected_height = torch.as_tensor(h[starts.cpu().numpy()], device=env.device, dtype=torch.float32)
    max_height_error = float((initial['sole_clearance_m']-expected_height).abs().max())
    assert max_height_error < 1e-4, f'Reference/runtime sole geometry error: {max_height_error}'
    obs = wrapped.get_observations()
    obs_shapes = {key: list(value.shape) for key, value in obs.items()}
    samples, phase_checks, ground_seen = [], 0, False
    for index in range(steps):
        expected = command.time_steps.clone()
        _, reward, _, _ = wrapped.step(torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device))
        sample = command.contact_snapshot
        assert torch.equal(sample['frame'], expected), 'Contact reward/reference off by one frame'
        assert torch.equal(sample['target'], command.contact_mask[expected]), 'Incorrect label indexing'
        assert torch.isfinite(reward).all() and torch.isfinite(sample['mismatch']).all()
        assert ((sample['mismatch'] >= 0) & (sample['mismatch'] <= 1)).all()
        phase_checks += 1
        ground_seen |= bool(sample['actual'].any())
        if index in (0, steps-1):
            samples.append({key: value.cpu().tolist() for key, value in sample.items() if key != 'slip_speed_m_s'})
    assert ground_seen, 'Ground contact sensor never reported support'
    # Controlled sensor check: place every robot well above ground, zero gravity
    # is NOT needed; one 20ms step is too short to fall from a 2m offset.
    reset_motion_env(wrapped)
    state = command.robot.data.root_state_w.clone()
    state[:, 2] += 2.
    state[:, 7:] = 0
    command.robot.write_root_state_to_sim(state)
    env.scene.write_data_to_sim()
    wrapped.step(torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device))
    no_contact = bool(~command.contact_snapshot['actual'].any())
    assert no_contact, 'Ground-filtered sensor reports contact in controlled flight'
    command.set_evaluation_starts(None)
    return {'protocol': 'contact_smoke_v1', 'ppo_updates': 0, 'steps': steps,
            'phase_alignment_checks': phase_checks, 'num_envs': env.num_envs,
            'baseline_environment_differences': differences, 'geometry_audit': audit,
            'observation_shapes': obs_shapes, 'ground_contact_seen': ground_seen,
            'controlled_flight_has_no_contact': no_contact, 'samples': samples,
            'reference_runtime_clearance_max_error_m': max_height_error,
            'motion_sha256': run_info['motion_sha256'], 'signature': run_info['signature']}
