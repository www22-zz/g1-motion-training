"""Offline reference-contact estimates; no simulator imports or physics claims."""
from pathlib import Path
import hashlib
import math
import xml.etree.ElementTree as ET

import numpy as np

FOOT_NAMES = ('left_ankle_roll_link', 'right_ankle_roll_link')
PROTOCOL = 'sole_contact_v2_cylinder'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rotate_xyzw(q, v):
    q, v = np.asarray(q), np.asarray(v)
    return v + 2 * np.cross(q[..., :3], np.cross(q[..., :3], v) + q[..., 3:4] * v)


def foot_cylinders(urdf):
    """Actual spawned G1 foot collisions are cylinders on this installed runtime.

    Each shape has local centre, unit axis, half-length, radius.
    Do not infer conversion from the config flag: smoke audits spawned USD.
    """
    root = ET.parse(urdf).getroot()
    feet = []
    for name in FOOT_NAMES:
        link = root.find(f"link[@name='{name}']")
        if link is None:
            raise ValueError(f'Missing foot: {name}')
        shapes = []
        for collision in link.findall('collision'):
            cylinder = collision.find('geometry/cylinder')
            if cylinder is None:
                raise ValueError('Expected cylinder foot collisions; review geometry before labelling')
            origin = collision.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            r, p, _ = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
            # Rz(yaw) Ry(pitch) Rx(roll) applied to local z.
            yaw = float(origin.get('rpy', '0 0 0').split()[2])
            axis = np.array([math.cos(yaw)*math.sin(p)*math.cos(r)+math.sin(yaw)*math.sin(r),
                             math.sin(yaw)*math.sin(p)*math.cos(r)-math.cos(yaw)*math.sin(r),
                             math.cos(p)*math.cos(r)])
            shapes.append(np.r_[xyz, axis, float(cylinder.get('length'))/2, float(cylinder.get('radius'))])
        if not shapes:
            raise ValueError('Foot has no collision shapes')
        feet.append(shapes)
    return np.asarray(feet, dtype=np.float64)


def sole_measurements(motion, cylinders, ground_z=0.):
    names = list(motion['body_names'])
    ids = [names.index(name) for name in FOOT_NAMES]
    pos = np.asarray(motion['body_pos_w'][:, ids], dtype=np.float64)
    quat = np.asarray(motion['body_quat_w'][:, ids], dtype=np.float64)
    if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-3):
        raise ValueError('Invalid foot quaternions')
    centres = pos[:, :, None] + rotate_xyzw(quat[:, :, None], cylinders[None, :, :, :3])
    axes = rotate_xyzw(quat[:, :, None], cylinders[None, :, :, 3:6])
    axial = np.clip(np.abs(axes[..., 2]), 0, 1)
    bottoms = (centres[..., 2] - axial*cylinders[None, :, :, 6]
               - np.sqrt(np.maximum(0, 1-axial**2))*cylinders[None, :, :, 7])
    clearance = bottoms.min(axis=-1) - ground_z
    fps = float(np.asarray(motion['fps']).reshape(-1)[0])
    velocity = np.asarray(motion['body_lin_vel_w'][:, ids], dtype=np.float64)
    return clearance, velocity, centres, bottoms-ground_z


def infer_contacts(clearance, fps, on=.012, off=.030, transition_seconds=.020, penetration_limit=.010):
    h = np.asarray(clearance, dtype=np.float64)
    if h.ndim != 2 or h.shape[1] != 2 or len(h) < 2 or not np.isfinite(h).all():
        raise ValueError('Expected finite [frames, left/right] heights')
    if not (np.isfinite([fps, on, off, transition_seconds, penetration_limit]).all()
            and fps > 0 and 0 <= on < off and transition_seconds >= 0 and penetration_limit > 0):
        raise ValueError('Invalid contact thresholds')
    contact = np.zeros(h.shape, dtype=np.uint8)
    contact[0] = h[0] <= on  # Never force initial double support.
    for i in range(1, len(h)):
        contact[i] = np.where(h[i] <= on, 1, np.where(h[i] >= off, 0, contact[i-1]))
    weight = np.ones(h.shape, dtype=np.float32)
    weight[(h > on) & (h < off)] = 0
    weight[h < -penetration_limit] = 0
    radius = int(np.ceil(transition_seconds*fps))
    for side in range(2):
        for change in np.flatnonzero(np.diff(contact[:, side]))+1:
            weight[max(0, change-radius):min(len(h), change+radius+1), side] = 0
    return contact, weight


def segments(mask, fps):
    mask = np.asarray(mask)
    boundaries = np.r_[0, np.flatnonzero(np.any(mask[1:] != mask[:-1], axis=1))+1, len(mask)]
    return [{'start_frame': int(a), 'end_frame_exclusive': int(b),
             'start_s': float(a/fps), 'end_s': float(b/fps),
             'left': int(mask[a, 0]), 'right': int(mask[a, 1])}
            for a, b in zip(boundaries[:-1], boundaries[1:])]


def load_labels(path, motion_path, urdf_path=None):
    with np.load(path, allow_pickle=False) as archive:
        d = {key: archive[key] for key in archive.files}
    with np.load(motion_path, allow_pickle=False) as motion:
        n = len(motion['joint_pos'])
        fps = float(np.asarray(motion['fps']).reshape(-1)[0])
    if str(d['protocol'].item()) != PROTOCOL or str(d['motion_sha256'].item()) != sha256(motion_path):
        raise ValueError('Labels do not match the motion/protocol')
    if urdf_path is not None and str(d['urdf_sha256'].item()) != sha256(urdf_path):
        raise ValueError('Robot collision geometry differs from label source')
    if list(d['foot_names']) != list(FOOT_NAMES) or not np.isclose(float(d['fps']), fps):
        raise ValueError('Foot order or frame rate mismatch')
    for key in ('contact_mask', 'contact_weight', 'sole_clearance_m'):
        if d[key].shape != (n, 2) or not np.isfinite(d[key]).all():
            raise ValueError(f'Invalid {key} shape/values')
    if not np.isin(d['contact_mask'], [0, 1]).all() or not ((d['contact_weight'] >= 0) & (d['contact_weight'] <= 1)).all():
        raise ValueError('Invalid contact labels/weights')
    if not np.isfinite(d['cylinders']).all() or d['cylinders'].ndim != 3 or d['cylinders'].shape[0] != 2 or d['cylinders'].shape[-1] != 8:
        raise ValueError('Invalid cylinder geometry')
    return d
