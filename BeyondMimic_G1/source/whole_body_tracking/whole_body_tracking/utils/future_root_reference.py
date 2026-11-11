"""Versioned reference-only root height/vertical velocity window."""
import numpy as np
import torch
try:
    from .future_reference import frame_offsets, OFFSETS_SECONDS
except ImportError:  # Standalone CPU tools add the utilities directory to sys.path.
    from future_reference import frame_offsets, OFFSETS_SECONDS

PROTOCOL = 'reference_root_vertical_v1'
OBSERVATION_NAME = 'future_root_vertical'


def recipe(mode, fps, offsets=OFFSETS_SECONDS, body_name='pelvis'):
    if mode not in ('on', 'off') or body_name != 'pelvis':
        raise ValueError('Expected on/off root window for pelvis')
    return dict(protocol=PROTOCOL, mode=mode, motion_fps=float(fps),
                offsets_seconds=list(map(float, offsets)), offsets_frames=list(frame_offsets(offsets, fps)),
                body_name=body_name, axis='world_z',
                features=['future_root_z_minus_current_reference_root_z', 'future_root_linear_velocity_z'],
                velocity_source='body_lin_vel_w', units=['m', 'm/s'], layout='time_major_dz_vz',
                end_behavior='hold_last_sample_no_wrap', observation_name=OBSERVATION_NAME,
                dimension=2*len(offsets))


def validate_recipe(value, joint_future=None):
    if not isinstance(value, dict): raise ValueError('Missing root future metadata')
    try:
        expected = recipe(value['mode'], value['motion_fps'], value['offsets_seconds'], value['body_name'])
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid root future metadata') from exc
    if any(value.get(k) != v for k,v in expected.items()):
        raise ValueError('Inconsistent root future protocol, units, layout or timing')
    if joint_future is not None and any(value[k] != joint_future[k] for k in ('motion_fps','offsets_seconds','offsets_frames')):
        raise ValueError('Root and joint future windows must share a reference clock')
    return expected


def root_vertical_torch(height, velocity, frames, offsets, enabled=True, validate=True):
    if height.ndim != 1 or velocity.shape != height.shape or len(height) < 1:
        raise ValueError('Root height and velocity must be aligned [T] arrays')
    if height.device != velocity.device or height.dtype != velocity.dtype:
        raise ValueError('Height and velocity tensor types must match')
    frames = torch.as_tensor(frames, device=height.device)
    offset = torch.as_tensor(offsets, device=height.device)
    if frames.ndim != 1 or frames.dtype not in (torch.int32,torch.int64):
        raise ValueError('Expected per-environment integer reference frames')
    if offset.ndim != 1 or not len(offset) or offset.dtype not in (torch.int32,torch.int64):
        raise ValueError('Expected positive integer future offsets')
    if validate:
        if bool(((frames<0)|(frames>=len(height))).any()) or bool((offset<=0).any()):
            raise ValueError('Invalid reference clock or future offsets')
        if not bool(torch.isfinite(height).all() & torch.isfinite(velocity).all()):
            raise ValueError('Non-finite root reference')
    if not enabled:return height.new_zeros((len(frames),2*len(offset)))
    future=(frames[:,None]+offset[None]).clamp_max(len(height)-1)
    return torch.stack((height[future]-height[frames,None],velocity[future]),dim=-1).reshape(len(frames),-1)


def root_vertical_numpy(height, velocity, frame, offsets, enabled=True):
    height=np.asarray(height);velocity=np.asarray(velocity);offsets=np.asarray(offsets)
    if height.ndim!=1 or velocity.shape!=height.shape or len(height)<1:
        raise ValueError('Root height and velocity must be aligned [T] arrays')
    if not np.isfinite(height).all() or not np.isfinite(velocity).all():raise ValueError('Non-finite root reference')
    if not isinstance(frame,(int,np.integer)) or not 0<=frame<len(height):raise ValueError('Invalid current reference frame')
    if offsets.ndim!=1 or not len(offsets) or offsets.dtype.kind not in 'iu' or (offsets<=0).any():
        raise ValueError('Expected positive integer future offsets')
    if not enabled:return np.zeros(2*len(offsets),dtype=np.float32)
    future=np.minimum(frame+offsets,len(height)-1)
    return np.stack((height[future]-height[frame],velocity[future]),axis=-1).reshape(-1).astype(np.float32)
