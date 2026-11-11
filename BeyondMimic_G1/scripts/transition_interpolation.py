"""Boundary-preserving trajectory smoothing and C2 policy crossfades."""
import numpy as np
from scipy.linalg import solve
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp


def quintic_blend(t):
    t = np.clip(t, 0., 1.)
    return t**3*(10.+t*(-15.+6.*t))


class ControlBoundary:
    """Short C2 entry envelope retaining the applied target's velocity/accel.

    This blends controller targets, never robot state. Damped extrapolation avoids
    extending a noisy acceleration estimate across the whole policy crossfade.
    """
    def __init__(self, history, dt, seconds=.3):
        history = np.asarray(history, dtype=float)
        if history.ndim != 2 or len(history) != 3 or not np.isfinite(history).all() or dt <= 0 or seconds <= 0:
            raise ValueError('Invalid control boundary history or timing')
        self.position = history[-1].copy()
        self.velocity = (3*history[-1]-4*history[-2]+history[-3])/(2*dt)
        self.acceleration = (history[-1]-2*history[-2]+history[-3])/dt**2
        self.seconds = seconds
        self.tau = min(.08, seconds/3)

    def apply(self, desired, seconds):
        t = max(0., seconds)
        decay = np.exp(-t/self.tau)
        predicted = (self.position+self.velocity*self.tau*(1-decay)
                     +.5*(self.acceleration+self.velocity/self.tau)*t*t*decay)
        weight = quintic_blend(t/self.seconds)
        return (1-weight)*predicted+weight*desired


def minimum_jerk_smooth(values, strength=64., fixed_frames=3):
    """Penalize third finite differences, preserving boundary position/v/a.

    Holding three samples at either end keeps their one-sided discrete first and
    second differences identical. This does not impose zero speed at a moving
    endpoint. Caller must check geometry/limits before publishing a reference.
    """
    y = np.asarray(values, dtype=float)
    if y.ndim != 2 or len(y) < 2*fixed_frames+1 or fixed_frames < 3:
        raise ValueError('Need at least three fixed samples at each boundary')
    if not np.isfinite(y).all() or not np.isfinite(strength) or strength < 0:
        raise ValueError('Expected finite trajectory and nonnegative strength')
    n = len(y)
    d = np.diff(np.eye(n), n=3, axis=0)
    matrix = np.eye(n)+strength*d.T@d
    interior = np.arange(fixed_frames, n-fixed_frames)
    boundary = np.r_[np.arange(fixed_frames), np.arange(n-fixed_frames, n)]
    result = y.copy()
    result[interior] = solve(matrix[np.ix_(interior, interior)],
                            y[interior]-matrix[np.ix_(interior, boundary)]@y[boundary],
                            assume_a='pos')
    return result


def resample_c2(position, quaternion_xyzw, joints, input_fps, times, transition_windows=None):
    """C2 translation/joint splines and continuous angular-rate/acceleration SO3.

    No quaternion-component interpolation, angle wrapping, clipping or zero-speed
    endpoint assumptions. Overshoot must be checked against robot geometry/limits.
    """
    position, quaternion_xyzw, joints, times = map(np.asarray, (position, quaternion_xyzw, joints, times))
    if (len(position) < 2 or quaternion_xyzw.shape != (len(position), 4)
            or position.shape != (len(position), 3) or len(joints) != len(position)
            or not np.isfinite(input_fps) or input_fps <= 0
            or not all(np.isfinite(x).all() for x in (position, quaternion_xyzw, joints, times))):
        raise ValueError('Invalid C2 resampling input')
    knots = np.arange(len(position))/input_fps
    if (times < knots[0]).any() or (times > knots[-1]+1e-9).any():
        raise ValueError('Resampling may not extrapolate outside the reference')
    times = np.minimum(times, knots[-1])
    smooth_position = CubicSpline(knots, position)(times)
    smooth_rotation = RotationSpline(knots, Rotation.from_quat(quaternion_xyzw))(times)
    smooth_joints = CubicSpline(knots, joints)(times)
    if transition_windows is None:
        return smooth_position, smooth_rotation.as_quat(), smooth_joints
    # Keep active motion's legacy interpolation. Limit the spline correction to
    # approved transition windows; a C2 envelope fades the correction at edges.
    lower = np.floor(times*input_fps).astype(int).clip(0, len(position)-1)
    upper = np.minimum(lower+1, len(position)-1)
    blend = (times*input_fps-lower)[:, None]
    linear_position = position[lower]*(1-blend)+position[upper]*blend
    linear_joints = joints[lower]*(1-blend)+joints[upper]*blend
    linear_rotation = Slerp(knots, Rotation.from_quat(quaternion_xyzw))(times)
    weight = np.zeros(len(times))
    for a, b in transition_windows:
        if a >= b:
            raise ValueError('Invalid transition window for resampling')
        left, right = a/input_fps, b/input_fps
        edge = min(3/input_fps, (right-left)/2)
        weight = np.maximum(weight, quintic_blend((times-left)/edge)*quintic_blend((right-times)/edge))
    rotation_delta = (linear_rotation.inv()*smooth_rotation).as_rotvec()
    return (linear_position+weight[:, None]*(smooth_position-linear_position),
            (linear_rotation*Rotation.from_rotvec(weight[:, None]*rotation_delta)).as_quat(),
            linear_joints+weight[:, None]*(smooth_joints-linear_joints))
