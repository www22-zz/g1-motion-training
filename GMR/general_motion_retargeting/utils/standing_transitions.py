"""Add standing bookends to GMR motion without changing its original frames.

World Z is up, root quaternions are xyzw, and scalar joints follow MuJoCo qpos.
This constructs a kinematic reference, not a balance or planted-foot controller.
"""

import copy

import mujoco as mj
import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation


FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def joint_names(model):
    """Require the free-root/scalar-joint layout used by GMR's G1 outputs."""
    if (model.njnt < 2 or int(model.jnt_type[0]) != int(mj.mjtJoint.mjJNT_FREE)
            or model.jnt_qposadr[0] != 0
            or any(int(t) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
                   for t in model.jnt_type[1:])):
        raise ValueError("Expected one free root followed by scalar joints")
    return [model.joint(i).name for i in range(1, model.njnt)]


def g1_standing_pose(model, overrides=None):
    """Comfortable G1 stance; optional overrides map joint names to radians."""
    names = joint_names(model)
    expected = {f"{side}_{part}_joint" for side in ("left", "right")
                for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch",
                             "ankle_roll", "shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                             "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")}
    expected |= {f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")}
    if set(names) != expected:
        raise ValueError("The default stance requires a 29-joint G1 model")
    values = dict.fromkeys(names, 0.)
    for side, sign in (("left", 1), ("right", -1)):
        for part, angle in (("hip_pitch", -.1), ("knee", .2), ("ankle_pitch", -.1),
                            ("shoulder_pitch", .2), ("shoulder_roll", sign * .2), ("elbow", .3)):
            values[f"{side}_{part}_joint"] = angle
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, dict) or set(overrides) - set(names):
        raise ValueError("Standing pose must map known G1 joint names to angles in radians")
    if any(isinstance(v, (bool, str)) or not np.isscalar(v) for v in overrides.values()):
        raise ValueError("Standing joint angles must be finite numbers")
    values.update(overrides)
    angles = np.asarray([values[n] for n in names], dtype=float)
    check_joint_limits(model, angles[None])
    return angles


def check_joint_limits(model, angles):
    if not np.isfinite(angles).all():
        raise ValueError("Joint positions must be finite")
    limited = model.jnt_limited[1:].astype(bool)
    limits = model.jnt_range[1:]
    invalid = limited & ((angles < limits[:, 0] - 1e-5)
                         | (angles > limits[:, 1] + 1e-5))
    if invalid.any():
        frame, joint = np.argwhere(invalid)[0]
        raise ValueError(f"Joint limit exceeded: {model.joint(joint + 1).name}, frame {frame}; "
                         "change the stance, transition duration or boundary mode (no clipping is applied)")


class FootGeometry:
    """Analytic world-Z support of primitive collision geometries."""

    def __init__(self, model, bodies=FOOT_BODIES):
        self.model, self.data = model, mj.MjData(model)
        if len(bodies) != 2 or len(set(bodies)) != 2:
            raise ValueError("Specify two distinct foot bodies")
        self.bodies = list(bodies)
        self.body_ids, self.groups = [], []
        supported = {int(t) for t in (mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_CAPSULE,
                                     mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_BOX,
                                     mj.mjtGeom.mjGEOM_ELLIPSOID)}
        for name in bodies:
            body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
            if body < 0:
                raise ValueError(f"Unknown foot body: {name}")
            descendants = {body}
            for child in range(body + 1, model.nbody):
                if model.body_parentid[child] in descendants:
                    descendants.add(child)
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in descendants
                     and (model.geom_contype[g] or model.geom_conaffinity[g])]
            if not geoms or any(int(model.geom_type[g]) not in supported for g in geoms):
                raise ValueError(f"Foot {name} needs primitive collision geometry "
                                 "(sphere/capsule/cylinder/box/ellipsoid); mesh support is not inferred")
            self.body_ids.append(body)
            self.groups.append(geoms)

    def evaluate(self, position, quaternion, angles):
        self.data.qpos[:] = np.r_[position, quaternion[[3, 0, 1, 2]], angles]
        mj.mj_forward(self.model, self.data)
        heights = []
        for geoms in self.groups:
            bottom = []
            for g in geoms:
                kind, size = int(self.model.geom_type[g]), self.model.geom_size[g]
                row = self.data.geom_xmat[g].reshape(3, 3)[2]
                if kind == int(mj.mjtGeom.mjGEOM_SPHERE):
                    extent = size[0]
                elif kind == int(mj.mjtGeom.mjGEOM_CAPSULE):
                    extent = size[0] + size[1] * abs(row[2])
                elif kind == int(mj.mjtGeom.mjGEOM_CYLINDER):
                    extent = size[1] * abs(row[2]) + size[0] * np.sqrt(max(0., 1 - row[2]**2))
                elif kind == int(mj.mjtGeom.mjGEOM_BOX):
                    extent = np.abs(row) @ size
                else:
                    extent = np.linalg.norm(row * size)
                bottom.append(self.data.geom_xpos[g, 2] - extent)
            heights.append(min(bottom))
        return np.asarray(heights), self.data.xpos[self.body_ids].copy()


def _edge_derivatives(values, fps, start, mode):
    zero = np.zeros(values.shape[1])
    if mode == "zero" or len(values) == 1:
        return zero, zero
    velocity = ((values[1] - values[0]) if start else (values[-1] - values[-2])) * fps
    acceleration = zero
    if mode == "acceleration" and len(values) >= 3:
        triplet = values[:3] if start else values[-3:]
        velocity = ((-3 * triplet[0] + 4 * triplet[1] - triplet[2]) if start
                    else (3 * triplet[2] - 4 * triplet[1] + triplet[0])) * fps / 2
        acceleration = (triplet[0] - 2 * triplet[1] + triplet[2]) * fps**2
    return velocity, acceleration


def add_standing_transitions(motion, model, standing, *, transition_seconds=1.5,
                             hold_seconds=.5, entry_seconds=None, exit_seconds=None,
                             clearance_m=.001, max_lift_m=.15, boundary_mode="velocity",
                             foot_bodies=FOOT_BODIES):
    """Return a new motion and JSON-compatible audit; input is never modified."""
    names = joint_names(model)
    if motion.get("standing_transitions") is not None:
        raise ValueError("Motion already has standing_transitions; use the original unpadded input")
    if motion.get("quaternion_order", "xyzw") != "xyzw":
        raise ValueError("GMR root quaternions must use xyzw order")
    fps = float(motion.get("fps", 30.))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    for key, value, allow_zero in (("transition_seconds", transition_seconds, False),
                                   ("hold_seconds", hold_seconds, True),
                                   ("clearance_m", clearance_m, True),
                                   ("max_lift_m", max_lift_m, True)):
        if not np.isfinite(value) or value < 0 or (not allow_zero and value == 0):
            raise ValueError(f"Invalid {key}")
    if boundary_mode not in ("velocity", "acceleration", "zero"):
        raise ValueError("Unknown boundary mode")
    entry_seconds = transition_seconds if entry_seconds is None else entry_seconds
    exit_seconds = transition_seconds if exit_seconds is None else exit_seconds
    counts = []
    for duration in (entry_seconds, exit_seconds):
        if not np.isfinite(duration) or duration <= 0 or duration * fps < 2:
            raise ValueError("Each transition must span at least two frame intervals")
        counts.append(round(duration * fps))
    hold = round(hold_seconds * fps)
    position, quaternion, angles = [np.asarray(motion[k]) for k in ("root_pos", "root_rot", "dof_pos")]
    n = len(position)
    if (n == 0 or position.shape != (n, 3) or quaternion.shape != (n, 4)
            or angles.shape != (n, len(names))):
        raise ValueError("Invalid motion shapes or joint count for this model")
    if any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (position, quaternion, angles)):
        raise ValueError("Motion arrays must contain finite floating-point values")
    if not np.allclose(np.linalg.norm(quaternion, axis=1), 1., atol=1e-3, rtol=0):
        raise ValueError("Root quaternions must have unit length (xyzw)")
    if "joint_names" in motion and list(motion["joint_names"]) != names:
        raise ValueError("Motion joint_names do not match model qpos order")
    for key, value in motion.items():
        if key not in ("root_pos", "root_rot", "dof_pos", "local_body_pos", "joint_names", "link_body_list") and isinstance(value, np.ndarray):
            if value.ndim and len(value) == n:
                raise ValueError(f"Unsupported frame-aligned field {key}; it needs explicit padding/recomputation")
    standing = np.asarray(standing, dtype=float)
    if standing.shape != (len(names),):
        raise ValueError("Standing pose has the wrong joint count")
    check_joint_limits(model, angles)
    check_joint_limits(model, standing[None])
    geometry = FootGeometry(model, foot_bodies)
    pieces, diagnostics = [], []
    for start, steps in zip((True, False), counts):
        index = 0 if start else n - 1
        original_rotation = Rotation.from_quat(quaternion[index])
        # Heading of local X projected into the world XY plane, without Euler singularities.
        forward = original_rotation.as_matrix()[:, 0]
        if np.linalg.norm(forward[:2]) < 1e-6:
            raise ValueError("Endpoint heading is undefined; choose a different action endpoint")
        upright = Rotation.from_euler("z", np.arctan2(forward[1], forward[0]))
        stand_position = position[index].astype(float).copy()
        stand_position[2] = 0.
        stand_quaternion = upright.as_quat()
        heights, _ = geometry.evaluate(stand_position, stand_quaternion, standing)
        stand_position[2] += clearance_m - heights.min()
        endpoint_heights, _ = geometry.evaluate(position[index], quaternion[index], angles[index])
        if endpoint_heights.min() < -1e-5:
            raise ValueError("Original endpoint penetrates the floor; repair it before adding standing transitions")
        ids = np.arange(min(3, n)) if start else np.arange(max(0, n - 3), n)
        # Express neighboring rotations around this endpoint (zero at the join).
        relative = (original_rotation.inv() * Rotation.from_quat(quaternion[ids])).as_rotvec()
        values = np.c_[position[ids], angles[ids], relative]
        endpoint = np.r_[position[index], angles[index], np.zeros(3)]
        stance = np.r_[stand_position, standing, (original_rotation.inv() * upright).as_rotvec()]
        velocity, acceleration = _edge_derivatives(values, fps, start, boundary_mode)
        zero = np.zeros_like(stance)
        derivatives = [[stance, zero, zero], [endpoint, velocity, acceleration]] if start else [
            [endpoint, velocity, acceleration], [stance, zero, zero]]
        times = np.arange(steps + 1) / fps
        interpolated = BPoly.from_derivatives([0., steps / fps], derivatives)(times)
        pos = interpolated[:, :3]
        joints = interpolated[:, 3:-3]
        rot = (original_rotation * Rotation.from_rotvec(interpolated[:, -3:])).as_quat()
        # Preserve the original endpoint clearance and fade toward floor clearance.
        u = np.arange(steps + 1) / steps
        weight = u**3 * (10 + u * (-15 + 6 * u))
        target = ((1 - weight) * clearance_m + weight * endpoint_heights.min()) if start else (
            (1 - weight) * endpoint_heights.min() + weight * clearance_m)
        lifts = []
        for i in range(steps + 1):
            heights, _ = geometry.evaluate(pos[i], rot[i], joints[i])
            lift = max(0., target[i] - heights.min())
            pos[i, 2] += lift
            lifts.append(lift)
        if max(lifts) > max_lift_m + 1e-8:
            raise ValueError(f"Transition needs {max(lifts):.4f} m root lift, above max_lift_m={max_lift_m}; "
                             "review the endpoints and stance")
        stance_parts = (stand_position, stand_quaternion, standing)
        result = []
        for new, stable, original in zip((pos, rot, joints), stance_parts, (position, quaternion, angles)):
            repeated = np.repeat(stable[None], hold, axis=0)
            part = np.vstack((repeated, new[:-1])) if start else np.vstack((new[1:], repeated))
            result.append(part.astype(original.dtype))
        check_joint_limits(model, result[2])
        heights, centers = zip(*(geometry.evaluate(p, q, j) for p, q, j in zip(*result)))
        heights, centers = np.asarray(heights), np.asarray(centers)
        if heights.min() < -1e-5:
            raise ValueError("Serialized transition penetrates the floor")
        diagnostics.append({"side": "entry" if start else "exit", "transition_frames": steps,
                            "transition_seconds": steps / fps, "hold_frames": hold,
                            "maximum_added_root_lift_m": float(max(lifts)),
                            "minimum_foot_clearance_m": heights.min(axis=0).tolist(),
                            "standing_foot_clearance_m": geometry.evaluate(
                                stand_position, stand_quaternion, standing)[0].tolist(),
                            "foot_body_horizontal_travel_m": np.linalg.norm(
                                np.diff(centers[..., :2], axis=0), axis=-1).sum(axis=0).tolist()})
        pieces.append(result)
    output = copy.deepcopy(motion)
    offset = len(pieces[0][0])
    for k, pre, original, post in zip(("root_pos", "root_rot", "dof_pos"), pieces[0],
                                      (position, quaternion, angles), pieces[1]):
        output[k] = np.concatenate((pre, original, post))
        if not np.array_equal(output[k][offset:offset+n], original):
            raise AssertionError("Original motion changed")
    output["fps"] = fps
    output["local_body_pos"] = None  # Per-frame FK cache has a different length now.
    output.pop("transition_smoothing", None)
    for part, join in zip(diagnostics, (offset, offset + n - 1)):
        left = (output["dof_pos"][join] - output["dof_pos"][join-1]) * fps
        right = (output["dof_pos"][join+1] - output["dof_pos"][join]) * fps
        part["join_joint_velocity_jump_rad_s"] = float(np.max(np.abs(right - left)))
    report = {"protocol": "gmr_standing_transitions_v1", "accepted": True, "fps": fps,
              "original_frames": n, "new_frames": len(output["root_pos"]),
              "original_frame_range_zero_based": [offset, offset + n - 1],
              "original_motion_unchanged": True, "quaternion_order": "xyzw",
              "standing_hold_seconds_each": hold / fps,
              "transition_seconds_each": counts[0] / fps if counts[0] == counts[1] else None,
              "boundary_mode": boundary_mode, "clearance_m": clearance_m,
              "max_lift_m": max_lift_m, "foot_bodies": list(foot_bodies),
              "standing_joint_positions": dict(zip(names, standing.tolist())),
              "segments": diagnostics,
              "limitations": "Kinematic reference only; original frames may contain errors. "
                              "Floor lifting can change derivatives. Feet are not horizontally locked; "
                              "no balance, friction, self-collision or policy validation is performed."}
    output["standing_transitions"] = report
    return output, report
