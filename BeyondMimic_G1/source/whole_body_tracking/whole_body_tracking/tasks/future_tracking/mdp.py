"""Observation adapter for the existing flat/contact tracking command."""
import torch
from whole_body_tracking.utils.future_reference import frame_offsets, joint_delta_torch


def future_joint_positions(env, command_name, offsets_seconds, enabled):
    command = env.command_manager.get_term(command_name)
    fps = float(command.motion.fps.reshape(-1)[0])
    key = (tuple(offsets_seconds), fps, command.motion.joint_pos.device)
    cache = getattr(command, '_future_reference_offset_cache', None)
    if cache is None:
        cache = command._future_reference_offset_cache = {}
    if key not in cache:
        cache[key] = torch.tensor(frame_offsets(offsets_seconds, fps),
                                  device=command.motion.joint_pos.device, dtype=torch.long)
    # Command owns a validated current-frame clock. Avoid GPU->CPU bounds
    # synchronization in every actor/critic observation at every control step.
    return joint_delta_torch(command.motion.joint_pos, command.time_steps, cache[key], enabled, validate=False)
