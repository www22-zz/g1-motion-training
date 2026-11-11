"""Root window adapter; current/future values come only from the reference."""
import torch
from whole_body_tracking.utils.future_reference import frame_offsets
from whole_body_tracking.utils.future_root_reference import root_vertical_torch


def future_root_vertical(env, command_name, offsets_seconds, enabled, body_name='pelvis'):
    command=env.command_manager.get_term(command_name)
    index=command.cfg.body_names.index(body_name)
    motion=command.motion
    # Access raw storage plus the mapped body index; avoid selecting all tracked
    # bodies from the entire motion tensor on every actor/critic observation.
    body_cache=getattr(command,'_future_root_body_index_cache',None)
    if body_cache is None:body_cache=command._future_root_body_index_cache={}
    if body_name not in body_cache:body_cache[body_name]=int(command.body_indexes[index].item())
    source_index=body_cache[body_name]
    height=motion._body_pos_w[:,source_index,2]
    velocity=motion._body_lin_vel_w[:,source_index,2]
    fps=float(motion.fps.reshape(-1)[0])
    key=(tuple(offsets_seconds),fps,height.device)
    cache=getattr(command,'_future_root_offset_cache',None)
    if cache is None:cache=command._future_root_offset_cache={}
    if key not in cache:cache[key]=torch.tensor(frame_offsets(offsets_seconds,fps),device=height.device,dtype=torch.long)
    return root_vertical_torch(height,velocity,command.time_steps,cache[key],enabled,validate=False)
