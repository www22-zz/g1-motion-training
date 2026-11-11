"""Future reference labels only; never reads simulated future contact forces."""
import torch
from whole_body_tracking.utils.future_reference import frame_offsets
from whole_body_tracking.utils.future_contact_reference import contact_window_torch


def future_foot_contact(env,command_name,offsets_seconds,enabled):
    command=env.command_manager.get_term(command_name)
    fps=float(command.motion.fps.reshape(-1)[0]);key=(tuple(offsets_seconds),fps,command.contact_mask.device)
    cache=getattr(command,'_future_contact_offset_cache',None)
    if cache is None:cache=command._future_contact_offset_cache={}
    if key not in cache:cache[key]=torch.tensor(frame_offsets(offsets_seconds,fps),device=command.contact_mask.device,dtype=torch.long)
    return contact_window_torch(command.contact_mask,command.contact_weight,command.time_steps,cache[key],enabled,validate=False)
