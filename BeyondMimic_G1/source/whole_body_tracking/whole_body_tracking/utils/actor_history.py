"""Short, causal history of the exact noisy proprioception received by the actor."""
import math
import numpy as np
import torch

PROTOCOL='actor_proprio_history_v1'
OBSERVATION_NAME='actor_proprio_history'
BASE_DIM=300
START=67
STOP=160
PROPRIO_DIM=93
PAST_FRAMES=4


def recipe(mode='on',control_dt=.02):
    if mode not in ('on','off') or not math.isfinite(control_dt) or not math.isclose(control_dt,.02,abs_tol=1e-9):
        raise ValueError('History v1 requires on/off and 50Hz control')
    return dict(protocol=PROTOCOL,mode=mode,control_dt=float(control_dt),past_frames=PAST_FRAMES,
                history_seconds=.08,base_dimension=BASE_DIM,proprio_slice=[START,STOP],
                proprio_dimension=PROPRIO_DIM,dimension=PAST_FRAMES*PROPRIO_DIM,actor_dimension=672,
                critic_dimension=426,layout='current_base_then_oldest_to_newest_past_proprio',
                noise='store_received_noisy_readings_once',reset_fill='repeat_first_received_frame',
                off_behavior='repeat_current_proprio_in_past_slots',last_action='issued_action')


def validate(spec):
    if not isinstance(spec,dict):raise ValueError('Missing history metadata')
    expected=recipe(spec.get('mode'),spec.get('control_dt',float('nan')))
    if any(spec.get(k)!=v for k,v in expected.items()):raise ValueError('Corrupt/unsupported actor history metadata')
    return spec


class TorchActorHistory:
    def __init__(self,num_envs,mode='on',device='cpu'):
        recipe(mode);self.mode=mode
        self.frames=torch.zeros((num_envs,5,93),device=device)
        self.pending=torch.ones(num_envs,dtype=torch.bool,device=device)
        self.dirty=True;self.tick=None;self.base=None;self.cached=None

    def reset(self,ids=None):
        self.pending[slice(None) if ids is None else ids]=True
        self.dirty=True

    def ready(self,tick):
        return self.cached is not None and self.tick==tick and not self.dirty

    def observe(self,current,tick):
        if type(tick) is not int:raise ValueError('History needs an integer control clock')
        if current.shape!=(len(self.frames),BASE_DIM):raise ValueError('Invalid current observation shape')
        if self.ready(tick):return self.cached.clone()
        p=current[:,START:STOP]
        if self.tick!=tick:
            self.frames[:,:-1]=self.frames[:,1:].clone()
            self.frames[:,-1]=p
            self.base=current.clone()
        else:
            self.base=torch.where(self.pending[:,None],current,self.base)
        if self.dirty:
            self.frames=torch.where(self.pending[:,None,None],p[:,None,:],self.frames)
        self.pending.zero_();self.dirty=False;self.tick=tick
        past=self.frames[:,:4] if self.mode=='on' else self.base[:,None,START:STOP].expand(-1,4,-1)
        self.cached=torch.cat([self.base,past.reshape(len(current),-1)],dim=-1)
        return self.cached.clone()

    def preview(self,current):
        """Read-only terminal/diagnostic observation, never shifts live history."""
        p=current[:,START:STOP]
        if self.mode=='off':past=p[:,None,:].expand(-1,4,-1)
        else:
            past=self.frames[:,1:].clone()
            past=torch.where(self.pending[:,None,None],p[:,None,:],past)
        return torch.cat([current,past.reshape(len(current),-1)],dim=-1)

    def snapshot(self):
        if self.cached is None or self.dirty:raise ValueError('History has not received its reset observation')
        return self.frames.clone()


class NumpyActorHistory:
    def __init__(self,mode='on'):
        recipe(mode);self.mode=mode;self.reset()

    def reset(self):
        self.frames=None;self.tick=None;self.cached=None

    def ready(self,tick):return self.cached is not None and self.tick==tick

    def restore(self,frames,tick=0):
        a=np.asarray(frames,dtype=np.float32)
        if a.shape!=(5,93) or not np.isfinite(a).all():raise ValueError('Invalid portable history snapshot')
        self.frames=a.copy();self.tick=tick;self.cached=None

    def observe(self,current,tick):
        current=np.asarray(current,dtype=np.float32)
        if current.shape!=(BASE_DIM,) or not np.isfinite(current).all():raise ValueError('Invalid current observation')
        if self.ready(tick):return self.cached.copy()
        p=current[START:STOP]
        if self.frames is None:self.frames=np.repeat(p[None],5,axis=0)
        elif tick!=self.tick:self.frames=np.concatenate([self.frames[1:],p[None]],axis=0)
        # On probe restore, tick==snapshot tick: do not shift a second time.
        past=self.frames[:4] if self.mode=='on' else np.repeat(p[None],4,axis=0)
        self.cached=np.concatenate([current,past.reshape(-1)]).astype(np.float32)
        self.tick=tick
        return self.cached.copy()
