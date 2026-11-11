"""Portable reference contact window; unknown state is neutral, never flight."""
import hashlib
import numpy as np
import torch
try:
    from .future_reference import OFFSETS_SECONDS,frame_offsets
except ImportError:
    from future_reference import OFFSETS_SECONDS,frame_offsets

OBSERVATION_NAME='future_foot_contact'
PROTOCOL='reference_foot_contact_v1'
FOOT_NAMES=['left_ankle_roll_link','right_ankle_roll_link']


def recipe(mode,fps,offsets=OFFSETS_SECONDS):
    if mode not in ('on','off'):raise ValueError('Contact future mode must be on/off')
    return dict(protocol=PROTOCOL,mode=mode,motion_fps=float(fps),offsets_seconds=list(map(float,offsets)),
                offsets_frames=list(frame_offsets(offsets,fps)),foot_names=FOOT_NAMES.copy(),
                features=['left_state','right_state','left_weight','right_weight'],
                layout='time_major_state_LR_weight_LR',unknown_state=.5,unknown_weight=0.,
                state_source='reference_contact_mask',weight_source='reference_contact_weight',
                weight_meaning='annotation_validity_not_calibrated_probability',
                end_behavior='hold_last_sample_no_wrap',observation_name=OBSERVATION_NAME,dimension=4*len(offsets))


def validate_recipe(value,future=None):
    if not isinstance(value,dict):raise ValueError('Missing future contact metadata')
    try:expected=recipe(value['mode'],value['motion_fps'],value['offsets_seconds'])
    except (KeyError,TypeError,OverflowError) as exc:raise ValueError('Invalid future contact metadata') from exc
    if any(value.get(k)!=v for k,v in expected.items()):raise ValueError('Contact feature layout or semantics differ')
    if future is not None and any(value[k]!=future[k] for k in ('motion_fps','offsets_seconds','offsets_frames')):
        raise ValueError('Contact and kinematic windows must use the same reference clock')
    return expected


def validate_arrays(mask,weight):
    mask=np.asarray(mask);weight=np.asarray(weight)
    if mask.ndim!=2 or mask.shape[1]!=2 or len(mask)<1 or weight.shape!=mask.shape:
        raise ValueError('Contact mask and weight must be aligned [T,2] arrays')
    if not np.isfinite(mask).all() or not np.isfinite(weight).all() or not np.isin(mask,[0,1]).all() or not ((weight>=0)&(weight<=1)).all():
        raise ValueError('Invalid contact labels or weights')
    return mask,weight


def data_sha256(mask,weight):
    mask,weight=validate_arrays(mask,weight)
    return hashlib.sha256(np.ascontiguousarray(mask,dtype='<f4').tobytes()+np.ascontiguousarray(weight,dtype='<f4').tobytes()).hexdigest()


def contact_window_numpy(mask,weight,frame,offsets,enabled=True):
    mask,weight=validate_arrays(mask,weight);offsets=np.asarray(offsets)
    if not isinstance(frame,(int,np.integer)) or not 0<=frame<len(mask):raise ValueError('Invalid reference frame')
    if offsets.ndim!=1 or not len(offsets) or offsets.dtype.kind not in 'iu' or (offsets<=0).any():raise ValueError('Invalid future offsets')
    if not enabled:return np.zeros(4*len(offsets),dtype=np.float32)
    future=np.minimum(frame+offsets,len(mask)-1);w=weight[future]
    state=np.where(w>0,mask[future],.5)
    return np.concatenate((state,w),axis=-1).reshape(-1).astype(np.float32)


def contact_window_torch(mask,weight,frames,offsets,enabled=True,validate=True):
    if mask.ndim!=2 or mask.shape[1]!=2 or len(mask)<1 or weight.shape!=mask.shape or mask.device!=weight.device:
        raise ValueError('Expected aligned [T,2] contact tensors')
    frames=torch.as_tensor(frames,device=mask.device);off=torch.as_tensor(offsets,device=mask.device)
    if frames.ndim!=1 or frames.dtype not in (torch.int32,torch.int64):raise ValueError('Invalid reference frame clock')
    if off.ndim!=1 or not len(off) or off.dtype not in (torch.int32,torch.int64):raise ValueError('Invalid future offsets')
    if validate:
        if bool(((frames<0)|(frames>=len(mask))).any()) or bool((off<=0).any()):raise ValueError('Reference clock out of bounds')
        if not bool(torch.isfinite(mask).all() & torch.isfinite(weight).all() & ((mask==0)|(mask==1)).all() & ((weight>=0)&(weight<=1)).all()):raise ValueError('Invalid contact labels or weights')
    if not enabled:return weight.new_zeros((len(frames),4*len(off)))
    future=(frames[:,None]+off[None]).clamp_max(len(mask)-1);w=weight[future]
    state=torch.where(w>0,mask[future].to(w.dtype),torch.full_like(w,.5))
    return torch.cat((state,w),dim=-1).reshape(len(frames),-1)
