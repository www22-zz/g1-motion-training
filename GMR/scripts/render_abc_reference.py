"""Source-aligned A/B/C kinematic reference comparison, never a policy rollout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
os.environ.setdefault('MUJOCO_GL','egl')
import cv2
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch
from general_motion_retargeting import ROBOT_XML_DICT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('a','b','c','video','boxes','output','report'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or args.report.exists(): raise FileExistsError('Preserve existing outputs; use new paths')
    paths=[args.a,args.b,args.c]
    motions=[pickle.loads(p.read_bytes()) for p in paths]
    fps=float(motions[0]['fps']);n=len(motions[0]['root_pos'])
    if any(len(m['root_pos'])!=n or not np.isclose(m['fps'],fps) for m in motions): raise ValueError('Reference timing mismatch')
    capture=cv2.VideoCapture(str(args.video))
    if int(capture.get(7))!=n or not np.isclose(capture.get(5),fps): raise ValueError('Video timing mismatch')
    boxes=torch.load(args.boxes,map_location='cpu',weights_only=False)['bbx_xyxy'].numpy()
    low,high=boxes[:,:2].min(0),boxes[:,2:].max(0)
    margin=(high-low)*np.array([.25,.12])
    x0,y0=np.maximum(0,low-margin).astype(int)
    x1,y1=np.minimum([int(capture.get(3)),int(capture.get(4))],high+margin).astype(int)
    model=mj.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1']))
    data=mj.MjData(model)
    model.vis.global_.offwidth,model.vis.global_.offheight=640,640
    camera=mj.MjvCamera();center=np.median(motions[1]['root_pos'][:,:2],axis=0)
    camera.lookat[:]=[*center,.8];camera.distance=3.1;camera.elevation=-12;camera.azimuth=270
    soles=[g for g in range(model.ngeom) if 'ankle' in (model.body(int(model.geom_bodyid[g])).name or '') and model.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE]
    if len(soles)!=8: raise ValueError('Expected eight sole collision spheres')
    traces=[[] for _ in motions]
    labels=['SOURCE VIDEO','A | STATIC ORIGINAL','B | TRAJECTORY ONLY','C | SOLE + LOCAL POSE']
    args.output.parent.mkdir(parents=True,exist_ok=True);args.report.parent.mkdir(parents=True,exist_ok=True)
    with mj.Renderer(model,height=640,width=640) as renderer,imageio.get_writer(str(args.output),fps=fps,codec='libx264',quality=8,output_params=['-movflags','+faststart']) as writer:
        for i in range(n):
            ok,frame=capture.read()
            if not ok: raise ValueError(f'Cannot read frame {i}')
            canvas=np.zeros((1280,1280,3),np.uint8)
            crop=cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
            scale=min(640/crop.shape[1],580/crop.shape[0]);crop=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)))
            x,y=(640-crop.shape[1])//2,50+(580-crop.shape[0])//2
            canvas[y:y+crop.shape[0],x:x+crop.shape[1]]=crop
            for j,motion in enumerate(motions):
                data.qpos[:3]=motion['root_pos'][i];data.qpos[3:7]=motion['root_rot'][i,[3,0,1,2]];data.qpos[7:]=motion['dof_pos'][i]
                mj.mj_forward(model,data)
                traces[j].append([data.geom_xpos[g,2]-model.geom_size[g,0] for g in soles])
                renderer.update_scene(data,camera=camera)
                row,col=divmod(j+1,2);canvas[row*640:(row+1)*640,col*640:(col+1)*640]=renderer.render()
            for panel,label in enumerate(labels):
                row,col=divmod(panel,2);x,y=col*640,row*640
                cv2.rectangle(canvas,(x,y),(x+640,y+48),(20,20,20),-1)
                cv2.putText(canvas,f'{label}  {i/fps:.2f}s',(x+12,y+31),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            writer.append_data(canvas)
            if i in (0,60,76,133,193,272,328,339,362): imageio.imwrite(args.output.with_name(f'{args.output.stem}_{i:04d}.jpg'),canvas)
    capture.release()
    arrays=np.asarray(traces)
    np.savez_compressed(args.report.with_suffix('.npz'),sole_heights=arrays,fps=fps)
    report=dict(frames=n,fps=fps,timing='Source frame i = A/B/C frame i; same fixed camera; no respeeding',physics_validated=False,training_started=False,
                variants={name:dict(path=str(path),minimum_sole_height_m=float(z.min()),penetration_over_1cm_frames=int((z.min(1)<-.01).sum()),maximum_whole_robot_clearance_m=float(z.min(1).max())) for name,path,z in zip('ABC',paths,arrays)},
                hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*paths,args.video,args.boxes]})
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__': main()
