"""Fixed-world-camera slow-motion recovery, using uninterrupted physical rollouts."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import argparse
from pathlib import Path
import sys
import cv2
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from play_mujoco import Simulation


def grid(scene, centre):
    for direction in (0,1):
        for offset in np.arange(-.5,.501,.05):
            a=np.r_[centre[:2]-.5,.0005]; b=np.r_[centre[:2]+.5,.0005]
            a[direction]=b[direction]=centre[direction]+offset
            geom=scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_LINE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),
                           np.array([.65,.65,.65,1.],dtype=np.float32))
            mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_LINE,1.,a,b)
            scene.ngeom+=1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,nargs=2,required=True)
    p.add_argument('--motion',type=Path,required=True)
    p.add_argument('--video',type=Path,required=True)
    a=p.parse_args()
    if a.video.exists():p.error('Output already exists')
    torch.set_num_threads(1)
    sims=[Simulation(torch.load(path,map_location='cpu',weights_only=True),a.motion) for path in a.bundle]
    for sim in sims:
        sim.reset(0)
        sim.model.vis.global_.offwidth,sim.model.vis.global_.offheight=800,480
    renderers=[mj.Renderer(sim.model,height=480,width=800) for sim in sims]
    option=mj.MjvOption(); option.geomgroup[3]=0
    start=round(15.6/sims[0].meta['control_dt'])
    centre=sims[0].motion['body_pos_w'][start,sims[0].ref_root].copy()
    centre[2]=0
    camera=mj.MjvCamera();camera.distance,camera.elevation,camera.azimuth=2.3,-14,135
    camera.lookat[:]=[centre[0],centre[1],.8]
    feet=mj.MjvCamera();feet.distance,feet.elevation,feet.azimuth=.9,-18,135
    feet.lookat[:]=[centre[0]+.025,centre[1],.08]
    titles=['BASELINE','CONTACT SUPERVISION']
    frames=0
    a.video.parent.mkdir(parents=True,exist_ok=True)
    try:
        with imageio.get_writer(str(a.video),fps=12.5,codec='libx264',quality=8,macro_block_size=1) as writer:
            for frame in range(sims[0].frames-1):
                panels=[]
                for j,(sim,renderer) in enumerate(zip(sims,renderers)):
                    sim.step(frame)
                    if frame<start:continue
                    panel=np.full((784,800,3),25,np.uint8)
                    renderer.update_scene(sim.data,camera=camera,scene_option=option);grid(renderer.scene,centre)
                    panel[64:544]=renderer.render().copy()
                    renderer.update_scene(sim.data,camera=feet,scene_option=option);grid(renderer.scene,centre)
                    panel[544:768]=renderer.render().copy()[128:352]
                    cv2.putText(panel,titles[j],(14,25),0,.7,(245,245,245),2)
                    cv2.putText(panel,f'{(frame+1)*.02:.2f}s | FIXED CAMERA | grid 5cm | playback 0.25x',
                                (14,50),0,.52,(230,230,230),1)
                    panels.append(panel)
                if panels:
                    writer.append_data(np.concatenate(panels,axis=1));frames+=1
    finally:
        for renderer in renderers:renderer.close()
    print(f'RECOVERY_VIDEO {a.video} frames={frames} fps=12.5 camera_fixed=True resets=0',flush=True)


if __name__=='__main__':main()
