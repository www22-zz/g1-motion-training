"""Render a GMR reference without training; output defaults to the action archive."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import imageio.v2 as imageio
import mujoco as mj
from general_motion_retargeting import ROBOT_XML_DICT, load_robot_motion
from motion_storage import data_root, motion_name

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--motion', type=Path, required=True)
parser.add_argument('--output', type=Path)
args = parser.parse_args()
name = motion_name(args.motion)
output = args.output or data_root() / name / 'previews/reference_latest.mp4'
output.parent.mkdir(parents=True, exist_ok=True)
_, fps, pos, rot, joints, _, _ = load_robot_motion(args.motion)
model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1']))
data = mj.MjData(model)
model.vis.global_.offwidth = 960
model.vis.global_.offheight = 720
camera = mj.MjvCamera()
camera.distance, camera.elevation, camera.azimuth = 3.0, -12, 135
with mj.Renderer(model, height=720, width=960) as renderer:
    with imageio.get_writer(str(output), fps=fps, codec='libx264', quality=8) as writer:
        for i in range(len(pos)):
            data.qpos[:3], data.qpos[3:7], data.qpos[7:] = pos[i], rot[i], joints[i]
            mj.mj_forward(model, data)
            camera.lookat[:] = [pos[i, 0], pos[i, 1], .75]
            renderer.update_scene(data, camera=camera)
            frame = renderer.render().copy()
            cv2.rectangle(frame, (0, 0), (960, 74), (30, 30, 30), -1)
            cv2.putText(frame, f'{name} | latest reference', (15, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            cv2.putText(frame, f'{i/fps:.2f}s | {fps:g} FPS', (15, 58), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            writer.append_data(frame)
print(f'REFERENCE_VIDEO {output}', flush=True)
