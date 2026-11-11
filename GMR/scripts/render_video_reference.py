"""Synchronized source video and two fixed-camera G1 reference views.

Kinematic visualization only: no physics rollout or trained policy is involved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle

os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch
from general_motion_retargeting import ROBOT_XML_DICT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--before', type=Path, help='Optional baseline; show synchronized before/after front views')
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--boxes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError('Use new output/report paths; existing artifacts are preserved')
    motion = pickle.loads(args.motion.read_bytes())
    fps, n = float(motion['fps']), len(motion['root_pos'])
    before = pickle.loads(args.before.read_bytes()) if args.before else None
    if before is not None and (len(before['root_pos']) != n or not np.isclose(before['fps'], fps)):
        raise ValueError('Baseline/reference timing mismatch')
    capture = cv2.VideoCapture(str(args.video))
    if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != n or not np.isclose(capture.get(cv2.CAP_PROP_FPS), fps):
        raise ValueError('Source video and reference must have identical frame timing')
    boxes = torch.load(args.boxes, map_location='cpu', weights_only=False)['bbx_xyxy'].numpy()
    width, height = int(capture.get(3)), int(capture.get(4))
    low, high = boxes[:, :2].min(0), boxes[:, 2:].max(0)
    margin = (high-low)*np.array([.25, .12])
    x0, y0 = np.maximum(0, low-margin).astype(int)
    x1, y1 = np.minimum([width, height], high+margin).astype(int)
    model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1']))
    data = mj.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 720
    cameras = []
    center = np.median(motion['root_pos'][:, :2], axis=0)
    for angle in ((90, 90) if before is not None else (90, 135)):
        cam = mj.MjvCamera()
        cam.lookat[:] = [*center, .8]
        cam.distance, cam.elevation, cam.azimuth = 3.0, -12, angle
        cameras.append(cam)
    soles = [g for g in range(model.ngeom)
             if 'ankle' in (model.body(int(model.geom_bodyid[g])).name or '')
             and model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE]
    if len(soles) != 8:
        raise ValueError('Expected eight G1 sole collision spheres')
    clearances = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with mj.Renderer(model, height=720, width=640) as renderer, imageio.get_writer(
            str(args.output), fps=fps, codec='libx264', quality=8,
            output_params=['-movflags', '+faststart']) as writer:
        for i in range(n):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f'Source decode failed at frame {i}')
            canvas = np.zeros((720, 1728, 3), dtype=np.uint8)
            crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            scale = min(448/crop.shape[1], 660/crop.shape[0])
            crop = cv2.resize(crop, (round(crop.shape[1]*scale), round(crop.shape[0]*scale)))
            a, b = (448-crop.shape[1])//2, 50+(660-crop.shape[0])//2
            canvas[b:b+crop.shape[0], a:a+crop.shape[1]] = crop
            data.qpos[:3] = motion['root_pos'][i]
            data.qpos[3:7] = motion['root_rot'][i, [3, 0, 1, 2]]
            data.qpos[7:] = motion['dof_pos'][i]
            mj.mj_forward(model, data)
            clearances.append([data.geom_xpos[g, 2]-model.geom_size[g, 0] for g in soles])
            for j, cam in enumerate(cameras):
                shown = before if before is not None and j == 0 else motion
                data.qpos[:3] = shown['root_pos'][i]
                data.qpos[3:7] = shown['root_rot'][i, [3, 0, 1, 2]]
                data.qpos[7:] = shown['dof_pos'][i]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                canvas[:, 448+j*640:448+(j+1)*640] = renderer.render()
            labels = ('STATIC ORIGINAL', 'STATIC + REFINEMENT') if before is not None else ('GMR | FRONT', 'GMR | OBLIQUE')
            for x, label in [(0, 'SOURCE VIDEO'), (448, labels[0]), (1088, labels[1])]:
                cv2.rectangle(canvas, (x, 0), (x+(448 if x == 0 else 640), 48), (20, 20, 20), -1)
                cv2.putText(canvas, f'{label}  {i/fps:.2f}s', (x+12, 31),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            writer.append_data(canvas)
            if i in (0, n//4, n//2, 3*n//4, n-1):
                imageio.imwrite(args.output.with_name(f'{args.output.stem}_frame_{i:04d}.jpg'), canvas)
    capture.release()
    z = np.asarray(clearances)
    report = dict(frames=n, fps=fps, duration_seconds=n/fps,
                  timing='source frame i corresponds to reference frame i; no speed changes',
                  source_crop_xyxy=[int(v) for v in (x0, y0, x1, y1)],
                  cameras='fixed in world coordinates; no root-following camera',
                  minimum_sole_height_m=float(z.min()),
                  maximum_whole_robot_sole_clearance_m=float(z.min(axis=1).max()),
                  frames_with_any_sole_below_minus_1cm=int((z.min(axis=1)<-.01).sum()),
                  root_end_to_start_xy_m=float(np.linalg.norm(motion['root_pos'][-1,:2]-motion['root_pos'][0,:2])),
                  physics_validated=False, training_started=False,
                  hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (args.motion, args.video, args.boxes, *([args.before] if args.before else []))})
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
