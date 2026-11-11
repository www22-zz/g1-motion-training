"""Prepare contact sidecar and review artifacts; never modify the reference motion."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UTILS = ROOT / 'source/whole_body_tracking/whole_body_tracking/utils'
sys.path.insert(0, str(UTILS))
from contact_labels import FOOT_NAMES, PROTOCOL, foot_cylinders, infer_contacts, segments, sha256, sole_measurements

URDF = ROOT / 'source/whole_body_tracking/whole_body_tracking/assets/unitree_description/urdf/g1/main.urdf'


def review_chart(path, height, mask, weight, fps, on, off):
    import cv2
    w, h = 1600, 700
    canvas = np.full((h, w, 3), 250, np.uint8)
    x0, x1 = 90, w-35
    n = len(mask)
    x = np.linspace(x0, x1, n).astype(int)
    colors = [(210, 100, 30), (50, 130, 220)]
    for j, side in enumerate(('LEFT', 'RIGHT')):
        top, bottom = 75+j*300, 285+j*300
        y = lambda values: (bottom - np.clip(values, -.02, .45)/.47*(bottom-top)).astype(int)
        for level in (0., on, off, .1, .2, .3, .4):
            yy = int(y(np.asarray(level)))
            cv2.line(canvas, (x0, yy), (x1, yy), (215, 215, 215), 1)
            cv2.putText(canvas, f'{level:.3f}', (12, yy+5), 0, .45, (80, 80, 80), 1)
        pts = np.c_[x, y(height[:, j])].reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, colors[j], 2)
        cv2.putText(canvas, side+' sole clearance (m)', (x0, top-22), 0, .65, colors[j], 2)
        for i in range(n-1):
            color = (60, 160, 60) if mask[i, j] else (80, 80, 220)
            cv2.line(canvas, (x[i], bottom+22), (x[i+1], bottom+22), color, 12)
            if weight[i, j] == 0:
                cv2.line(canvas, (x[i], bottom+40), (x[i+1], bottom+40), (130, 130, 130), 10)
    for second in np.arange(0, (n-1)/fps+1, 1):
        xx = int(x0+(x1-x0)*second*fps/(n-1))
        cv2.putText(canvas, f'{second:g}s', (xx-8, 662), 0, .5, (60, 60, 60), 1)
    cv2.putText(canvas, 'Green: contact | Red: airborne | Gray lower bar: ignored/uncertain', (x0, 30), 0, .65, (40, 40, 40), 1)
    cv2.imwrite(str(path), canvas)


def render_review(output, video_path, motion, masks, weights, heights, cylinders, fps):
    """Kinematic preview only. Label geometry is taken from the training URDF."""
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import cv2
    import imageio.v2 as imageio
    import mujoco as mj
    gmr_root = Path(os.environ.get('GMR_REPO', ROOT.parent / 'GMR'))
    model = mj.MjModel.from_xml_path(str(gmr_root / 'assets/unitree_g1/g1_mocap_29dof.xml'))
    data = mj.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 800, 600
    names = list(motion['joint_names'])
    joint_ids = [names.index(model.joint(j).name) for j in range(1, model.njnt)]
    pelvis = list(motion['body_names']).index('pelvis')
    cam = mj.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 2.9, -15, 135
    # Representative stance, flight, maximum lifts, and evenly distributed frames.
    selections = set(np.linspace(0, len(masks)-1, 12).astype(int))
    selections.update(np.argmax(heights, axis=0).tolist())
    flight = (masks.sum(axis=1) == 0) & (weights.min(axis=1) > 0)
    if flight.any():
        selections.add(int(np.flatnonzero(flight)[len(np.flatnonzero(flight))//2]))
    images = []
    with mj.Renderer(model, height=600, width=800) as renderer:
        with imageio.get_writer(str(video_path), fps=fps, codec='libx264', quality=7, macro_block_size=1) as writer:
            for i in range(len(masks)):
                data.qpos[:3] = motion['body_pos_w'][i, pelvis]
                data.qpos[3:7] = motion['body_quat_w'][i, pelvis, [3, 0, 1, 2]]
                data.qpos[7:] = motion['joint_pos'][i, joint_ids]
                mj.mj_forward(model, data)
                cam.lookat[:] = [data.qpos[0], data.qpos[1], .75]
                renderer.update_scene(data, camera=cam)
                frame = renderer.render().copy()
                cv2.rectangle(frame, (0, 0), (800, 112), (25, 25, 25), -1)
                cv2.putText(frame, f'Reference contact review | {i/fps:.2f}s | frame {i}', (15, 26), 0, .65, (255, 255, 255), 1)
                for j, side in enumerate(('LEFT', 'RIGHT')):
                    color = (70, 220, 70) if masks[i, j] else (255, 100, 70)
                    text = f'{side}: {"CONTACT" if masks[i,j] else "AIR"}  h={heights[i,j]*100:.1f}cm  weight={weights[i,j]:.0f}'
                    cv2.putText(frame, text, (15, 53+j*24), 0, .55, color, 1)
                cv2.putText(frame, 'Kinematic preview; labels use training-foot geometry', (15, 103), 0, .45, (210, 210, 210), 1)
                writer.append_data(frame)
                if i in selections:
                    images.append(cv2.resize(frame, (400, 300)))
    rows = (len(images)+3)//4
    sheet = np.full((rows*300, 1600, 3), 240, np.uint8)
    for k, frame in enumerate(images):
        sheet[k//4*300:(k//4+1)*300, k%4*400:(k%4+1)*400] = frame
    cv2.imwrite(str(output/'review_sheet.jpg'), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def prepare(a):
    """Build a new version from a namespace; callable by the regular pipeline."""
    if a.output.exists():
        raise FileExistsError('Use a new output version; existing annotations are never overwritten')
    video_path = a.preview or a.output.parent.parent/'previews'/f'{a.output.name}.mp4'
    if a.render and video_path.exists():
        raise FileExistsError('Preview already exists; use a new version/path')
    before = sha256(a.motion)
    with np.load(a.motion, allow_pickle=False) as archive:
        motion = {key: archive[key] for key in archive.files}
    if str(motion['quaternion_order'].item()) != 'xyzw':
        raise ValueError('Expected training reference with xyzw quaternions')
    fps = float(motion['fps'].reshape(-1)[0])
    cylinders = foot_cylinders(a.urdf)
    height, velocity, _, bottoms = sole_measurements(motion, cylinders, a.ground_z)
    mask, weight = infer_contacts(height, fps, a.contact_on, a.contact_off, a.transition_seconds)
    overrides = json.loads(a.overrides.read_text()) if a.overrides else []
    for entry in overrides:
        start, stop = entry['start_frame'], entry['end_frame_exclusive']
        side = list(FOOT_NAMES).index(entry['foot'])
        if not (0 <= start < stop <= len(mask)) or not entry.get('reason'):
            raise ValueError('Invalid/unexplained reviewed override')
        if entry['contact'] not in (0, 1) or not 0 <= entry['weight'] <= 1:
            raise ValueError('Invalid override contact/weight')
        mask[start:stop, side], weight[start:stop, side] = entry['contact'], entry['weight']
    a.output.mkdir(parents=True)
    np.savez_compressed(a.output/'contacts.npz', protocol=np.asarray(PROTOCOL), fps=np.asarray(fps),
                        foot_names=np.asarray(FOOT_NAMES), motion_sha256=np.asarray(before),
                        urdf_sha256=np.asarray(sha256(a.urdf)), cylinders=cylinders,
                        contact_mask=mask, contact_weight=weight, sole_clearance_m=height,
                        foot_velocity_w=velocity, ground_z=np.asarray(a.ground_z))
    with (a.output/'contacts.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame', 'time_s', 'left_contact', 'right_contact', 'left_weight', 'right_weight', 'left_clearance_m', 'right_clearance_m'])
        writer.writerows([i, i/fps, *mask[i].tolist(), *weight[i].tolist(), *height[i].tolist()] for i in range(len(mask)))
    report = {'protocol': PROTOCOL, 'motion': str(a.motion.resolve()), 'motion_sha256': before,
              'urdf': str(a.urdf.resolve()), 'urdf_sha256': sha256(a.urdf), 'frames': len(mask), 'fps': fps,
              'duration_s': (len(mask)-1)/fps, 'foot_order': FOOT_NAMES,
              'geometry': 'finite cylinders from training URDF; spawned-USD audit required',
              'thresholds': {'contact_on_m': a.contact_on, 'contact_off_m': a.contact_off,
                             'transition_ignore_seconds': a.transition_seconds, 'ground_z_m': a.ground_z},
              'counts': {'left_contact': int(mask[:,0].sum()), 'right_contact': int(mask[:,1].sum()),
                         'double_support': int((mask.sum(1)==2).sum()), 'flight': int((mask.sum(1)==0).sum()),
                         'confident_flight': int(((mask.sum(1)==0)&(weight.min(1)>0)).sum()),
                         'ignored_foot_frames': (weight==0).sum(0).tolist()},
              'clearance_range_m': [height.min(0).tolist(), height.max(0).tolist()],
              'segments': segments(mask, fps), 'overrides': overrides,
              'reference_unchanged': sha256(a.motion)==before,
              'review_status': 'automatic_candidates_pending_visual_review',
              'preview': str(video_path.resolve()) if a.render else None,
              'limitations': ['Kinematic contact estimates, not measured contact forces',
                             'Source-video intent may differ from robot reference',
                             'No trajectory correction and no PPO training performed']}
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (a.output/'overrides.json').write_text(json.dumps(overrides, indent=2)+'\n')
    review_chart(a.output/'contact_timeline.png', height, mask, weight, fps, a.contact_on, a.contact_off)
    if a.render:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        render_review(a.output, video_path, motion, mask, weight, height, cylinders, fps)
    if sha256(a.motion) != before:
        raise RuntimeError('Input reference changed during preparation')
    print(json.dumps({'output': str(a.output), 'counts': report['counts'], 'reference_unchanged': True}), flush=True)

    return a.output / 'contacts.npz'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--urdf', type=Path, default=URDF)
    p.add_argument('--contact_on', type=float, default=.012)
    p.add_argument('--contact_off', type=float, default=.030)
    p.add_argument('--transition_seconds', type=float, default=.020)
    p.add_argument('--ground_z', type=float, default=0.)
    p.add_argument('--overrides', type=Path, help='JSON list of explicit reviewed frame ranges; stop is exclusive.')
    p.add_argument('--render', action='store_true')
    p.add_argument('--preview', type=Path, help='Video path; defaults to the action previews directory')
    prepare(p.parse_args())


if __name__ == '__main__':
    main()
