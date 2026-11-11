"""Render synchronized full-body and foot close-up views of two G1 motions."""
import argparse
import pickle
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before', required=True)
    p.add_argument('--after', required=True)
    p.add_argument('--xml', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--before-label', default='PREVIOUS / v1')
    p.add_argument('--after-label', default='SUPPORT REPAIR')
    p.add_argument('--fixed-camera', action='store_true', help='Use the same fixed world camera for both motions')
    p.add_argument('--snapshot-frames', type=int, nargs='*', default=[27, 70, 101, 303])
    args = p.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    motions = [pickle.loads(Path(s).read_bytes()) for s in [args.before, args.after]]
    if len(motions[0]['root_pos']) != len(motions[1]['root_pos']):
        raise ValueError('Mismatched frame counts')
    model = mj.MjModel.from_xml_path(args.xml)
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 480
    data = mj.MjData(model)
    full = mj.Renderer(model, height=480, width=640)
    close = mj.Renderer(model, height=240, width=640)
    cameras = [mj.MjvCamera(), mj.MjvCamera()]
    for cam, distance, height in zip(cameras, [2.8, 1.25], [.82, .10]):
        cam.lookat[:] = [0, 0, height]
        cam.azimuth = 90
        cam.elevation = -10
        cam.distance = distance
    if args.fixed_camera:
        center = np.median(np.concatenate([motion['root_pos'][:, :2] for motion in motions]), axis=0)
        for cam in cameras:
            cam.lookat[:2] = center
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
    ids = [[g for g in range(model.ngeom)
            if model.body(int(model.geom_bodyid[g])).name == s + '_ankle_roll_link'
            and model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE]
           for s in ['left', 'right']]
    with imageio.get_writer(str(out), fps=float(motions[0]['fps']), codec='libx264',
                           quality=8, output_params=['-movflags', '+faststart']) as writer:
        for i in range(len(motions[0]['root_pos'])):
            canvas = Image.new('RGB', (1280, 720))
            draw = ImageDraw.Draw(canvas)
            for j, motion in enumerate(motions):
                data.qpos[:3] = motion['root_pos'][i]
                data.qpos[3:7] = motion['root_rot'][i, [3, 0, 1, 2]]
                data.qpos[7:] = motion['dof_pos'][i]
                mj.mj_forward(model, data)
                for camera, renderer, y in zip(cameras, [full, close], [0, 480]):
                    if not args.fixed_camera:
                        camera.lookat[:2] = motion['root_pos'][i, :2]
                    renderer.update_scene(data, camera=camera)
                    canvas.paste(Image.fromarray(renderer.render().copy()), (j*640, y))
                label = args.before_label if j == 0 else args.after_label
                draw.rectangle((j*640, 0, (j+1)*640, 36), fill='black')
                draw.text((j*640+10, 5), f'{label}   {i/float(motion["fps"]):.2f}s', font=font, fill='white')
                ranges = []
                for side, group in zip(['L', 'R'], ids):
                    z = np.array([data.geom_xpos[g, 2]-model.geom_size[g, 0] for g in group])*100
                    ranges.append(f'{side}: {z.min():.1f}..{z.max():.1f} cm')
                draw.rectangle((j*640, 480, (j+1)*640, 512), fill='black')
                draw.text((j*640+10, 483), 'Sole corners  '+ '  '.join(ranges), font=font, fill='white')
            writer.append_data(np.asarray(canvas))
            if i in args.snapshot_frames:
                canvas.save(out.with_name(f'{out.stem}_frame_{i}.jpg'))
    full.close()
    close.close()
    print(out)


if __name__ == '__main__':
    main()
