"""Record two physical MuJoCo policies side by side with identical conditions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'source/whole_body_tracking/whole_body_tracking/utils'))
from play_mujoco import Simulation
from contact_labels import load_labels, sha256


def ground_forces(sim):
    floor = sim.model.geom('floor').id
    foot_ids = [sim.model.body(side+'_ankle_roll_link').id for side in ('left','right')]
    result = np.zeros(2)
    # MjContact elements do not carry their array index.
    for k in range(sim.data.ncon):
        contact = sim.data.contact[k]
        if floor not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == floor else contact.geom1
        body = int(sim.model.geom_bodyid[other])
        if body in foot_ids:
            force = np.zeros(6)
            mj.mj_contactForce(sim.model, sim.data, k, force)
            result[foot_ids.index(body)] += abs(force[0]*contact.frame[2])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--modified', type=Path, required=True)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--report_dir', type=Path, required=True)
    p.add_argument('--physics_dt', type=float, help='Shared MuJoCo step in seconds; default at most 0.0025; 0.005 reproduces legacy playback.')
    p.add_argument('--baseline_title', default='BASELINE | run_001 | 1700 updates')
    p.add_argument('--modified_title', default='CONTACT SUPERVISION | run_002 | 1700 updates')
    a = p.parse_args()
    if a.video.exists() or (a.report_dir/'report.json').exists():
        p.error('Use new video/report output paths')
    torch.set_num_threads(1)
    labels = load_labels(a.labels, a.motion)
    bundles = [torch.load(path,map_location='cpu',weights_only=True) for path in (a.baseline,a.modified)]
    metas = [b['metadata'] for b in bundles]
    for key in ('joint_names','default_joint_pos','stiffness','damping','armature','effort_limit',
                'action_scale','clip_actions','termination','physics_dt','control_dt',
                'collision_shape','urdf_sha256'):
        if metas[0][key] != metas[1][key]:
            raise ValueError(f'Policies use different physical/observation settings: {key}')
    if metas[1]['contact_labels_sha256'] != sha256(a.labels):
        raise ValueError('Modified policy contact labels differ from recording labels')
    sims = [Simulation(bundle,a.motion,physics_dt=a.physics_dt) for bundle in bundles]
    parity = [sim.check_probes(bundle['probes']) for sim,bundle in zip(sims,bundles)]
    for sim in sims:
        sim.reset(0)
    np.testing.assert_array_equal(sims[0].data.qpos,sims[1].data.qpos)
    np.testing.assert_array_equal(sims[0].data.qvel,sims[1].data.qvel)
    fps = 1/metas[0]['control_dt']
    horizon = sims[0].frames-1
    a.video.parent.mkdir(parents=True,exist_ok=True)
    a.report_dir.mkdir(parents=True,exist_ok=True)
    panel_w, full_h, feet_h, head_h, footer_h = 800,480,224,64,96
    option = mj.MjvOption()
    option.geomgroup[3] = 0
    renderers=[]
    for sim in sims:
        sim.model.vis.global_.offwidth, sim.model.vis.global_.offheight = panel_w,full_h
        renderers.append(mj.Renderer(sim.model,height=full_h,width=panel_w))
    camera=mj.MjvCamera(); camera.distance,camera.elevation,camera.azimuth=2.7,-14,135
    feet_camera=mj.MjvCamera(); feet_camera.distance,feet_camera.elevation,feet_camera.azimuth=1.0,-13,135
    active=[True,True]
    failures=[None,None]
    records=[[],[]]
    titles=[a.baseline_title,a.modified_title]
    snapshots={int(round(t*fps)) for t in (0,4.5,6.5,8.5,10.5,12.5,14.5,18.)}
    sheet=[]
    try:
        with imageio.get_writer(str(a.video),fps=fps,codec='libx264',quality=8,macro_block_size=1) as writer:
            for frame in range(horizon):
                panels=[]
                for j,(sim,renderer) in enumerate(zip(sims,renderers)):
                    if active[j]:
                        sim.step(frame)
                        forces=ground_forces(sim)
                        actual=forces>10.
                        target=labels['contact_mask'][frame]
                        weight=labels['contact_weight'][frame]
                        joint_error=float(np.abs(sim.data.qpos[sim.qpos_ids]-sim.motion['joint_pos'][frame]).mean())
                        reasons,height_error=sim.tracking_failure(frame+1)
                        records[j].append({'frame':frame,'force_z':forces,'actual':actual,'target':target.copy(),
                                           'weight':weight.copy(),'joint_mae_rad':joint_error,
                                           'anchor_height_error_m':height_error})
                        if reasons:
                            failures[j]={'frame':frame+1,'seconds':(frame+1)/fps,'reasons':reasons}
                            active[j]=False
                    else:
                        forces=records[j][-1]['force_z'];actual=forces>10.
                        target=labels['contact_mask'][frame];weight=labels['contact_weight'][frame]
                    centre=sim.motion['body_pos_w'][frame,sim.ref_root]
                    camera.lookat[:]=[centre[0],centre[1],.8]
                    renderer.update_scene(sim.data,camera=camera,scene_option=option)
                    full=renderer.render().copy()
                    feet_camera.lookat[:]=[centre[0]+.025,centre[1],.12]
                    renderer.update_scene(sim.data,camera=feet_camera,scene_option=option)
                    feet=renderer.render().copy()[128:352]
                    panel=np.full((head_h+full_h+feet_h+footer_h,panel_w,3),25,np.uint8)
                    panel[head_h:head_h+full_h]=full
                    panel[head_h+full_h:head_h+full_h+feet_h]=feet
                    cv2.putText(panel,titles[j],(16,26),0,.68,(240,240,240),2)
                    cv2.putText(panel,f't={(frame+1)/fps:.2f}s / {horizon/fps:.2f}s | physical rollout, no resets',
                                (16,51),0,.5,(210,210,210),1)
                    y=head_h+full_h+feet_h+24
                    for foot,name in enumerate(('L','R')):
                        status='CONTACT' if actual[foot] else 'AIR'
                        reference='CONTACT' if target[foot] else 'AIR'
                        known=weight[foot]>0
                        color=(80,220,100) if not known or actual[foot]==bool(target[foot]) else (255,100,80)
                        cv2.putText(panel,f'{name}: {status}  target {reference}{" (ignored)" if not known else ""}  Fz {forces[foot]:.0f}N',
                                    (16,y+foot*24),0,.53,color,1)
                    if failures[j]:
                        cv2.putText(panel,f'STOPPED: failure at {failures[j]["seconds"]:.2f}s (last state held)',
                                    (16,y+52),0,.5,(255,90,90),1)
                    else:
                        cv2.putText(panel,'Same motion, robot, initial state, control and floor friction',
                                    (16,y+52),0,.48,(195,195,195),1)
                    panels.append(panel)
                comparison=np.concatenate(panels,axis=1)
                writer.append_data(comparison)
                if frame in snapshots:
                    sheet.append(cv2.resize(comparison,(800,432)))
    finally:
        for renderer in renderers: renderer.close()
    results=[]
    for j,rows in enumerate(records):
        arrays={key:np.asarray([row[key] for row in rows]) for key in rows[0]}
        weight=arrays['weight']; error=np.abs(arrays['actual'].astype(float)-arrays['target'])
        contact=(arrays['target']==1)&(weight>0)
        air=(arrays['target']==0)&(weight>0)
        flight=(arrays['target'].sum(1)==0)&(weight.min(1)>0)
        rate=lambda n,d:float(n/d) if d else None
        result={'bundle':str((a.baseline,a.modified)[j].resolve()),'checkpoint':metas[j]['checkpoint'],
                'checkpoint_sha256':metas[j]['checkpoint_sha256'],'completed_iterations':metas[j]['completed_iterations'],
                'completed':failures[j] is None,'failure':failures[j], 'control_steps':len(rows),
                'contact_mismatch_rate':rate((error*weight).sum(),weight.sum()),
                'missed_support_rate':rate(((~arrays['actual'])&contact).sum(),contact.sum()),
                'unexpected_contact_rate':rate((arrays['actual']&air).sum(),air.sum()),
                'flight_both_feet_clear_rate':rate((flight&~arrays['actual'].any(1)).sum(),flight.sum()),
                'reference_flight_samples':int(flight.sum()),
                'joint_mae_rad':float(arrays['joint_mae_rad'].mean()),
                'mean_anchor_height_error_m':float(arrays['anchor_height_error_m'].mean()),
                'observation_names':metas[j]['observation_names'],
                'future_root_reference':metas[j].get('future_root_reference'),
                'future_contact_reference':metas[j].get('future_contact_reference'),'parity':parity[j]}
        results.append(result)
        np.savez_compressed(a.report_dir/f'trace_{j:02d}.npz',**arrays)
    if sheet:
        if len(sheet)%2:sheet.append(np.zeros_like(sheet[0]))
        image=np.concatenate([np.concatenate(sheet[i:i+2],axis=1) for i in range(0,len(sheet),2)],axis=0)
        cv2.imwrite(str(a.report_dir/'comparison_sheet.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    report={'protocol':'mujoco_contact_comparison_v1','video':str(a.video.resolve()),'fps':fps,
            'physics_dt':sims[0].model.opt.timestep,'control_dt':metas[0]['control_dt'],
            'substeps':sims[0].substeps,'exported_physics_dt':metas[0]['physics_dt'],
            'panel_titles':titles,
            'recorded_frames':horizon,'duration_s':horizon/fps,'motion_sha256':sha256(a.motion),
            'labels_sha256':sha256(a.labels),'collision_shape':metas[0]['collision_shape'],
            'initial_state_equal':True,'pose_initializations_per_policy':1,'resets_during_recording':0,
            'ground_friction':[.8,.02,.001],'ground_force_threshold_N':10.,
            'results':results,'limitations':['One deterministic MuJoCo rollout per actor, not a statistical benchmark',
            'MuJoCo and PhysX contact dynamics differ','Contact metrics use the training reward reference frame before advancement']}
    (a.report_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('MUJOCO_COMPARISON '+json.dumps(report),flush=True)


if __name__=='__main__':main()
