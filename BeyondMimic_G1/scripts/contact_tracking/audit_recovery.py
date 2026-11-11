"""Audit real dynamics and ground slip during the final stand recovery."""
import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from play_mujoco import Simulation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,nargs='+',required=True)
    p.add_argument('--motion',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start_seconds',type=float,default=15.6)
    a=p.parse_args()
    if a.output.exists():p.error('Use a new audit directory')
    torch.set_num_threads(1)
    a.output.mkdir(parents=True)
    results=[]
    for policy,path in enumerate(a.bundle):
        bundle=torch.load(path,map_location='cpu',weights_only=True)
        sim=Simulation(bundle,a.motion)
        model,data=sim.model,sim.data
        foot_ids=[model.body(side+'_ankle_roll_link').id for side in ('left','right')]
        floor=model.geom('floor').id
        reset_count=[0]
        original_set_state=sim.set_state

        def counted_set_state(*args,**kwargs):
            reset_count[0]+=1
            return original_set_state(*args,**kwargs)
        sim.set_state=counted_set_state
        sim.reset(0)
        start=round(a.start_seconds/sim.meta['control_dt'])
        records=[]
        peak_ratio,external_force,applied_qforce,work,peak_power=0.,0.,0.,0.,0.
        peak_speed=0.
        for frame in range(sim.frames-1):
            obs=sim.observation(frame)
            with torch.inference_mode():action=sim.actor(torch.from_numpy(obs[None])).numpy()[0]
            clip=sim.meta['clip_actions']
            if clip is not None:action=np.clip(action,-clip,clip)
            sim.previous_action[:]=action
            data.ctrl[:]=sim.default+sim.action_scale*action
            for _ in range(sim.substeps):
                mj.mj_step(model,data)
                torque=data.actuator_force.copy()
                peak_ratio=max(peak_ratio,float(np.max(np.abs(torque)/np.asarray(sim.meta['effort_limit']))))
                external_force=max(external_force,float(np.max(np.abs(data.xfrc_applied))))
                applied_qforce=max(applied_qforce,float(np.max(np.abs(data.qfrc_applied))))
                if frame>=start:
                    power=torque*data.qvel[sim.qvel_ids]
                    work+=float(np.abs(power).sum()*model.opt.timestep)
                    peak_power=max(peak_power,float(np.abs(power).max()))
                    peak_speed=max(peak_speed,float(np.max(np.abs(data.qvel[sim.qvel_ids]))))
            mj.mj_forward(model,data)
            if frame<start:continue
            force=np.zeros(2);weighted_slip=np.zeros(2);max_slip=np.zeros(2)
            friction_ratio=np.zeros(2);min_gap=np.zeros(2);mu=[]
            for k in range(data.ncon):
                c=data.contact[k]
                if floor not in (c.geom1,c.geom2):continue
                geom=c.geom2 if c.geom1==floor else c.geom1
                body=int(model.geom_bodyid[geom])
                if body not in foot_ids:continue
                j=foot_ids.index(body)
                f=np.zeros(6);mj.mj_contactForce(model,data,k,f)
                normal_z=abs(f[0]*c.frame[2])
                jp=np.zeros((3,model.nv));jr=np.zeros((3,model.nv))
                mj.mj_jac(model,data,jp,jr,c.pos,body)
                speed=float(np.linalg.norm((jp@data.qvel)[:2]))
                force[j]+=normal_z
                weighted_slip[j]+=normal_z*speed
                if normal_z>1:max_slip[j]=max(max_slip[j],speed)
                if f[0]>1:
                    friction_ratio[j]=max(friction_ratio[j],float(np.linalg.norm(f[1:3])/(c.friction[0]*f[0])))
                    mu.append(float(c.friction[0]))
                min_gap[j]=min(min_gap[j],float(c.dist))
            point_speed=weighted_slip/np.maximum(force,1e-8)
            reasons,_=sim.tracking_failure(frame+1)
            records.append({'time_s':(frame+1)*sim.meta['control_dt'],'root_pos':data.qpos[:3].copy(),
                            'foot_pos':data.xpos[foot_ids].copy(),'foot_rotation':data.xmat[foot_ids].copy(),
                            'force_z':force,'contact_slip_speed':point_speed,'max_point_slip_speed':max_slip,
                            'friction_cone_ratio':friction_ratio,'penetration_m':min_gap,
                            'reference_root':sim.motion['body_pos_w'][frame+1,sim.ref_root].copy(),
                            'reference_feet':sim.motion['body_pos_w'][frame+1,[list(sim.motion['body_names']).index(n) for n in ('left_ankle_roll_link','right_ankle_roll_link')]].copy(),
                            'failure':bool(reasons)})
        arrays={key:np.asarray([row[key] for row in records]) for key in records[0]}
        loaded=arrays['force_z']>10
        dt=sim.meta['control_dt']
        foot=[]
        for j,side in enumerate(('left','right')):
            xy=arrays['foot_pos'][:,j,:2]
            foot.append({'side':side,'origin_net_displacement_mm':float(np.linalg.norm(xy[-1]-xy[0])*1000),
                         'origin_path_length_mm':float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()*1000),
                         'loaded_fraction':float(loaded[:,j].mean()),
                         'loaded_contact_slip_distance_mm':float((arrays['contact_slip_speed'][:,j]*loaded[:,j]).sum()*dt*1000),
                         'mean_loaded_contact_slip_speed_mm_s':float(arrays['contact_slip_speed'][loaded[:,j],j].mean()*1000),
                         'peak_loaded_point_slip_speed_mm_s':float(arrays['max_point_slip_speed'][loaded[:,j],j].max()*1000),
                         'max_friction_cone_ratio':float(arrays['friction_cone_ratio'][:,j].max()),
                         'max_penetration_mm':float(-arrays['penetration_m'][:,j].min()*1000)})
        result={'bundle':str(path),'training_task':sim.meta['training_task'],
                'window_seconds':[float(arrays['time_s'][0]),float(arrays['time_s'][-1])],
                'state_initializations':reset_count[0],'external_force_max':external_force,
                'applied_generalized_force_max':applied_qforce,
                'free_base_actuated':bool(np.any(model.actuator_trnid[:,0]==0)),
                'actuators':model.nu,'generalized_velocities':model.nv,'equality_constraints':model.neq,'mocap_bodies':model.nmocap,
                'peak_motor_torque_limit_ratio_whole_clip':peak_ratio,
                'tail_absolute_motor_work_J':work,'tail_peak_joint_power_W':peak_power,'tail_peak_joint_speed_rad_s':peak_speed,
                'root_net_xy_displacement_mm':float(np.linalg.norm(arrays['root_pos'][-1,:2]-arrays['root_pos'][0,:2])*1000),
                'reference_camera_xy_displacement_mm':float(np.linalg.norm(arrays['reference_root'][-1,:2]-arrays['reference_root'][0,:2])*1000),
                'feet':foot,'tail_tracking_failure':bool(arrays['failure'].any())}
        np.savez_compressed(a.output/f'trace_{policy:02d}.npz',**arrays)
        results.append(result)
    report={'protocol':'recovery_dynamics_audit_v1','results':results,
            'slip_definition':'Force-weighted speed of actual foot-ground contact points relative to static floor; integrated only when foot normal force >10N',
            'limitations':['Ideal torque-limited PD actuator; no measured motor bandwidth, thermal or torque-speed model',
                           'Contact/friction compliance is a simulator approximation','No hardware execution validation']}
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
