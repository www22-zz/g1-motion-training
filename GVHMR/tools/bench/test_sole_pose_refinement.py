"""Geometry, pose bounds, flight preservation and rejection for stage C."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d
from hmr4d import PROJ_ROOT
from hmr4d.model.gvhmr.utils.sole_pose_refinement import (
    SoleGeometry, SolePoseConfig, activation_masks, bounded_rotvec, refine_pose, _project)
from hmr4d.utils.body_model.smplx_lite import SmplxLite


class EnvelopeTest(unittest.TestCase):
    def test_unknown_is_not_contact_and_flight_is_frozen(self):
        weights=np.zeros((90, 2));weights[10:25, 0]=.8;weights[60:75, 1]=.8
        airborne=np.zeros(90,bool);airborne[35:50]=True
        pose, height=activation_masks(weights, airborne, 30, .15)
        self.assertFalse(pose[airborne].any());self.assertFalse(height[airborne].any())
        self.assertFalse(pose[0].any());self.assertEqual(height[0], 1)
        self.assertTrue(np.all(pose[10:25, 0]==1))
        np.testing.assert_array_equal(weights[:10], 0)

    def test_physical_duration_and_radial_angle_bound(self):
        for fps in (30, 60):
            w=np.zeros((3*fps,2));w[fps:2*fps]=1
            p,_=activation_masks(w,np.zeros(3*fps,bool),fps,.15)
            first=np.flatnonzero(p[:,0])[0]/fps
            self.assertAlmostEqual(first,.85,delta=1/fps)
        raw=torch.randn(100,3)*30;raw.requires_grad_()
        rotation=bounded_rotvec(raw,np.deg2rad(8))
        self.assertLessEqual(float(rotation.detach().norm(dim=-1).max()),np.deg2rad(8)+1e-6)
        rotation.sum().backward();self.assertTrue(torch.isfinite(raw.grad).all())
        zero=torch.zeros(2,3,requires_grad=True)
        bounded_rotvec(zero,.1).sum().backward()
        self.assertTrue(torch.isfinite(zero.grad).all());self.assertTrue((zero.grad>0).all())


@unittest.skipUnless((PROJ_ROOT/'inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz').exists(), 'SMPL-X asset required')
class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.device='cuda' if torch.cuda.is_available() else 'cpu'
        cls.model=SoleGeometry().to(cls.device)

    def params(self,n=3):
        return dict(body_pose=torch.zeros(n,63,device=self.device),
                    betas=torch.zeros(n,10,device=self.device),
                    global_orient=torch.zeros(n,3,device=self.device),
                    transl=torch.tensor([0.,1.28,0.],device=self.device).repeat(n,1))

    def test_partial_lbs_matches_full_mesh_and_r6d(self):
        params=self.params();params['body_pose']=torch.randn_like(params['body_pose'])*.15
        params['betas'][:]=torch.arange(10,device=self.device)*.03
        with torch.no_grad():
            full=SmplxLite().to(self.device)(**params)
            partial=self.model(**params)
            torch.testing.assert_close(partial,full[:,self.model.vertex_indices],atol=1e-6,rtol=1e-5)
            rotations=matrix_to_rotation_6d(axis_angle_to_matrix(params['body_pose'].reshape(3,21,3))).reshape(3,126)
            root=matrix_to_rotation_6d(axis_angle_to_matrix(params['global_orient']))
            r6d=self.model(rotations,params['betas'],root,params['transl'],rotation_type='r6d')
            torch.testing.assert_close(partial,r6d,atol=1e-6,rtol=1e-5)
            self.assertEqual(self.model.patch_heights(partial).shape,(3,4))
            self.assertEqual(self.model.observations(partial).shape,(3,23,3))

    def sequence(self):
        n=36;params=self.params(n)
        flight=np.zeros(n,bool);flight[15:21]=True
        params['transl'][flight,1]+=.25
        rotation=torch.diag(torch.tensor([1.,-1.,-1.],device=self.device))
        translation=torch.tensor([0.,1.,5.],device=self.device)
        K=torch.tensor([[600.,0,320],[0,600,320],[0,0,1]],device=self.device)
        with torch.no_grad():
            # Observations depict nonpenetrating feet, whereas the initial B
            # trajectory has a 2.2 cm height error during support.
            truth={k:v.clone() for k,v in params.items()}
            truth['transl'][~flight,1]+=.022
            uv=_project(self.model.observations(self.model(**truth)),rotation,translation,K)
        keypoints=torch.cat([uv,torch.ones(n,23,1,device=self.device)],-1)
        weights=np.ones((n,2))*.8;weights[flight]=0
        return params,keypoints,K,rotation,translation,weights,flight

    def test_real_sole_improves_without_upper_body_or_flight_changes(self):
        args=self.sequence()
        before={k:v.clone() for k,v in args[0].items()}
        # Same outer no_grad context used by the actual inference pipeline.
        with torch.no_grad():
            proposed,report,trace=refine_pose(*args,fps=30,config=SolePoseConfig(max_iterations=90))
        self.assertTrue(report['accepted'],report)
        self.assertLess(report['after']['penetration_rms_m'],report['before']['penetration_rms_m'])
        for name in before:
            torch.testing.assert_close(args[0][name],before[name],atol=0,rtol=0)
            torch.testing.assert_close(proposed[name][args[-1]],before[name][args[-1]],atol=0,rtol=0)
        untouched=[j for j in range(21) if j not in [3,4,6,7]]
        torch.testing.assert_close(proposed['body_pose'].reshape(-1,21,3)[:,untouched],before['body_pose'].reshape(-1,21,3)[:,untouched],atol=0,rtol=0)
        for name in ('betas','global_orient'):
            torch.testing.assert_close(proposed[name],before[name],atol=0,rtol=0)
        torch.testing.assert_close(proposed['transl'][:,[0,2]],before['transl'][:,[0,2]],atol=0,rtol=0)
        self.assertLessEqual(max(report['maximum_joint_correction_deg'][:2]),8+1e-4)
        self.assertLessEqual(max(report['maximum_joint_correction_deg'][2:]),3+1e-4)

    def test_missing_contacts_roll_back_and_conflicting_flight_is_rejected(self):
        args=list(self.sequence());args[5][:]=0
        proposed,report,_=refine_pose(*args,fps=30)
        self.assertFalse(report['accepted'])
        for k in proposed: torch.testing.assert_close(proposed[k],args[0][k],atol=0,rtol=0)
        args[5][:]=.8
        with self.assertRaises(ValueError): refine_pose(*args,fps=30)
        with self.assertRaises(ValueError): SolePoseConfig(ankle_limit_deg=20).validate()

    def test_stalled_optimizer_cannot_publish_unchanged_penetrating_motion(self):
        args=self.sequence()
        with patch.object(torch.optim.LBFGS, 'step', lambda self, closure: closure()):
            proposed, report, _=refine_pose(*args, fps=30)
        self.assertFalse(report['accepted'])
        self.assertIn('optimizer_made_no_progress',report['reason'])
        for name in proposed:
            torch.testing.assert_close(proposed[name],args[0][name],atol=0,rtol=0)

    def test_invalid_camera_cannot_publish_a_motion(self):
        args=list(self.sequence());args[3]=args[3]*2
        with self.assertRaises(ValueError): refine_pose(*args,fps=30)
        args=list(self.sequence());args[4][2]=-10
        proposed,report,_=refine_pose(*args,fps=30)
        self.assertFalse(report['accepted']);self.assertEqual(report['reason'],'invalid_camera_depth')


if __name__=='__main__': unittest.main()
