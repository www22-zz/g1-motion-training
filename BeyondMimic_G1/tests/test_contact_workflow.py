"""Cache invalidation and objective inheritance for the regular local pipeline."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import contact_workflow as workflow
from contact_labels import FOOT_NAMES


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'MOTION_DATA_ROOT':str(self.root/'motion_data')})
        self.env.start();self.addCleanup(self.env.stop)
        self.motion=self.root/'motion_data'/'sample'/'beyondmimic'/'motion.npz'
        self.motion.parent.mkdir(parents=True)
        self.write_motion()

    def write_motion(self,lift=.2,uncertain=False):
        pos=np.zeros((30,2,3));pos[:,:,2]=.055 if uncertain else .035
        if not uncertain:pos[10:20,0,2]=lift
        np.savez(self.motion,joint_pos=np.zeros((30,29)),fps=np.array([50]),
                 body_names=np.array(FOOT_NAMES),
                 body_pos_w=pos,body_quat_w=np.tile([0.,0.,0.,1.],(30,2,1)),
                 body_lin_vel_w=np.zeros_like(pos),quaternion_order=np.asarray('xyzw'))

    def prepare(self,**kwargs):
        with redirect_stdout(io.StringIO()):return workflow.ensure_labels(self.motion,**kwargs)

    def test_automatic_labels_are_external_and_reused_without_rewrite(self):
        labels=self.prepare();before=labels.read_bytes();mtime=labels.stat().st_mtime_ns
        self.assertIn(str(self.root/'motion_data'/'sample'/'annotations'),str(labels))
        self.assertTrue((labels.parent/'contact_timeline.png').exists())
        self.assertEqual(labels,self.prepare())
        self.assertEqual(labels.read_bytes(),before);self.assertEqual(labels.stat().st_mtime_ns,mtime)

    def test_changed_motion_gets_new_version_preserving_original(self):
        first=self.prepare();before=first.read_bytes()
        self.write_motion(lift=.3)
        second=self.prepare()
        self.assertNotEqual(first,second);self.assertEqual(first.read_bytes(),before)
        with self.assertRaises(ValueError):workflow.load_labels(first,self.motion)

    def test_changed_robot_description_invalidates_cache(self):
        urdf=self.root/'g1.urdf';urdf.write_bytes(workflow.URDF.read_bytes())
        first=self.prepare(urdf=urdf)
        urdf.write_bytes(urdf.read_bytes()+b'\n<!-- different robot revision -->')
        second=self.prepare(urdf=urdf)
        self.assertNotEqual(first,second)

    def test_corrupt_published_labels_fail_instead_of_overwriting(self):
        labels=self.prepare();labels.write_bytes(labels.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'changed'):self.prepare()

    def test_all_unknown_reference_is_rejected(self):
        self.write_motion(uncertain=True)
        with self.assertRaisesRegex(ValueError,'All contact labels'):self.prepare()

    def test_new_training_defaults_on_and_off_requires_no_labels(self):
        with redirect_stdout(io.StringIO()):settings=workflow.resolve_settings(self.motion)
        self.assertTrue(settings['enabled']);self.assertEqual(settings['weight'],.5)
        fields=workflow.signature_fields(settings)
        self.assertEqual(fields['task'],'G1ContactTrackingV2')
        self.assertFalse(workflow.resolve_settings(self.motion,mode='off')['enabled'])

    def test_old_baseline_auto_resume_stays_off(self):
        saved={'task':'G1FlatEnvCfg'}
        settings=workflow.resolve_settings(self.motion,saved=saved)
        self.assertFalse(settings['enabled'])
        self.assertEqual(workflow.signature_fields(settings,saved),{'task':'G1FlatEnvCfg'})
        with self.assertRaisesRegex(ValueError,'new objective'):
            workflow.resolve_settings(self.motion,mode='on',saved=saved)

    def contact_checkpoint(self):
        with redirect_stdout(io.StringIO()):settings=workflow.resolve_settings(self.motion)
        signature=workflow.signature_fields(settings)
        checkpoint=self.root/'run_001'/'last.pt';checkpoint.parent.mkdir()
        checkpoint.write_bytes(b'not loaded by configuration resolver')
        workflow.write_json(checkpoint.parent/'run_info.json',{'arguments':{'contact_labels':settings['labels']}})
        return settings,signature,checkpoint

    def test_contact_resume_inherits_artifact_and_reward(self):
        settings,saved,checkpoint=self.contact_checkpoint()
        restored=workflow.resolve_settings(self.motion,saved=saved,checkpoint=checkpoint)
        self.assertEqual(settings,restored)
        self.assertEqual(saved,workflow.signature_fields(restored,saved))

    def test_resume_rejects_reward_changes_and_disabled_supervision(self):
        _,saved,checkpoint=self.contact_checkpoint()
        for options in ({'weight':.1},{'force':20.},{'mode':'off'}):
            with self.assertRaises(ValueError):
                workflow.resolve_settings(self.motion,saved=saved,checkpoint=checkpoint,**options)

    def test_resume_rejects_changed_source_signature(self):
        settings,saved,_=self.contact_checkpoint();saved['contact_code_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'implementation differs'):
            workflow.signature_fields(settings,saved)

    def test_legacy_label_argument_name_is_supported(self):
        settings,saved,checkpoint=self.contact_checkpoint()
        workflow.write_json(checkpoint.parent/'run_info.json',{'arguments':{'labels':settings['labels']}})
        self.assertEqual(workflow.checkpoint_labels(checkpoint),Path(settings['labels']))

    def test_failed_preparation_does_not_publish_partial_cache(self):
        with patch('contact_tracking.prepare.prepare',side_effect=RuntimeError('interrupted')):
            with self.assertRaisesRegex(RuntimeError,'interrupted'):self.prepare()
        annotations=self.motion.parent.parent/'annotations'
        self.assertFalse((annotations/'motion_contacts.json').exists())
        self.assertFalse(list(annotations.rglob('contacts.npz')))
        self.assertFalse(list(annotations.rglob('.preparing-*')))

    def test_distinct_motion_paths_do_not_replace_main_annotation_pointer(self):
        main=workflow.labels_pointer(self.motion)
        other=workflow.labels_pointer(self.motion.parent.parent/'provenance'/'motion.npz')
        self.assertNotEqual(main,other)


if __name__=='__main__':unittest.main()
