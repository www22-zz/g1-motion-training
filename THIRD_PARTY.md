# Source provenance

This private collaboration snapshot retains modified upstream code. It is not a replacement license for third-party materials.

| Component | Upstream | Baseline |
|---|---|---|
| GVHMR | https://github.com/zju3dv/GVHMR | Full source HEAD recorded in `docs/collaboration/environment/author-gvhmr.json` |
| GMR | https://github.com/YanjieZe/GMR | Full source HEAD recorded in `docs/collaboration/environment/author-gmr.json`; only G1 robot assets are bundled |
| BeyondMimic_G1 | https://github.com/Xingzb/BeyondMimic_G1 | Full source HEAD recorded in `docs/collaboration/environment/author-isaac.json` |
| Isaac Lab | https://github.com/isaac-sim/IsaacLab | `248258011975fae656954d21187ab1c3eb5d7981`; installed separately |
| PyTorch3D | https://github.com/facebookresearch/pytorch3d | `75ebeeaea0908c5527e7b1e305fbc7681382db47` plus included patch |
| Chumpy | https://github.com/mattloper/chumpy | Verified PyPI 0.70 source distribution plus included patch |

GVHMR and GMR retain their upstream LICENSE files. The checked BeyondMimic_G1 snapshot contains license metadata in its package setup but no standalone LICENSE file; no replacement grant is invented here. Robot descriptions are preserved from the author's installed resource tree and retain their available notices. Pretrained weights and SMPL/SMPL-X models are provisioned separately under their original acquisition terms.

Exact packaged file SHA256 values are recorded in `manifests/source-files.json`. Local path configuration, generated motion data, trained experts and environment archives are excluded from Git.
