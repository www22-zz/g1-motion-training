> 团队协作请先阅读仓库根目录 README 和 `docs/collaboration/HANDOFF.md`。下文保留上游或历史说明，默认训练以团队手册为准。

# GVHMR: World-Grounded Human Motion Recovery via Gravity-View Coordinates
### [Project Page](https://zju3dv.github.io/gvhmr) | [Paper](https://arxiv.org/abs/2409.06662)

> World-Grounded Human Motion Recovery via Gravity-View Coordinates  
> [Zehong Shen](https://zehongs.github.io/)<sup>\*</sup>,
[Huaijin Pi](https://phj128.github.io/)<sup>\*</sup>,
[Yan Xia](https://isshikihugh.github.io/scholar),
[Zhi Cen](https://scholar.google.com/citations?user=Xyy-uFMAAAAJ),
[Sida Peng](https://pengsida.net/)<sup>†</sup>,
[Zechen Hu](https://zju3dv.github.io/gvhmr),
[Hujun Bao](http://www.cad.zju.edu.cn/home/bao/),
[Ruizhen Hu](https://csse.szu.edu.cn/staff/ruizhenhu/),
[Xiaowei Zhou](https://xzhou.me/)  
> SIGGRAPH Asia 2024

<p align="center">
    <img src=docs/example_video/project_teaser.gif alt="animated" />
</p>

## News 🔥

- [2025-03-08] By default not using DPVO. We implemented a SimpleVO, which is more efficient and compatible with GVHMR.
- [2025-03-08] We added a new option `f_mm` to specify the focal length of the fullframe camera in mm.

## Setup

Please see [installation](docs/INSTALL.md) for details.

## Quick Start

### [<img src="https://i.imgur.com/QCojoJk.png" width="30"> Google Colab demo for GVHMR](https://colab.research.google.com/drive/1N9WSchizHv2bfQqkE9Wuiegw_OT7mtGj?usp=sharing)

### [<img src="https://s2.loli.net/2024/09/15/aw3rElfQAsOkNCn.png" width="20"> HuggingFace demo for GVHMR](https://huggingface.co/spaces/LittleFrog/GVHMR)

### Demo
Demo entries are provided in `tools/demo`. Use `-s` to skip visual odometry if you know the camera is static, otherwise the camera will be estimated by DPVO.
We also provide a script `demo_folder.py` to inference a entire folder.
```shell
python tools/demo/demo.py --video=docs/example_video/tennis.mp4 -s
python tools/demo/demo_folder.py -f inputs/demo/folder_in -d outputs/demo/folder_out -s
```

By default, constant-frame-rate input is processed at its **original frame rate**.
Original videos are copied to `~/motion_data/<video_name>/source.mp4` on the first
run, and all predictions, timing metadata, caches and renders go to
`~/motion_data/<video_name>/gvhmr/`. Use `--motion_name walking_001` to choose the
action folder explicitly. Different videos with the same name are rejected rather
than silently replacing the archived original. Existing project outputs are not moved.
`MOTION_DATA_ROOT` can override the storage root. `--output_root` still overrides
the destination, using `<output_root>/<motion_name>/` and leaving the source in place.

Each output directory contains:

- `0_input_video.mp4`: the inference video (byte-identical to the original in source mode).
- `preprocess/` and `hmr4d_results_raw.pt`: preprocessing and full raw model predictions.
- `hmr4d_results.pt`: exported SMPL parameters, camera intrinsics and source-frame timestamps.
- `video_timing.json` and `processing_info.json`: source frame rate, inference rate and provenance.

For a static-camera clip:
```shell
python tools/demo/demo.py --video /path/to/walking.mp4 --motion_name walking_001 -s
```
Use `-s` only for a camera with no translation, rotation or zoom. The source must
have a constant frame rate. Every original frame enters tracking, ViTPose,
feature extraction and the temporal network. No final pose upsampling is performed.
`--skip_render` saves predictions without rendering mesh videos.

Experimental fixed-camera, flat-ground trajectory refinement is available with
`-s --flat_ground --ground_refinement contact`. It preserves the main GVHMR
network/weights and adds independent foot observations and a trajectory solver.
For actual SMPL-X sole geometry and bounded ankle/knee pose correction on top
of that trajectory, use `--ground_refinement contact_pose` with the same scene flags.
Use a new output variant and review acceptance and source/GMR previews first.
The default remains the original method. See [GROUND_REFINEMENT.md](docs/GROUND_REFINEMENT.md)
for requirements, limitations, reports and commands.

Use `--inference_fps 30` explicitly for the old 30 Hz baseline: poses are then
resampled back to source timestamps using quaternion SLERP for rotations and
linear interpolation for translations/shape. This reuses the same action folder
and invalidates incompatible caches; use a separate explicit `--output_root` if
you want to preserve both experiments. There are no automatic fps-specific folders.

This is an **experimental rate adapter, not a checkpoint trained at 60 fps**.
It scales rotary time positions, attention context and smoothing windows by elapsed
time, normalizes camera increments to the 30 Hz reference interval, and assumes
decoded translation increments are expressed per 30 Hz reference step before
converting them to the actual step. Contact blending and drift-correction limits
are also time-scaled. These are explicit inference assumptions; the learned pose,
contact and velocity heads have not been fine-tuned for the new observation rate.
Successful execution and correct frame counts do not establish better accuracy,
less foot sliding, or better robot-policy training. Compare against the 30 fps
baseline using ground truth and downstream metrics before adopting it.

### Reproduce
1. **Test**:
To reproduce the 3DPW, RICH, and EMDB results in a single run, use the following command:
    ```shell
    python tools/train.py global/task=gvhmr/test_3dpw_emdb_rich exp=gvhmr/mixed/mixed ckpt_path=inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt
    ```
    To test individual datasets, change `global/task` to `gvhmr/test_3dpw`, `gvhmr/test_rich`, or `gvhmr/test_emdb`.

2. **Train**:
To train the model, use the following command:
    ```shell
    # The gvhmr_siga24_release.ckpt is trained with 2x4090 for 420 epochs, note that different GPU settings may lead to different results.
    python tools/train.py exp=gvhmr/mixed/mixed
    ```
    During training, note that we do not employ post-processing as in the test script, so the global metrics results will differ (but should still be good for comparison with baseline methods).

# Citation

If you find this code useful for your research, please use the following BibTeX entry.

```
@inproceedings{shen2024gvhmr,
  title={World-Grounded Human Motion Recovery via Gravity-View Coordinates},
  author={Shen, Zehong and Pi, Huaijin and Xia, Yan and Cen, Zhi and Peng, Sida and Hu, Zechen and Bao, Hujun and Hu, Ruizhen and Zhou, Xiaowei},
  booktitle={SIGGRAPH Asia Conference Proceedings},
  year={2024}
}
```

# Acknowledgement

We thank the authors of
[WHAM](https://github.com/yohanshin/WHAM),
[4D-Humans](https://github.com/shubham-goel/4D-Humans),
and [ViTPose-Pytorch](https://github.com/gpastal24/ViTPose-Pytorch) for their great works, without which our project/code would not be possible.
