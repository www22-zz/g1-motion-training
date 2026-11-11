import cv2
import torch
import pytorch_lightning as pl
import numpy as np
import argparse
import json
import hashlib
from fractions import Fraction
from hmr4d.utils.pylogger import Log
import hydra
from hydra import initialize_config_module, compose
from pathlib import Path
from pytorch3d.transforms import quaternion_to_matrix

from hmr4d.configs import register_store_gvhmr
from hmr4d.utils.video_io_utils import (
    get_video_lwh,
    read_video_np,
    save_video,
    merge_videos_horizontal,
    get_writer,
    get_video_reader,
)
from hmr4d.utils.vis.cv2_utils import draw_bbx_xyxy_on_image_batch, draw_coco17_skeleton_batch
from hmr4d.utils.demo_timing import MODEL_FPS, prepare_model_video, prediction_at_source_times
from hmr4d.utils.motion_storage import archive_video, motion_name, stage_dir

from hmr4d.utils.preproc import Tracker, Extractor, VitPoseExtractor, SimpleVO

from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy, estimate_K, convert_K_to_K4, create_camera_sensor
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.net_utils import detach_to_cpu, to_cuda
from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.vis.renderer import Renderer, get_global_cameras_static, get_ground_params_from_points
from tqdm import tqdm
from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay
from einops import einsum, rearrange


CRF = 23  # 17 is lossless, every +6 halves the mp4 size


def parse_args_to_cfg():
    # Put all args to cfg
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="inputs/demo/dance_3.mp4")
    parser.add_argument("--output_root", type=str, default=None,
                        help="Override output root; default: ~/motion_data/<motion>/gvhmr")
    parser.add_argument("--motion_name", help="Action folder name; default: video filename")
    parser.add_argument("--inference_fps", choices=("30", "source"), default="source",
                        help="30: baseline; source: experimental inference on every original frame")
    parser.add_argument("--skip_render", action="store_true", help="Save predictions without rendering meshes")
    parser.add_argument('--ground_refinement', choices=('legacy', 'contact', 'contact_pose'), default='legacy',
                        help='Experimental static/flat trajectory refinement; preserves main network weights')
    parser.add_argument('--flat_ground', action='store_true', help='Confirm a single flat ground surface')
    parser.add_argument('--foot_observations', choices=('wholebody', 'ankles'), default='wholebody',
                        help='Contact observations only; main network keeps original body17')
    parser.add_argument('--foot_checkpoint', default='inputs/checkpoints/vitpose/vitpose-h-wholebody.pth')
    parser.add_argument("-s", "--static_cam", action="store_true", help="If true, skip DPVO")
    parser.add_argument("--use_dpvo", action="store_true", help="If true, use DPVO. By default not using DPVO.")
    parser.add_argument(
        "--f_mm",
        type=int,
        default=None,
        help="Focal length of fullframe camera in mm. Leave it as None to use default values."
        "For iPhone 15p, the [0.5x, 1x, 2x, 3x] lens have typical values [13, 24, 48, 77]."
        "If the camera zoom in a lot, you can try 135, 200 or even larger values.",
    )
    parser.add_argument("--verbose", action="store_true", help="If true, draw intermediate results")
    args = parser.parse_args()
    if args.ground_refinement != 'legacy' and not (args.static_cam and args.flat_ground):
        parser.error('Contact refinement requires both -s and --flat_ground')
    if args.ground_refinement != 'legacy' and args.foot_observations == 'wholebody' and not Path(args.foot_checkpoint).is_file():
        parser.error('Wholebody checkpoint missing; supply --foot_checkpoint or explicitly choose --foot_observations ankles')

    if args.ground_refinement == 'contact_pose' and args.foot_observations != 'wholebody':
        parser.error('Sole-pose refinement requires --foot_observations wholebody')

    # Input
    video_path = Path(args.video).expanduser().resolve()
    assert video_path.exists(), f"Video not found at {video_path}"
    original_video_path = video_path
    try:
        action_name = motion_name(video_path, args.motion_name)
    except ValueError as exc:
        parser.error(str(exc))
    length, width, height = get_video_lwh(video_path)
    Log.info(f"[Input]: {video_path}")
    Log.info(f"(L, W, H) = ({length}, {width}, {height})")
    # Cfg
    with initialize_config_module(version_base="1.3", config_module=f"hmr4d.configs"):
        overrides = [
            f"video_name={json.dumps(action_name, ensure_ascii=False)}",
            f"static_cam={args.static_cam}",
            f"verbose={args.verbose}",
            f"use_dpvo={args.use_dpvo}",
        ]
        if args.f_mm is not None:
            overrides.append(f"f_mm={args.f_mm}")

        # Allow to change output root
        if args.output_root is not None:
            overrides.append(f"output_root={json.dumps(args.output_root, ensure_ascii=False)}")
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=overrides)
    cfg.inference_mode = args.inference_fps
    cfg.skip_render = args.skip_render
    cfg.ground_refinement, cfg.flat_ground = args.ground_refinement, args.flat_ground
    cfg.foot_observations, cfg.foot_checkpoint = args.foot_observations, args.foot_checkpoint
    if args.output_root is not None:
        cfg.output_dir = str(Path(args.output_root).expanduser().resolve() / action_name)
    else:
        cfg.output_dir = str(stage_dir(video_path, "gvhmr", action_name))
        try:
            video_path = archive_video(video_path, action_name)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    # Output
    Log.info(f"[Output Dir]: {cfg.output_dir}")
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)

    # Inference follows the source clock by default; exports always use source times.
    cfg.source_video_path = str(video_path.resolve())
    derived_keys = ("bbx", "bbx_xyxy_video_overlay", "vit_features", "vitpose", "vitpose_video_overlay",
                    "slam", "inference_results", "hmr4d_results", "incam_video", "global_video",
                    "incam_global_horiz_video", 'foot_keypoints', 'ground_report', 'ground_trace')
    settings = {"static_cam": cfg.static_cam, "use_dpvo": cfg.use_dpvo, "f_mm": cfg.f_mm}
    if cfg.ground_refinement != 'legacy':
        root = Path(__file__).resolve().parents[2]
        files = ['hmr4d/model/gvhmr/utils/ground_refinement.py',
                 'hmr4d/model/gvhmr/utils/postprocess.py', 'hmr4d/model/gvhmr/gvhmr_pl_demo.py',
                 'hmr4d/model/gvhmr/pipeline/gvhmr_pipeline.py', 'hmr4d/utils/preproc/vitpose.py',
                 'tools/demo/demo.py']
        if cfg.ground_refinement == 'contact_pose':
            files += ['hmr4d/model/gvhmr/utils/sole_pose_refinement.py',
                      'hmr4d/utils/body_model/smplx_lite.py']
        recipe = dict(mode=cfg.ground_refinement, flat_ground=True, foot_observations=cfg.foot_observations,
                      code_sha256=hashlib.sha256(b''.join((root/p).read_bytes() for p in files)).hexdigest())
        if cfg.foot_observations == 'wholebody':
            digest = hashlib.sha256()
            with Path(cfg.foot_checkpoint).open('rb') as stream:
                for chunk in iter(lambda: stream.read(8*1024*1024), b''): digest.update(chunk)
            recipe['foot_checkpoint_sha256'] = digest.hexdigest()
        if cfg.ground_refinement == 'contact_pose':
            digest = hashlib.sha256()
            with (root/'inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz').open('rb') as stream:
                for chunk in iter(lambda: stream.read(8*1024*1024), b''): digest.update(chunk)
            recipe['body_model_sha256'] = digest.hexdigest()
            recipe['joint_regressors_sha256'] = {
                name: hashlib.sha256((root/'hmr4d/utils/body_model'/name).read_bytes()).hexdigest()
                for name in ('smpl_coco17_J_regressor.pt', 'smplx2smpl_sparse.pt')}
        settings['ground_refinement'] = recipe
    if Path(cfg.paths.hmr4d_results).exists():
        old = json.loads(Path(cfg.paths.video_timing).read_text())
        old_settings = old.get('signature', {}).get('settings') or {}
        if ('ground_refinement' in old_settings or cfg.ground_refinement != 'legacy') and old_settings != settings:
            parser.error('Use a new --output_root/--motion_name for a different refinement recipe; preserving existing predictions')
    timing, changed = prepare_model_video(
        video_path, cfg.video_path, cfg.paths.video_timing, crf=CRF,
        settings=settings,
        invalidate_paths=[cfg.paths[key] for key in derived_keys],
        inference_mode=args.inference_fps,
    )
    manifest = {
        "motion_name": action_name,
        "input_video": str(original_video_path),
        "source_video": str(video_path),
        "source_fps": timing["source"]["fps_num"] / timing["source"]["fps_den"],
        "inference_fps": timing.get("inference_fps", MODEL_FPS),
        "inference_mode": args.inference_fps,
        "output_dir": str(Path(cfg.output_dir).resolve()),
        'ground_refinement': settings.get('ground_refinement', {'mode': 'legacy'}),
    }
    info_path = Path(cfg.output_dir) / "processing_info.json"
    info_path.write_text(json.dumps(manifest, indent=2) + "\n")
    cfg.source_fps_num = timing["source"]["fps_num"]
    cfg.source_fps_den = timing["source"]["fps_den"]
    cfg.inference_fps = timing.get("inference_fps", MODEL_FPS)
    Log.info(f"[Timing] Source {cfg.source_fps_num / cfg.source_fps_den:.5f} fps, "
             f'{timing["source"]["frame_count"]} frames -> model {cfg.inference_fps:.5f} fps, '
             f'{timing["inference_frame_count"]} frames')
    if args.inference_fps == "source" and cfg.inference_fps != MODEL_FPS:
        Log.warn("[Experimental] Every source frame enters the model. Existing weights are not fine-tuned for this rate.")
    Log.info("[Timing] Prepared model video" if changed else "[Timing] Reusing model video")

    return cfg


@torch.no_grad()
def run_preprocess(cfg):
    Log.info(f"[Preprocess] Start!")
    tic = Log.time()
    video_path = cfg.video_path
    paths = cfg.paths
    static_cam = cfg.static_cam
    verbose = cfg.verbose

    # Get bbx tracking result
    if not Path(paths.bbx).exists():
        tracker = Tracker()
        bbx_xyxy = tracker.get_one_track(video_path, fps=cfg.inference_fps).float()  # (L, 4)
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()  # (L, 3) apply aspect ratio and enlarge
        torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": bbx_xys}, paths.bbx)
        del tracker
    else:
        bbx_xys = torch.load(paths.bbx)["bbx_xys"]
        Log.info(f"[Preprocess] bbx (xyxy, xys) from {paths.bbx}")
    if verbose:
        video = read_video_np(video_path)
        bbx_xyxy = torch.load(paths.bbx)["bbx_xyxy"]
        video_overlay = draw_bbx_xyxy_on_image_batch(bbx_xyxy, video)
        save_video(video_overlay, cfg.paths.bbx_xyxy_video_overlay,
                   fps=Fraction(str(cfg.inference_fps)).limit_denominator(1000000))

    # Get VitPose
    if not Path(paths.vitpose).exists():
        vitpose_extractor = VitPoseExtractor()
        vitpose = vitpose_extractor.extract(video_path, bbx_xys)
        torch.save(vitpose, paths.vitpose)
        del vitpose_extractor
    else:
        vitpose = torch.load(paths.vitpose)
        Log.info(f"[Preprocess] vitpose from {paths.vitpose}")
    if verbose:
        video = read_video_np(video_path)
        video_overlay = draw_coco17_skeleton_batch(video, vitpose, 0.5)
        save_video(video_overlay, paths.vitpose_video_overlay,
                   fps=Fraction(str(cfg.inference_fps)).limit_denominator(1000000))

    if cfg.ground_refinement != 'legacy' and cfg.foot_observations == 'wholebody':
        if not Path(paths.foot_keypoints).exists():
            foot_extractor = VitPoseExtractor(number_joints=23, checkpoint=cfg.foot_checkpoint, batch_size=4)
            feet = foot_extractor.extract(video_path, bbx_xys)
            torch.save(feet, paths.foot_keypoints)
            del foot_extractor
            torch.cuda.empty_cache()
        Log.info(f'[Preprocess] Independent body/foot23 observations: {paths.foot_keypoints}')

    # Get vit features
    if not Path(paths.vit_features).exists():
        extractor = Extractor()
        vit_features = extractor.extract_video_features(video_path, bbx_xys)
        torch.save(vit_features, paths.vit_features)
        del extractor
    else:
        Log.info(f"[Preprocess] vit_features from {paths.vit_features}")

    # Get visual odometry results
    if not static_cam:  # use slam to get cam rotation
        if not Path(paths.slam).exists():
            if not cfg.use_dpvo:
                simple_vo = SimpleVO(cfg.video_path, scale=0.5,
                                     step=max(1, round(8 * cfg.inference_fps / MODEL_FPS)), method="sift", f_mm=cfg.f_mm)
                vo_results = simple_vo.compute()  # (L, 4, 4), numpy
                torch.save(vo_results, paths.slam)
            else:  # DPVO
                from hmr4d.utils.preproc.slam import SLAMModel

                length, width, height = get_video_lwh(cfg.video_path)
                K_fullimg = estimate_K(width, height)
                intrinsics = convert_K_to_K4(K_fullimg)
                slam = SLAMModel(video_path, width, height, intrinsics, buffer=4000, resize=0.5)
                bar = tqdm(total=length, desc="DPVO")
                while True:
                    ret = slam.track()
                    if ret:
                        bar.update()
                    else:
                        break
                slam_results = slam.process()  # (L, 7), numpy
                torch.save(slam_results, paths.slam)
        else:
            Log.info(f"[Preprocess] slam results from {paths.slam}")

    Log.info(f"[Preprocess] End. Time elapsed: {Log.time()-tic:.2f}s")


def load_data_dict(cfg):
    paths = cfg.paths
    length, width, height = get_video_lwh(cfg.video_path)
    if cfg.static_cam:
        R_w2c = torch.eye(3).repeat(length, 1, 1)
    else:
        # This local preprocessing cache contains NumPy camera matrices.
        traj = torch.load(cfg.paths.slam, weights_only=False)
        if cfg.use_dpvo:  # DPVO
            traj_quat = torch.from_numpy(traj[:, [6, 3, 4, 5]])
            R_w2c = quaternion_to_matrix(traj_quat).mT
        else:  # SimpleVO
            R_w2c = torch.from_numpy(traj[:, :3, :3])
    if cfg.f_mm is not None:
        K_fullimg = create_camera_sensor(width, height, cfg.f_mm)[2].repeat(length, 1, 1)
    else:
        K_fullimg = estimate_K(width, height).repeat(length, 1, 1)

    data = {
        "length": torch.tensor(length),
        "bbx_xys": torch.load(paths.bbx)["bbx_xys"],
        "kp2d": torch.load(paths.vitpose),
        "K_fullimg": K_fullimg,
        "cam_angvel": compute_cam_angvel(R_w2c),
        "f_imgseq": torch.load(paths.vit_features),
    }
    if cfg.ground_refinement != 'legacy' and cfg.foot_observations == 'wholebody':
        data['foot_kp2d'] = torch.load(paths.foot_keypoints)
    return data


def render_incam(cfg):
    incam_video_path = Path(cfg.paths.incam_video)
    if incam_video_path.exists():
        Log.info(f"[Render Incam] Video already exists at {incam_video_path}")
        return

    pred = torch.load(cfg.paths.hmr4d_results)
    smplx = make_smplx("supermotion").cuda()
    smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
    faces_smpl = make_smplx("smpl").faces

    # smpl
    smplx_out = smplx(**to_cuda(pred["smpl_params_incam"]))
    pred_c_verts = torch.stack([torch.matmul(smplx2smpl, v_) for v_ in smplx_out.vertices])

    # -- rendering code -- #
    video_path = cfg.source_video_path
    length, width, height = get_video_lwh(video_path)
    K = pred["K_fullimg"][0]

    # renderer
    renderer = Renderer(width, height, device="cuda", faces=faces_smpl, K=K)
    reader = get_video_reader(video_path)  # (F, H, W, 3), uint8, numpy

    # -- render mesh -- #
    verts_incam = pred_c_verts
    writer = get_writer(incam_video_path, fps=Fraction(cfg.source_fps_num, cfg.source_fps_den), crf=CRF)
    for i, img_raw in tqdm(enumerate(reader), total=get_video_lwh(video_path)[0], desc=f"Rendering Incam"):
        img = renderer.render_mesh(verts_incam[i].cuda(), img_raw, [0.8, 0.8, 0.8])

        writer.write_frame(img)
    writer.close()
    reader.close()


def render_global(cfg):
    global_video_path = Path(cfg.paths.global_video)
    if global_video_path.exists():
        Log.info(f"[Render Global] Video already exists at {global_video_path}")
        return

    debug_cam = False
    pred = torch.load(cfg.paths.hmr4d_results)
    smplx = make_smplx("supermotion").cuda()
    smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
    faces_smpl = make_smplx("smpl").faces
    J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt").cuda()

    # smpl
    smplx_out = smplx(**to_cuda(pred["smpl_params_global"]))
    pred_ay_verts = torch.stack([torch.matmul(smplx2smpl, v_) for v_ in smplx_out.vertices])

    def move_to_start_point_face_z(verts):
        "XZ to origin, Start from the ground, Face-Z"
        # position
        verts = verts.clone()  # (L, V, 3)
        offset = einsum(J_regressor, verts[0], "j v, v i -> j i")[0]  # (3)
        offset[1] = verts[:, :, [1]].min()
        verts = verts - offset
        # face direction
        T_ay2ayfz = compute_T_ayfz2ay(einsum(J_regressor, verts[[0]], "j v, l v i -> l j i"), inverse=True)
        verts = apply_T_on_points(verts, T_ay2ayfz)
        return verts

    verts_glob = move_to_start_point_face_z(pred_ay_verts)
    joints_glob = einsum(J_regressor, verts_glob, "j v, l v i -> l j i")  # (L, J, 3)
    global_R, global_T, global_lights = get_global_cameras_static(
        verts_glob.cpu(),
        beta=2.0,
        cam_height_degree=20,
        target_center_height=1.0,
    )

    # -- rendering code -- #
    video_path = cfg.source_video_path
    length, width, height = get_video_lwh(video_path)
    _, _, K = create_camera_sensor(width, height, 24)  # render as 24mm lens

    # renderer
    renderer = Renderer(width, height, device="cuda", faces=faces_smpl, K=K)
    # renderer = Renderer(width, height, device="cuda", faces=faces_smpl, K=K, bin_size=0)

    # -- render mesh -- #
    scale, cx, cz = get_ground_params_from_points(joints_glob[:, 0], verts_glob)
    renderer.set_ground(scale * 1.5, cx, cz)
    color = torch.ones(3).float().cuda() * 0.8

    render_length = length if not debug_cam else 8
    writer = get_writer(global_video_path, fps=Fraction(cfg.source_fps_num, cfg.source_fps_den), crf=CRF)
    for i in tqdm(range(render_length), desc=f"Rendering Global"):
        cameras = renderer.create_camera(global_R[i], global_T[i])
        img = renderer.render_with_ground(verts_glob[[i]], color[None], cameras, global_lights)
        writer.write_frame(img)
    writer.close()


if __name__ == "__main__":
    cfg = parse_args_to_cfg()
    paths = cfg.paths
    Log.info(f"[GPU]: {torch.cuda.get_device_name()}")
    Log.info(f'[GPU]: {torch.cuda.get_device_properties("cuda")}')

    # ===== Preprocess and save to disk ===== #
    run_preprocess(cfg)
    data = load_data_dict(cfg)

    # ===== HMR4D ===== #
    if not Path(paths.inference_results).exists():
        Log.info("[HMR4D] Predicting")
        model: DemoPL = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        tic = Log.sync_time()
        pred = model.predict(data, static_cam=cfg.static_cam, inference_fps=cfg.inference_fps,
                             ground_refinement=cfg.ground_refinement)
        pred = detach_to_cpu(pred)
        data_time = data["length"] / cfg.inference_fps
        Log.info(f"[HMR4D] Elapsed: {Log.sync_time() - tic:.2f}s for data-length={data_time:.1f}s")
        torch.save(pred, paths.inference_results)

    if cfg.ground_refinement != 'legacy':
        cached_prediction = torch.load(paths.inference_results, map_location='cpu', weights_only=False)
        report = cached_prediction['ground_refinement']
        Path(paths.ground_report).write_text(json.dumps(report, indent=2)+'\n')
        trace = cached_prediction['net_outputs']['ground_refinement_trace']
        np.savez_compressed(paths.ground_trace, **{k:v.numpy() for k,v in trace.items()}, fps=cfg.inference_fps)
        Log.info(f"[Ground Refinement] accepted={report['accepted']} reason={report['reason']} report={paths.ground_report}")
        if not report['accepted']:
            Log.warn('Refinement rejected: diagnostics and baseline retained in raw predictions; no training reference exported')
            raise SystemExit(2)

    if not Path(paths.hmr4d_results).exists():
        raw_prediction = torch.load(paths.inference_results)
        timing = json.loads(Path(paths.video_timing).read_text())
        pred = prediction_at_source_times(raw_prediction, timing)
        pred["inference_results_path"] = str(Path(paths.inference_results).resolve())
        torch.save(pred, paths.hmr4d_results)
        Log.info(f'[Export] {len(pred["frame_times"])} poses at {pred["fps"]:.5f} fps')

    # ===== Render ===== #
    if cfg.skip_render:
        Log.info("[Render] Skipped. Prediction files are ready.")
        raise SystemExit(0)
    render_incam(cfg)
    render_global(cfg)
    if not Path(paths.incam_global_horiz_video).exists():
        Log.info("[Merge Videos]")
        merge_videos_horizontal([paths.incam_video, paths.global_video], paths.incam_global_horiz_video)
