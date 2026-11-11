import argparse
import pathlib
import time
import json
import pickle

import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.smpl import load_gvhmr_pred_file, get_gvhmr_data_offline_fast
from general_motion_retargeting.utils.motion_storage import motion_name, stage_dir
from general_motion_retargeting.utils.auto_grounding import auto_ground_motion

from rich import print

if __name__ == "__main__":
    
    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gvhmr_pred_file",
        help="SMPLX motion file to load.",
        type=str,
        required=True,
    )
    
    parser.add_argument(
        "--robot",
        choices=["unitree_g1", "unitree_g1_with_hands", "unitree_h1", "unitree_h1_2",
                 "booster_t1", "booster_t1_29dof","stanford_toddy", "fourier_n1", 
                "engineai_pm01", "kuavo_s45", "hightorque_hi", "galaxea_r1pro", "berkeley_humanoid_lite", "booster_k1",
                "pnd_adam_lite", "openloong", "tienkung"],
        default="unitree_g1",
    )
    
    parser.add_argument(
        "--save_path",
        default=None,
        help="Override save path; default: ~/motion_data/<motion>/gmr/motion.pkl",
    )
    parser.add_argument("--motion_name", help="Action folder name; inferred from the input by default")
    parser.add_argument("--headless", action="store_true", help="Retarget and save without opening a viewer")
    parser.add_argument('--grounding', choices=('auto', 'off', 'required'), default='auto',
                        help='Default auto: repair actual G1 soles when video contact evidence is eligible; '
                             'off: original IK; required: fail without a repaired motion')
    parser.add_argument('--static_camera', action=argparse.BooleanOptionalAction, default=None,
                        help='Override GVHMR camera metadata for grounding only')
    parser.add_argument('--flat_ground', action=argparse.BooleanOptionalAction, default=None,
                        help='Declare flat/nonflat ground; auto otherwise checks a consistent image floor band')
    
    parser.add_argument(
        "--loop",
        default=False,
        action="store_true",
        help="Loop the motion.",
    )

    parser.add_argument(
        "--record_video",
        default=False,
        action="store_true",
        help="Record the video.",
    )

    parser.add_argument(
        "--tgt_fps",
        type=float,
        default=None,
        help="Output frame rate. By default preserve the GVHMR source frame rate.",
    )

    parser.add_argument(
        "--rate_limit",
        default=False,
        action="store_true",
        help="Limit the rate of the retargeted robot motion to keep the same as the human motion.",
    )

    args = parser.parse_args()
    if args.headless and (args.loop or args.record_video):
        parser.error("--headless cannot be combined with --loop or --record_video")
    try:
        action_name = motion_name(args.gvhmr_pred_file, args.motion_name)
    except ValueError as exc:
        parser.error(str(exc))
    if not pathlib.Path(args.gvhmr_pred_file).expanduser().is_file():
        parser.error(f"GVHMR prediction does not exist: {args.gvhmr_pred_file}")
    args.gvhmr_pred_file = str(pathlib.Path(args.gvhmr_pred_file).expanduser().resolve())
    filename = "motion.pkl" if args.robot == "unitree_g1" else f"{args.robot}.pkl"
    args.save_path = str(pathlib.Path(args.save_path).expanduser().resolve() if args.save_path else
                         stage_dir(args.gvhmr_pred_file, "gmr", action_name) / filename)
    pathlib.Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"Robot motion output: {args.save_path}")

    SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"
    
    
    # Load SMPLX trajectory
    smplx_data, body_model, smplx_output, actual_human_height = load_gvhmr_pred_file(
        args.gvhmr_pred_file, SMPLX_FOLDER
    )
    
    # align fps
    smplx_data_frames, aligned_fps = get_gvhmr_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=args.tgt_fps
    )
    print(f"Motion timing: source {smplx_data['mocap_frame_rate'].item():.5f} fps -> "
          f"output {aligned_fps:.5f} fps, {len(smplx_data_frames)} frames "
          f"({len(smplx_data_frames) / aligned_fps:.3f} seconds)")
    
    
   
    # Initialize the retargeting system
    retarget = GMR(
        actual_human_height=actual_human_height,
        src_human="smplx",
        tgt_robot=args.robot,
    )
    if retarget.initialize_root_pose(smplx_data_frames[0]):
        print("Initialized robot root from the first human pose.")
    
    # Complete IK and temporal sole repair before either playback or export.
    # Per-frame human-target grounding is deliberately disabled: its fixed
    # ankle height cannot represent actual robot soles or genuine flight.
    qpos_list = []
    try:
        started = time.time()
        for i, frame in enumerate(smplx_data_frames):
            qpos_list.append(retarget.retarget(frame).copy())
            if time.time() - started > 2:
                print(f'IK: {i + 1}/{len(smplx_data_frames)} frames')
                started = time.time()
    except KeyboardInterrupt:
        print('Interrupted during IK; existing exports were preserved.')
        raise SystemExit(130)
    qpos_array = np.asarray(qpos_list)
    raw_motion = {
        'fps': aligned_fps, 'root_pos': qpos_array[:, :3],
        'root_rot': qpos_array[:, [4, 5, 6, 3]], 'dof_pos': qpos_array[:, 7:],
        'local_body_pos': None, 'link_body_list': None,
        'source_file': args.gvhmr_pred_file, 'motion_name': action_name, 'robot': args.robot,
    }
    motion_data, grounding_report, grounding_trace = auto_ground_motion(
        raw_motion, getattr(retarget, 'model', None), args.gvhmr_pred_file,
        mode=args.grounding, static_camera=args.static_camera, flat_ground=args.flat_ground,
        progress=lambda info: print(f'Grounding: {info}'))
    print(f"Grounding: {grounding_report['status']} "
          f"{grounding_report.get('reason') or ''}")
    output_path = pathlib.Path(args.save_path)

    def save_diagnostics():
        output_path.with_suffix('.grounding.json').write_text(
            json.dumps(grounding_report, indent=2, allow_nan=False) + '\n')
        if grounding_trace:
            np.savez_compressed(output_path.with_suffix('.grounding.npz'), **grounding_trace)

    if args.grounding == 'required' and not grounding_report['accepted']:
        save_diagnostics()
        print('Required sole repair did not pass; no motion or playback was published.')
        raise SystemExit(2)
    if not grounding_report['accepted']:
        motion_data = dict(motion_data, grounding_attempt=grounding_report)

    video_path = output_path.with_suffix(".mp4")
    robot_motion_viewer = None if args.headless else RobotMotionViewer(robot_type=args.robot,
                                            motion_fps=aligned_fps,
                                            transparent_robot=0,
                                            record_video=args.record_video,
                                            video_path=str(video_path),)
    

    completed = args.headless
    try:
        while robot_motion_viewer is not None:
            for i in range(len(smplx_data_frames)):
                robot_motion_viewer.step(
                    root_pos=motion_data['root_pos'][i],
                    root_rot=motion_data['root_rot'][i, [3, 0, 1, 2]],
                    dof_pos=motion_data['dof_pos'][i],
                    rate_limit=args.rate_limit,
                )
            completed = True
            if not args.loop:
                break
    except KeyboardInterrupt:
        print("Interrupted. Only a fully completed motion cycle can be saved.")
    finally:
        if robot_motion_viewer is not None:
            robot_motion_viewer.close()
            
    if completed:
        save_diagnostics()
        if grounding_report['accepted']:
            raw_path = output_path.with_suffix('.raw.pkl')
            raw_path.write_bytes(pickle.dumps(raw_motion, protocol=pickle.HIGHEST_PROTOCOL))
        temporary_path = pathlib.Path(args.save_path).with_suffix(".pkl.tmp")
        try:
            with temporary_path.open("wb") as f:
                pickle.dump(motion_data, f)
            temporary_path.replace(args.save_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f"Saved to {args.save_path}")
