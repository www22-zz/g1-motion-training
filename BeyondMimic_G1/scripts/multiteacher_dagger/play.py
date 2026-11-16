"""Interactive action queue driven by ONE DAgger actor and external NPZ references."""
import argparse
from pathlib import Path
import queue
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from multiteacher_dagger.inference import load_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--commands', default='')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--seconds', type=float, default=0., help='0: until window closes or quit')
    parser.add_argument('--control-delay-ms', type=float)
    parser.add_argument('--allow-validation-only', action='store_true')
    args = parser.parse_args()
    if args.seconds < 0 or (args.headless and not args.seconds):
        parser.error('Headless playback requires positive --seconds')
    torch.set_num_threads(1)
    dispatcher, _ = load_student(args.bundle, args.allow_validation_only, args.control_delay_ms)
    if args.commands:
        dispatcher.command(args.commands)
    incoming = queue.Queue()
    def read_input():
        while True:
            try:
                incoming.put(input('学生指令> '))
            except EOFError:
                return
    viewer = None
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(dispatcher.base.model, dispatcher.base.data)
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3., -20., 135.
        threading.Thread(target=read_input, daemon=True).start()
    print('ONE_STUDENT_READY; 深蹲 / 开合跳 / 高抬腿 / 跳舞 / 站立 / 状态 / 重置 / 退出', flush=True)
    running = True
    try:
        while running and (not args.seconds or dispatcher.base.data.time < args.seconds) and (viewer is None or viewer.is_running()):
            tic = time.monotonic()
            while not incoming.empty():
                try:
                    text = incoming.get_nowait()
                    running = dispatcher.command(text)
                    print('STATE', dispatcher.state, dispatcher.active, dispatcher.frame,
                          'pending', list(dispatcher.pending), 'failed', dispatcher.failed, flush=True)
                except ValueError as exc:
                    print(str(exc), flush=True)
            if not running:
                break
            dispatcher.tick()
            if dispatcher.state == 'fault':
                print('STUDENT_FAILED', dispatcher.failed[-1], flush=True)
                break
            if viewer is not None:
                viewer.cam.lookat[:] = [*dispatcher.base.data.qpos[:2], .8]
                viewer.sync()
                time.sleep(max(0., dispatcher.dt-(time.monotonic()-tic)))
    finally:
        if viewer is not None:
            viewer.close()
        print('TEACHER_QUERIES', dispatcher.teacher_queries, 'STUDENT_STEPS', dispatcher.student_steps,
              'COMPLETED', dispatcher.completed, flush=True)


if __name__ == '__main__':
    main()
