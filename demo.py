import argparse
import sys
import os

import torch
import shutil
import pickle
import subprocess
import tempfile
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import joblib
from scripts.scripts_test_video.detect_track_video import detect_track_video
from scripts.scripts_test_video.hawor_video import hawor_motion_estimation, hawor_infiller
from scripts.scripts_test_video.hawor_slam import hawor_slam
from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
from lib.eval_utils.custom_utils import load_slam_cam


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_focal", type=float)
    parser.add_argument("--video_path", type=str, default='example/video_0.mp4')
    parser.add_argument("--input_type", type=str, default='file')
    parser.add_argument("--checkpoint",  type=str, default='./weights/hawor/checkpoints/hawor.ckpt')
    parser.add_argument("--infiller_weight",  type=str, default='./weights/hawor/checkpoints/infiller.pt')
    parser.add_argument("--vis_mode",  type=str, default=None, help='cam | world. If omitted, render both as world.mp4 and cam.mp4')
    parser.add_argument("--output_path", type=str, default=None,
                        help="Optional full path (.mp4) for the rendered video. "
                             "If not set, defaults to <video_dir>/vis_<start>_<end>/aitviewer/video_0.mp4")
    parser.add_argument("--smooth_rot", type=lambda s: str(s).lower() not in ("false", "0", "no"), default=True,
                        help="Apply rotation smoothing on infiller output (default: True). "
                             "Pass --smooth_rot false to disable.")
    parser.add_argument("--smooth_root_cutoff", type=float, default=3.0,
                        help="Butterworth low-pass cutoff (Hz) for the world-space root rotation.")
    parser.add_argument("--smooth_joint_cutoff", type=float, default=5.0,
                        help="Butterworth low-pass cutoff (Hz) for each MANO child joint rotation.")
    parser.add_argument("--smooth_trans", type=lambda s: str(s).lower() not in ("false", "0", "no"), default=True,
                        help="Apply translation smoothing on infiller output (default: True). "
                             "Pass --smooth_trans false to disable.")
    parser.add_argument("--smooth_trans_cutoff", type=float, default=4.0,
                        help="Butterworth low-pass cutoff (Hz) for world-space hand-root translation.")
    parser.add_argument("--smooth_trans_median_thresh", type=float, default=0.02,
                        help="Per-axis median-spike threshold (meters) for translation.")
    args = parser.parse_args()

    start_idx, end_idx, seq_folder, imgfiles = detect_track_video(args)

    frame_chunks_all, img_focal = hawor_motion_estimation(args, start_idx, end_idx, seq_folder)

    slam_path = os.path.join(seq_folder, f"SLAM/hawor_slam_w_scale_{start_idx}_{end_idx}.npz")
    if not os.path.exists(slam_path):
        hawor_slam(args, start_idx, end_idx)
    slam_path = os.path.join(seq_folder, f"SLAM/hawor_slam_w_scale_{start_idx}_{end_idx}.npz")
    R_w2c_sla_all, t_w2c_sla_all, R_c2w_sla_all, t_c2w_sla_all = load_slam_cam(slam_path)

    pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = hawor_infiller(args, start_idx, end_idx, frame_chunks_all)

    # Optional rotation smoothing (median + quaternion unwrap + Butterworth low-pass)
    # to reduce per-frame jitter in the final hand estimates. Root is filtered in
    # world space, the 15 MANO child joints are filtered in local space.
    if args.smooth_rot:
        from lib.utils.rot_smooth import smooth_hand_pose_world
        for hand_idx in (0, 1):
            if pred_valid[hand_idx].sum() < 2:
                continue
            rot_np = pred_rot[hand_idx].cpu().numpy()
            hp_np = pred_hand_pose[hand_idx].cpu().numpy()
            rot_s, hp_s = smooth_hand_pose_world(
                rot_np, hp_np,
                fs=30.0,
                root_cutoff=args.smooth_root_cutoff,
                joint_cutoff=args.smooth_joint_cutoff,
            )
            pred_rot[hand_idx] = torch.from_numpy(rot_s).to(pred_rot.dtype)
            pred_hand_pose[hand_idx] = torch.from_numpy(hp_s).to(pred_hand_pose.dtype)
        print(f"applied rotation smoothing (root_cutoff={args.smooth_root_cutoff} Hz, "
              f"joint_cutoff={args.smooth_joint_cutoff} Hz)")

    # Optional translation smoothing (median spike removal + Butterworth low-pass)
    # on world-space hand-root translation. Operates per hand, in meters.
    if args.smooth_trans:
        from lib.utils.rot_smooth import smooth_hand_translation_world
        for hand_idx in (0, 1):
            if pred_valid[hand_idx].sum() < 2:
                continue
            trans_np = pred_trans[hand_idx].cpu().numpy()
            trans_s = smooth_hand_translation_world(
                trans_np,
                fs=30.0,
                cutoff=args.smooth_trans_cutoff,
                median_threshold=args.smooth_trans_median_thresh,
                do_median=True,
            )
            pred_trans[hand_idx] = torch.from_numpy(trans_s).to(pred_trans.dtype)
        print(f"applied translation smoothing (cutoff={args.smooth_trans_cutoff} Hz, "
              f"median_thresh={args.smooth_trans_median_thresh} m)")

    # vis sequence for this video
    hand2idx = {
        "right": 1,
        "left": 0
    }
    vis_start = 0
    vis_end = pred_trans.shape[1] - 1
            
    # get faces
    faces = get_mano_faces()
    faces_new = np.array([[92, 38, 234],
            [234, 38, 239],
            [38, 122, 239],
            [239, 122, 279],
            [122, 118, 279],
            [279, 118, 215],
            [118, 117, 215],
            [215, 117, 214],
            [117, 119, 214],
            [214, 119, 121],
            [119, 120, 121],
            [121, 120, 78],
            [120, 108, 78],
            [78, 108, 79]])
    faces_right = np.concatenate([faces, faces_new], axis=0)

    # get right hand vertices
    hand = 'right'
    hand_idx = hand2idx[hand]
    pred_glob_r = run_mano(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    right_verts = pred_glob_r['vertices'][0]
    right_dict = {
            'vertices': right_verts.unsqueeze(0),
            'faces': faces_right,
        }

    # get left hand vertices
    faces_left = faces_right[:,[0,2,1]]
    hand = 'left'
    hand_idx = hand2idx[hand]
    pred_glob_l = run_mano_left(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    left_verts = pred_glob_l['vertices'][0]
    left_dict = {
            'vertices': left_verts.unsqueeze(0),
            'faces': faces_left,
        }

    R_x = torch.tensor([[1,  0,  0],
                        [0, -1,  0],
                        [0,  0, -1]]).float()
    R_c2w_sla_all = torch.einsum('ij,njk->nik', R_x, R_c2w_sla_all)
    t_c2w_sla_all = torch.einsum('ij,nj->ni', R_x, t_c2w_sla_all)
    R_w2c_sla_all = R_c2w_sla_all.transpose(-1, -2)
    t_w2c_sla_all = -torch.einsum("bij,bj->bi", R_w2c_sla_all, t_c2w_sla_all)
    left_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, left_dict['vertices'].cpu())
    right_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, right_dict['vertices'].cpu())
    
    # Here we use aitviewer(https://github.com/eth-ait/aitviewer) for simple visualization.
    output_pth = os.path.join(seq_folder, f"vis_{vis_start}_{vis_end}")
    if not os.path.exists(output_pth):
        os.makedirs(output_pth)
    image_names = imgfiles[vis_start:vis_end]
    aitviewer_dir = os.path.join(output_pth, 'aitviewer')
    print(f"vis {vis_start} to {vis_end}")

    # Run each render mode in its own subprocess. aitviewer caches compiled GL
    # shader programs in module-level lru_caches and binds them to the first
    # moderngl EGL context that is created; trying to reuse them in a second
    # HeadlessRenderer (a different context) crashes with
    # "_moderngl.Error: the program belongs to a different context". Spawning a
    # fresh interpreter per mode side-steps the issue entirely and also
    # guarantees the world / cam outputs do not clobber each other inside the
    # shared aitviewer/ directory.
    if args.vis_mode is None:
        modes_to_run = [("world", "world.mp4"), ("cam", "cam.mp4")]
    elif args.vis_mode == "world":
        modes_to_run = [("world", None)]
    elif args.vis_mode == "cam":
        modes_to_run = [("cam", None)]
    else:
        raise ValueError(f"unsupported vis_mode: {args.vis_mode!r}, expected cam | world")

    render_payload = {
        "left_dict": left_dict,
        "right_dict": right_dict,
        "output_pth": output_pth,
        "img_focal": img_focal,
        "image_names": image_names,
        "R_c2w": R_c2w_sla_all[vis_start:vis_end],
        "t_c2w": t_c2w_sla_all[vis_start:vis_end],
        "R_w2c": R_w2c_sla_all[vis_start:vis_end],
        "t_w2c": t_w2c_sla_all[vis_start:vis_end],
    }

    render_script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "lib", "vis", "render_subprocess.py"
    )

    rendered_video_paths = []
    payload_fd, payload_path = tempfile.mkstemp(prefix="hawor_render_", suffix=".pkl")
    try:
        with os.fdopen(payload_fd, "wb") as pf:
            pickle.dump(render_payload, pf, protocol=pickle.HIGHEST_PROTOCOL)

        for mode, final_name in modes_to_run:
            marker_fd, marker_path = tempfile.mkstemp(prefix="hawor_render_", suffix=".txt")
            os.close(marker_fd)
            try:
                cmd = [
                    sys.executable,
                    render_script,
                    "--payload", payload_path,
                    "--mode", mode,
                    "--output-marker", marker_path,
                ]
                if final_name is not None:
                    cmd += ["--final-name", final_name]

                result = subprocess.run(cmd)
                if result.returncode != 0:
                    raise RuntimeError(
                        f"render subprocess for mode={mode!r} failed "
                        f"(returncode={result.returncode})"
                    )

                with open(marker_path) as mf:
                    video_path = mf.read().strip()
                if video_path and os.path.exists(video_path):
                    rendered_video_paths.append(video_path)
                else:
                    print(f"[WARN] render subprocess for mode={mode!r} did not "
                          f"produce a video (got {video_path!r})")
            finally:
                try:
                    os.remove(marker_path)
                except OSError:
                    pass
    finally:
        try:
            os.remove(payload_path)
        except OSError:
            pass

    rendered_video_paths = [p for p in rendered_video_paths if p is not None and os.path.exists(p)]

    if args.output_path is not None:
        out_arg = os.path.abspath(args.output_path)
        if args.vis_mode is None:
            out_dir = out_arg if not out_arg.endswith('.mp4') else (os.path.dirname(out_arg) or '.')
            os.makedirs(out_dir, exist_ok=True)
            for name in ('world.mp4', 'cam.mp4'):
                src = os.path.join(aitviewer_dir, name)
                if not os.path.exists(src):
                    print(f"[WARN] expected rendered video not found at {src}, skipped")
                    continue
                dst = os.path.join(out_dir, name)
                shutil.move(src, dst)
                print(f"saved rendered video to: {dst}")
        else:
            rendered_video_path = rendered_video_paths[0] if rendered_video_paths else None
            if rendered_video_path is None or not os.path.exists(rendered_video_path):
                print(f"[WARN] expected rendered video not found at {rendered_video_path}, --output_path ignored")
            else:
                os.makedirs(os.path.dirname(out_arg) or ".", exist_ok=True)
                shutil.move(rendered_video_path, out_arg)
                print(f"saved rendered video to: {out_arg}")
    else:
        for path in rendered_video_paths:
            print(f"saved rendered video to: {path}")

    print("finish")



