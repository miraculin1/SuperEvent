import argparse
import cv2
from glob import glob
import h5py
import hdf5plugin
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
from pandas import read_csv
from scipy.spatial.transform import Rotation as R
import time
import torch
from tqdm import tqdm
import yaml
import rosbag

from data.util import create_tencode_from_ts
from data_preparation.util import helpers
from models.super_event import SuperEvent, SuperEventFullRes
from models.util import fast_nms
from ts_generation.generate_ts import TsGenerator
from util import visualization
from util.eval_utils import fix_seed
from scipy.interpolate import interp1d
from scipy.spatial.transform import Slerp  # 引入Slerp类

from datetime import datetime

start_time = datetime.now()
np.random.seed(42)


def _closest_idx(poses, target_ts):
    idx = int(np.searchsorted(poses[:, 0], target_ts, side="left"))
    return min(max(idx, 0), len(poses) - 1)


def _interpolate_pose(poses, output_file=None):

    # 提取时间、位置和四元数
    timestamps = poses[:, 0]
    positions = poses[:, 1:4]  # x, y, z 轨迹坐标
    quaternions = poses[:, 4:]  # qx, qy, qz, qw 四元数

    # 去除重复时间戳（如果有的话），并确保时间戳是递增的
    unique_timestamps, unique_indices = np.unique(timestamps, return_index=True)
    positions = positions[unique_indices]
    quaternions = quaternions[unique_indices]

    # 确保时间戳是递增的（如果需要）
    if not np.all(np.diff(unique_timestamps) > 0):
        raise ValueError("时间戳必须是严格递增的，请检查输入数据。")

    # 定义目标时间，假设我们需要插值成 1000Hz (即每秒1000个数据点)
    target_time = np.arange(unique_timestamps[0], unique_timestamps[-1], 1 / 1000)

    # 对位置进行插值
    interp_x = interp1d(unique_timestamps, positions[:, 0], kind="linear")
    interp_y = interp1d(unique_timestamps, positions[:, 1], kind="linear")
    interp_z = interp1d(unique_timestamps, positions[:, 2], kind="linear")

    # 计算插值后的位置
    new_positions = np.column_stack((
        interp_x(target_time),
        interp_y(target_time),
        interp_z(target_time),
    ))

    # 使用球面线性插值（Slerp）对四元数进行插值
    rotations = R.from_quat(quaternions)  # 将四元数转换为旋转对象
    slerp = Slerp(unique_timestamps, rotations)  # 创建Slerp插值对象
    new_rotations = slerp(target_time)  # 对目标时间进行四元数插值

    # 获取插值后的四元数
    new_quaternions = new_rotations.as_quat()

    if output_file is None:
        new_timestamps = []
        for i, t in enumerate(target_time):
            # 使用原始时间戳范围进行插值后的时间戳
            timestamp = (
                unique_timestamps[0] + t - target_time[0]
            )  # 确保时间戳从原始时间戳开始
            new_timestamps.append(timestamp)

        return np.column_stack((new_timestamps, new_positions, new_quaternions))

    else:
        # 创建TUM格式的时间戳
        tum_data = []
        for i, t in enumerate(target_time):
            # 使用原始时间戳范围进行插值后的时间戳
            timestamp = (
                unique_timestamps[0] + t - target_time[0]
            )  # 确保时间戳从原始时间戳开始
            # 使用插值后的四元数和位置
            tum_data.append([
                timestamp,
                new_positions[i, 0],
                new_positions[i, 1],
                new_positions[i, 2],
                new_quaternions[i, 0],
                new_quaternions[i, 1],
                new_quaternions[i, 2],
                new_quaternions[i, 3],
            ])

        # 保存TUM格式的轨迹数据到新文件
        np.savetxt(
            output_file,
            tum_data,
            fmt="%.6f",
            delimiter=" ",
            header="# timestamp x y z qx qy qz qw",
            comments="",
        )

        print(f"插值后的 Pose 轨迹已保存为 TUM 格式文件：{output_file}")

def _dump(timestamp_pairs, kpts_pairs, method,dump_dir="/workspace/SuperEvent"):
    np.savez(os.path.join(dump_dir, f"{method}_{start_time}"), timestamp_pairs=timestamp_pairs, kpts_pairs=kpts_pairs)

def _normalize_pair_meta(meta):
    meta = np.asarray(meta)
    if meta.ndim == 1:
        return np.stack([meta, meta], axis=1)
    if meta.ndim == 2 and meta.shape[1] == 2:
        return meta
    raise ValueError(f"Unsupported pair meta shape: {meta.shape}")


def _parse_pair_name(pair_name):
    parts = os.path.normpath(pair_name).split(os.sep)
    scene_name = parts[-6]
    diff_name = parts[-5]
    seq_id = int(parts[-4].replace("P", ""))
    frame_idx = int(os.path.splitext(parts[-1])[0])
    return scene_name, diff_name, seq_id, frame_idx


def _load_calibration(calib_path):
    calib = np.genfromtxt(calib_path)
    calib = np.atleast_1d(calib).astype(np.float64)
    if calib.shape[0] == 4:
        calib = np.concatenate([calib, np.zeros(4, dtype=np.float64)])
    print(f"Loaded calibration from {calib_path}.")
    return helpers.get_camera_matrix_and_distortion_coeffs(calib)


def _resolve_calibration_path(dataset_path, tartan_base_dir, user_calib_path=""):
    if user_calib_path:
        if not os.path.exists(user_calib_path):
            raise FileNotFoundError(f"Calibration file not found: {user_calib_path}")
        return user_calib_path

    candidates = [
        os.path.join(dataset_path, "calib.txt"),
        os.path.join(dataset_path, "intrinsic.txt"),
        os.path.join(os.path.dirname(os.path.normpath(dataset_path)), "calib.txt"),
        os.path.join(os.path.dirname(os.path.normpath(dataset_path)), "intrinsic.txt"),
        os.path.join(tartan_base_dir, "calib.txt"),
        os.path.join(tartan_base_dir, "intrinsic.txt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not find camera calibration. Tried: " + ", ".join(candidates)
    )


def _scene_npz_path(scene_data_dir, scene_name):
    return os.path.join(scene_data_dir, "test", scene_name + ".npz")


def _seq_dir(tartan_base_dir, scene_name, diff_name, seq_id):
    return os.path.join(tartan_base_dir, "datasets", scene_name, diff_name, f"P{seq_id:03d}")


def _load_scene_pair_meta(scene_name, scene_data_dir):
    pairs_file = np.load(_scene_npz_path(scene_data_dir, scene_name))
    pairs_idx = pairs_file["pairs"]
    seq_ids = _normalize_pair_meta(pairs_file["seq_ids"])
    if "diffs" in pairs_file:
        diffs = _normalize_pair_meta(pairs_file["diffs"])
    else:
        diffs = np.zeros_like(seq_ids)
    return pairs_idx, seq_ids, diffs


def _load_dump(dump_path, tartan_base_dir, scene_name):
    file = np.load(dump_path, allow_pickle=True)
    timestamps_cache = {}
    pred_list = []

    for item in file:
        scene_name_0, diff_name_0, seq_id_0, idx0 = _parse_pair_name(item["pair_names"][0])
        scene_name_1, diff_name_1, seq_id_1, idx1 = _parse_pair_name(item["pair_names"][1])

        if scene_name != scene_name_0 or scene_name != scene_name_1:
            continue

        key0 = (scene_name_0, diff_name_0, seq_id_0)
        key1 = (scene_name_1, diff_name_1, seq_id_1)
        if key0 not in timestamps_cache:
            timestamps_cache[key0] = np.load(
                os.path.join(_seq_dir(tartan_base_dir, scene_name_0, diff_name_0, seq_id_0), "timestamps.npz")
            )["ts"]
        if key1 not in timestamps_cache:
            timestamps_cache[key1] = np.load(
                os.path.join(_seq_dir(tartan_base_dir, scene_name_1, diff_name_1, seq_id_1), "timestamps.npz")
            )["ts"]

        timestamp_pair = [timestamps_cache[key0][idx0], timestamps_cache[key1][idx1]]
        kpts_pair = np.stack((item["mkpts0_f"], item["mkpts1_f"]), axis=1)
        kpts_pair = np.roll(kpts_pair, 1, axis=-1)
        pred_list.append({
            "t_pair": timestamp_pair,
            "kpts_pair": kpts_pair,
            "matched": [],
            "seq_ids": np.array([seq_id_0, seq_id_1], dtype=np.int32),
        })

    return pred_list


def _load_tartan(scene_name, scene_data_dir, tartan_base_dir, raw_bag_dir):
    pairs_idx, seq_ids, diffs = _load_scene_pair_meta(scene_name, scene_data_dir)
    timestamp_pairs = np.zeros((len(pairs_idx), 2), dtype=np.float64)
    timestamps_cache = {}

    for row_idx, pair in enumerate(pairs_idx):
        for endpoint in [0, 1]:
            seq_id = int(seq_ids[row_idx, endpoint])
            diff_name = "Easy" if int(diffs[row_idx, endpoint]) == 0 else "Hard"
            cache_key = (scene_name, diff_name, seq_id)
            if cache_key not in timestamps_cache:
                timestamps_cache[cache_key] = np.load(
                    os.path.join(_seq_dir(tartan_base_dir, scene_name, diff_name, seq_id), "timestamps.npz")
                )["ts"]
            timestamp_pairs[row_idx, endpoint] = timestamps_cache[cache_key][pair[endpoint]]

    init_timestamp = 0.0
    scene_bag_path = os.path.join(raw_bag_dir, scene_name + ".bag")
    if os.path.exists(scene_bag_path):
        with rosbag.Bag(scene_bag_path, "r") as bag:
            init_timestamp = bag.get_start_time()
    return timestamp_pairs, init_timestamp


def _load_niu_scene_gt(scene_name, scene_data_dir, tartan_base_dir, raw_bag_dir):
    _, seq_ids, _ = _load_scene_pair_meta(scene_name, scene_data_dir)
    seq_gt = {}
    for seq_id in sorted(set(seq_ids.reshape(-1).astype(int).tolist())):
        seq_path = _seq_dir(tartan_base_dir, scene_name, "Easy", seq_id)
        traj_name_path = os.path.join(seq_path, "traj_name.txt")
        with open(traj_name_path, "r") as f:
            traj_name = f.read().strip()

        gt_path = os.path.join(raw_bag_dir, "gt", os.path.splitext(traj_name)[0] + ".tum")
        poses = np.genfromtxt(gt_path)
        poses = np.atleast_2d(poses)
        poses = _interpolate_pose(poses)

        timestamps = np.load(os.path.join(seq_path, "timestamps.npz"))["ts"].astype(np.float64)
        bag_path = os.path.join(raw_bag_dir, traj_name)
        if os.path.exists(bag_path):
            with rosbag.Bag(bag_path, "r") as bag:
                bag_start_time = bag.get_start_time()
            if not (poses[0, 0] <= timestamps[0] <= poses[-1, 0]):
                shifted_ts0 = timestamps[0] + bag_start_time
                if poses[0, 0] <= shifted_ts0 <= poses[-1, 0]:
                    timestamps = timestamps + bag_start_time

        seq_gt[seq_id] = {
            "poses": poses,
            "timestamps": timestamps,
            "traj_name": traj_name,
        }
    return seq_gt


def _load_niu(scene_name, scene_data_dir, tartan_base_dir, raw_bag_dir):
    pairs_idx, seq_ids, _ = _load_scene_pair_meta(scene_name, scene_data_dir)
    seq_gt = _load_niu_scene_gt(scene_name, scene_data_dir, tartan_base_dir, raw_bag_dir)

    timestamp_pairs = np.zeros((len(pairs_idx), 2), dtype=np.float64)
    for row_idx, pair in enumerate(pairs_idx):
        for endpoint in [0, 1]:
            seq_id = int(seq_ids[row_idx, endpoint])
            frame_idx = int(pair[endpoint])
            seq_timestamps = seq_gt[seq_id]["timestamps"]
            if frame_idx >= len(seq_timestamps):
                raise IndexError(
                    f"Frame index {frame_idx} out of range for {scene_name}/P{seq_id:03d} "
                    f"(len={len(seq_timestamps)})"
                )
            timestamp_pairs[row_idx, endpoint] = seq_timestamps[frame_idx]

    poses = np.concatenate([entry["poses"] for entry in seq_gt.values()], axis=0)
    poses = poses[np.argsort(poses[:, 0])]
    unique_timestamps, unique_indices = np.unique(poses[:, 0], return_index=True)
    del unique_timestamps  # only used to compute unique indices
    poses = poses[np.sort(unique_indices)]

    return poses, timestamp_pairs


def _build_event_accum_image(xs, ys, ps, shape):
    """Build accumulation image with plotting.py style normalization (uint8)."""
    h, w = int(shape[0]), int(shape[1])
    img = np.zeros((h, w), dtype=np.float32)
    if len(xs) == 0:
        return img.astype(np.uint8)

    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not np.any(valid):
        return img.astype(np.uint8)

    xs = xs[valid]
    ys = ys[valid]
    np.add.at(img, (ys, xs), 1.0)

    vmax = float(np.max(img))
    if vmax <= 1e-6:
        return np.zeros_like(img, dtype=np.uint8)
    img = (img / vmax) * 255.0
    img = np.clip(img, 0.0, 255.0)
    return img.astype(np.uint8)


def _sym_epi_err_numpy(pts0, pts1, E, K):
    """Squared symmetric epipolar distance, aligned with src/utils/metrics.py."""
    if len(pts0) == 0:
        return np.zeros((0,), dtype=np.float32)
    pts0 = np.asarray(pts0, dtype=np.float64)
    pts1 = np.asarray(pts1, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    pts0_n = (pts0 - K[[0, 1], [2, 2]][None]) / K[[0, 1], [0, 1]][None]
    pts1_n = (pts1 - K[[0, 1], [2, 2]][None]) / K[[0, 1], [0, 1]][None]
    pts0_h = np.concatenate([pts0_n, np.ones((len(pts0_n), 1), dtype=np.float64)], axis=1)
    pts1_h = np.concatenate([pts1_n, np.ones((len(pts1_n), 1), dtype=np.float64)], axis=1)

    Ep0 = pts0_h @ E.T
    p1Ep0 = np.sum(pts1_h * Ep0, axis=-1)
    Etp1 = pts1_h @ E
    denom = (Ep0[:, 0] ** 2 + Ep0[:, 1] ** 2) + (Etp1[:, 0] ** 2 + Etp1[:, 1] ** 2)
    denom = np.clip(denom, 1e-12, None)
    d = p1Ep0 ** 2 * (1.0 / np.clip(Ep0[:, 0] ** 2 + Ep0[:, 1] ** 2, 1e-12, None) +
                      1.0 / np.clip(Etp1[:, 0] ** 2 + Etp1[:, 1] ** 2, 1e-12, None))
    del denom
    return d.astype(np.float32)


def _skew(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def predict_keypoints(args, config, ts_shape, model, events, timestamp_pairs, start_time, end_time, cropped_shape=None, compiled=False):
    if cropped_shape is None:
        cropped_shape = ts_shape
    settings = {"shape": ts_shape, "delta_t": args.model_delta_t}
    ts_gen = TsGenerator(settings=settings, device=device)

    if args.dataset_name == "ecd":
        #  events = torch.from_numpy(events).to(device)
        events_t = np.array(events['t'])
    elif args.dataset_name in ["eds", "niu"]:
        # Load timestamps into numpy array to speed-up loop
        events_t = np.array(events['t'], dtype=np.int64)

    print("Starting event loop.")
    history_span_sec = float(1)
    pred_list = []
    ts_vis_list = []

    # Time measurement
    model_inference_time = 0.
    model_inference_iterations = 0
    nms_time = 0.
    nms_iterations = 0

    with torch.inference_mode():
        print("Warming up network...")
        for _ in range(100):
            example = torch.rand([1, config["input_channels"]] + cropped_shape).to(device)
            if compiled:
                example = example.to(torch.float16)
            model(example)
        print("Done. Starting evaluation with profiling.")

        for idx, timestamp_pair in enumerate(tqdm(timestamp_pairs)):

            kpts_pair = []
            desc_pair = []
            ts_pair = []
            # Skip if not in experiment time range
            if min(timestamp_pair) < start_time:
                print(f"[WARN] not started yet(start: {start_time}, ts: {min(timestamp_pair)}")
                continue
            if max(timestamp_pair) > end_time:
                print(f"[WARN] finished(end: {end_time}, ts: {max(timestamp_pair)})")
                break

            for timestamp in timestamp_pair:
                # Build TS from scratch with enough historical events before current timestamp.
                x_np = np.array([], dtype=np.int64)
                y_np = np.array([], dtype=np.int64)
                p_np = np.array([], dtype=np.int64)
                event_batch = torch.empty((0, 4), dtype=torch.float32, device=device)
                if args.dataset_name == "ecd":
                    prev_event_idx = int(np.searchsorted(events_t, timestamp - history_span_sec, side="left"))
                    current_event_idx = int(np.searchsorted(events_t, timestamp, side="right"))
                    x_np = np.asarray(events['x'][prev_event_idx:current_event_idx], dtype=np.int64)
                    y_np = np.asarray(events['y'][prev_event_idx:current_event_idx], dtype=np.int64)
                    p_np = np.asarray(events['p'][prev_event_idx:current_event_idx], dtype=np.int64)
                    t_slice = np.asarray(events_t[prev_event_idx:current_event_idx], dtype=np.float64)
                    if len(t_slice) > 0:
                        event_batch_np = np.vstack([
                            t_slice - t_slice[0],
                            x_np,
                            y_np,
                            p_np,
                        ]).T.astype(np.float32, copy=False)
                        event_batch = torch.from_numpy(event_batch_np).to(device)
                elif args.dataset_name in ["eds", "niu"]:
                    prev_event_idx = int(np.searchsorted(events_t, (timestamp - history_span_sec) * 1e6, side="left"))
                    current_event_idx = int(np.searchsorted(events_t, timestamp * 1e6, side="right"))
                    x_np = np.asarray(events['x'][prev_event_idx:current_event_idx], dtype=np.int64)
                    y_np = np.asarray(events['y'][prev_event_idx:current_event_idx], dtype=np.int64)
                    p_np = np.asarray(events['p'][prev_event_idx:current_event_idx], dtype=np.int64)
                    t_slice = np.asarray(events_t[prev_event_idx:current_event_idx], dtype=np.float64)
                    if len(t_slice) > 0:
                        event_batch_np = np.vstack([
                            (t_slice - t_slice[0]) * 1e-6,
                            x_np,
                            y_np,
                            p_np,
                        ]).T.astype(np.float32, copy=False)
                        event_batch = torch.from_numpy(event_batch_np).to(device)

                ts_gen.reset()
                if len(event_batch) > 0:
                    ts_gen.batch_update(event_batch)

                # Experiment
                # ----------
                # Get time surface
                ts = ts_gen.get_ts()

                # For ablation study: convert to other representations
                if config["input_representation"] == "ts":
                    ts = torch.max(ts[..., [2, 7]], dim=-1)[0][..., None]
                elif config["input_representation"] == "mcts_1":
                    ts = ts[..., [2, 7]]
                elif config["input_representation"] == "tencode":
                    ts = ts.cpu().numpy()
                    ts = create_tencode_from_ts(ts[..., 4], ts[..., 9], 0.01)  # EventPoint paper reports delta_t=10ms in the experiment section
                    ts = torch.from_numpy(ts).float().to(device)
                    ts = ts.permute(1, 2, 0)  # channels last to keep code cleaner (tencode only used for ablation)

                ts = ts.permute(2, 0, 1).unsqueeze(0)  # channels first
                ts = ts[..., crop_mask].reshape(list(ts.shape[:-2]) + cropped_shape)
                if compiled:
                    ts = ts.to(torch.float16)
                start_t_measurement = time.time()
                pred = model(ts)
                torch.cuda.synchronize()
                model_inference_time += (time.time() - start_t_measurement)
                model_inference_iterations += 1

                # Non-maximum-surpression
                if compiled:
                    pred = {"prob": pred[0], "descriptors": pred[1].to(torch.float32)}
                top_k = np.max(ts.shape) // 2
                start_t_measurement = time.time()
                kpts, _ = fast_nms(pred["prob"], config, top_k=top_k)
                torch.cuda.synchronize()
                nms_time += (time.time() - start_t_measurement)
                nms_iterations += 1

                # Extract descriptors
                desc = pred["descriptors"][0, :, kpts[0][:, 0], kpts[0][:, 1]].permute(1, 0).cpu().detach().numpy()
                kpts = kpts[0].cpu().detach().numpy()

                # Move kpts to original positions
                kpts[:, 0] += math.ceil(crop[0] / 2)
                kpts[:, 1] += math.ceil(crop[1] / 2)

                # Save keypoints and descriptors in list
                kpts_pair.append(kpts)
                desc_pair.append(desc)


                if args.visualize:
                    # Legacy debug view uses TS rendering.
                    ts_img = cv2.cvtColor(
                        visualization.ts2image(ts[0].detach().cpu().numpy().transpose(1, 2, 0)),
                        cv2.COLOR_BGR2GRAY,
                    )
                    ts_vis_list.append(ts_img)
                if args.vis_dump_path:
                    # For exported visualization, use event accumulation image instead of TS.
                    accum_img = _build_event_accum_image(x_np, y_np, p_np, ts_shape)
                    ts_pair.append(accum_img)

            item = {"t_pair": timestamp_pair, "kpts_pair": kpts_pair, "desc_pair": desc_pair}
            if args.vis_dump_path:
                item["ts_pair"] = ts_pair
            pred_list.append(item)

    return pred_list, ts_vis_list, model_inference_time, model_inference_iterations, nms_time, nms_iterations

def process_tracked_keypoints(kpts, num_keypoints_per_step, poses, start_time, end_time, max_eval_delta_t):
    pred_list = []
    for pose in tqdm(poses):
        # Skip if not in experiment time range
        if pose[0] < start_time:
            continue
        if pose[0] > end_time:
            break

        # Find relevant keypoints (that were last tracked)
        t = pose[0]
        kpts_step = kpts[kpts[:, 1] <= t][::-1]
        if kpts_step[0, 1] < t - max_eval_delta_t:  # Tracking failure (newest track is too long ago)
            pred_list.append({"t": pose[0], "kpts": np.array([[], []]).T,
                              "ids": [], "gt_t": pose[1:4], "gt_rot": pose[4:8]})
            continue
        _, idx = np.unique(kpts_step[:, 0], return_index=True)
        kpts_step = kpts_step[np.sort(idx)[:num_keypoints_per_step]]

        # Save keypoints and descriptors in list
        pred_list.append({"t": pose[0], "kpts": np.stack([kpts_step[:, 3], kpts_step[:, 2]], axis=1),  # Keypoints are transposed
                          "ids": kpts_step[:, 0], "gt_t": pose[1:4], "gt_rot": pose[4:8]})
    return pred_list

def calculate_pose_estimation_error(
    pred_list,
    poses,
    deg_intervals,
    max_delta_t,
    ransac_threshold=3.0,
    vis_records=None,
    vis_max_pairs=200,
    sequence_name="",
):
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    results = {"r_error": [], "inlier_ratio": [], "gt_rot": [], "dt": []}
    skip_until_step = 0
    for pair in tqdm(pred_list):
        pair_ts = pair['t_pair']
        kpts_pair = pair['kpts_pair']
        idx0 = _closest_idx(poses, pair_ts[0])
        idx1 = _closest_idx(poses, pair_ts[1])
        gt_rot = R.from_quat(poses[idx1][4:]).inv() * R.from_quat(poses[idx0][4:])
        abs_gt_rot_deg = np.linalg.norm(gt_rot.as_rotvec(degrees=True))
        # Match
        if "desc_pair" in pred_list[0].keys():
            desc_pair = pair['desc_pair']
            matches = bf.match(desc_pair[0], desc_pair[1])
            matched_kpts = np.array([[kpts_pair[0][m.queryIdx], kpts_pair[1][m.trainIdx]] for m in matches]).astype(np.float32)
        elif "ids" in pred_list[0].keys():
            raise NotImplementedError("IDS is not supported for pose esti error, yet")
            _, idxs_step, idxs_step_dist = np.intersect1d(pair["ids_pair"][0], pair["ids_pair"][1], return_indices=True)
            matched_kpts = np.array([kpts_pair[0][idxs_step], kpts_pair[1][idxs_step_dist]]).transpose(1, 0, 2)

            if args.visualize:
                matches = [cv2.DMatch(idxs_step[i], idxs_step_dist[i], 0, 0) for i in range(len(matched_kpts))]
        elif "matched" in pred_list[0].keys():
            matched_kpts = kpts_pair
        else:
            raise ValueError("Either descriptors or track id must be specified in predictions.")

        # Estimate pose
        matched_kpts = np.roll(matched_kpts, 1, axis=-1)  # Prediction is (row, column) instead of (x, y)
        gt_R_mat = (R.from_quat(poses[idx1][4:]).inv() * R.from_quat(poses[idx0][4:])).as_matrix()
        gt_t_vec = (
            R.from_quat(poses[idx1][4:]).inv().apply(poses[idx0][1:4] - poses[idx1][1:4])
        )
        gt_E = _skew(gt_t_vec) @ gt_R_mat
        epi_errs = _sym_epi_err_numpy(matched_kpts[:, 0], matched_kpts[:, 1], gt_E, camera_matrix)
        try:
            num_inliers, E, est_R, est_t, ransac_mask = cv2.recoverPose(points1=matched_kpts[:, 0].astype(np.float64), points2=matched_kpts[:, 1].astype(np.float64),
                                                                        cameraMatrix1=camera_matrix, cameraMatrix2=camera_matrix,
                                                                        distCoeffs1=distortion_coeffs, distCoeffs2=distortion_coeffs,
                                                                        method=cv2.RANSAC, threshold=ransac_threshold)
        except cv2.error:
            num_inliers = 0

        # Calculate error
        if num_inliers > 0:
            est_rot = R.from_matrix(est_R)
            rot_error = est_rot * gt_rot.inv()
            error_angle_deg = np.linalg.norm(rot_error.as_rotvec(degrees=True))

        else:  # Recovering pose failed
            error_angle_deg = 180  # max error

        inlier_ratio = num_inliers / max(len(matched_kpts), 1)
        results["r_error"].append(error_angle_deg)
        results["inlier_ratio"].append(inlier_ratio)  # prevent devision by zero
        results["gt_rot"].append(abs_gt_rot_deg)
        results["dt"].append(pair_ts[1] - pair_ts[0])

        if vis_records is not None and len(vis_records) < vis_max_pairs and "ts_pair" in pair:
            if num_inliers > 0:
                inlier_mask = ransac_mask.astype(bool).reshape(-1)
            else:
                inlier_mask = np.zeros((len(matched_kpts),), dtype=bool)
            vis_records.append({
                "sequence": sequence_name,
                "t_pair": np.asarray(pair_ts, dtype=np.float64),
                "ts0": pair["ts_pair"][0].astype(np.uint8),
                "ts1": pair["ts_pair"][1].astype(np.uint8),
                "mkpts0": matched_kpts[:, 0].astype(np.float32),
                "mkpts1": matched_kpts[:, 1].astype(np.float32),
                "epi_errs": epi_errs.astype(np.float32),
                "inliers": inlier_mask.astype(np.uint8),
                "r_error": float(error_angle_deg),
                "inlier_ratio": float(inlier_ratio),
            })

        if args.visualize:
            raise NotImplementedError("visualization is disabled due to idx problem")
            #  print("Groundtruth rotvec:", gt_rot.as_rotvec(degrees=True))
            #  if num_inliers > 0:
                #  print("Estimated rotvec:", est_rot.as_rotvec(degrees=True))
                #  print("Inlier ratio:", num_inliers / max(len(matched_kpts), 1))
                #  print("Error in degrees:", error_angle_deg)
            #  else:
                #  print("Pose estimation failed!")
#
            #  kpts_cv2_0 = [cv2.KeyPoint(float(pair["kpts_pair"][0][i, 1]), float(pair["kpts_pair"][0][i, 0]), 1) for i in range(len(pair["kpts_pair"][0]))]
            #  kpts_cv2_1 = [cv2.KeyPoint(float(pair["kpts_pair"][1][i, 1]), float(pair["kpts_pair"][1][i, 0]), 1) for i in range(len(pair["kpts_pair"][1]))]
#
            #  # BUG: vis is not usable
            #  matched_img = cv2.drawMatches(ts_vis_list[step], kpts_cv2_0, ts_vis_list[matching_step], kpts_cv2_1, matches,
                                        #  None, matchColor=(0, 255, 0), singlePointColor=(0, 0, 255))
#
            #  cv2.imshow(f"SuperEvent matches", matched_img)
            #  cv2.waitKey(0)

    return results

def calculate_auc(results, auc_threshold_list):
    # Create precision-recall curve
    sorted_idxs = np.argsort(results["r_error"])
    results["r_error"] = [0] + np.array(results["r_error"])[sorted_idxs].tolist()
    results["inlier_ratio"] = [0] + np.array(results["inlier_ratio"])[sorted_idxs].tolist()
    results["gt_rot"] = [0] + np.array(results["gt_rot"])[sorted_idxs].tolist()

    # Taken from LoFTR:
    # https://github.com/zju3dv/LoFTR/blob/df7ca80f917334b94cfbe32cc2901e09a80e70a8/src/utils/metrics.py#L148C2-L154C42
    aucs = []
    recall = list(np.linspace(0, 1, len(results["r_error"])))
    for thr in auc_threshold_list:
        last_index = np.searchsorted(results["r_error"], thr)
        y = recall[:last_index] + [recall[last_index-1]]
        x = results["r_error"][:last_index] + [thr]
        aucs.append(np.trapz(y, x) / thr)
    print(f"AUCs for {auc_threshold_list}: {aucs}.")

    return aucs

def summarize_and_plot_gt_rotation_distribution(gt_rot_deg, plot_path, title, bins=45):
    gt_rot_deg = np.asarray(gt_rot_deg, dtype=np.float64)
    if gt_rot_deg.size == 0:
        print(f"No matched pairs found for '{title}', skipping GT angle statistics and plotting.")
        return

    quantiles = np.percentile(gt_rot_deg, [10, 25, 50, 75, 90])
    print(f"\nGT angle statistics for {title} (deg):")
    print(f"  Count: {gt_rot_deg.size}")
    print(f"  Min/Max: {gt_rot_deg.min():.3f} / {gt_rot_deg.max():.3f}")
    print(f"  Mean/Std: {gt_rot_deg.mean():.3f} / {gt_rot_deg.std():.3f}")
    print(
        f"  P10/P25/P50/P75/P90: {quantiles[0]:.3f} / {quantiles[1]:.3f} / {quantiles[2]:.3f} / "
        f"{quantiles[3]:.3f} / {quantiles[4]:.3f}"
    )

    difficulty_ranges = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 45), (45, np.inf)]
    for left, right in difficulty_ranges:
        if np.isinf(right):
            count = np.count_nonzero(gt_rot_deg >= left)
            label = f">={left} deg"
        else:
            count = np.count_nonzero((gt_rot_deg >= left) & (gt_rot_deg < right))
            label = f"[{left}, {right}) deg"
        print(f"  {label}: {count} ({count / gt_rot_deg.size * 100:.2f}%)")

    plt.figure(figsize=(10, 5))
    plt.hist(gt_rot_deg, bins=bins, color="#2A9D8F", edgecolor="black", alpha=0.85)
    plt.axvline(gt_rot_deg.mean(), color="#E76F51", linestyle="--", linewidth=2, label=f"Mean: {gt_rot_deg.mean():.2f}")
    plt.axvline(np.median(gt_rot_deg), color="#264653", linestyle="-.", linewidth=2, label=f"Median: {np.median(gt_rot_deg):.2f}")
    plt.xlabel("Ground-truth relative rotation angle (deg)")
    plt.ylabel("Number of matched pairs")
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved GT angle distribution plot to {plot_path}")


if __name__ == "__main__":
    # Fix seed for reproducibility
    fix_seed()

    # Parse args
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_path", help="Root directory of dataset")
    parser.add_argument("scene_data_dir", help="Root directory of scene data npy")
    parser.add_argument("tartan_base_dir", help="Root directory of tartanair dataset, for timestamp.npz")
    parser.add_argument("raw_bag_dir", help="Root directory of raw bag dir, for inital timestamp")
    parser.add_argument("--dump_path", default=None, help="LoFTR dump_paht")
    parser.add_argument("--dataset_name", default="", help="Dataset used for evaluation. Supported datasets are Event Camera Dataset ('ecd'), Event-aided Direct Sparse Odometry ('eds'), and NIU tartan-format data ('niu').")
    parser.add_argument("--sequence_names", nargs="*", default=[], help="Names of evaluation sequences")
    parser.add_argument("--config", default="config/super_event.yaml", help="Parameter configuration.")
    parser.add_argument("--calib_path", default="", help="Camera calibration path. If empty, auto-detect from dataset/tartan roots.")
    parser.add_argument("--model", default="", help="Model weights to be evaluated. If not specified, the most recent weights in saved_models/ are used.")
    parser.add_argument("--model_delta_t", nargs="*", default=[0.001, 0.003, 0.01, 0.03, 0.1], type=float, help="Time delta of time surfaces")
    parser.add_argument("--max_eval_delta_t", nargs="*", default=2.0, type=float, help="List of durations between testing the repeatability")
    parser.add_argument("--auc_thresholds",  nargs="*", default=[5.0, 10.0, 20.0], type=float, help="Thresholds for AUC evaluation.")
    parser.add_argument('--visualize', default=False, action=argparse.BooleanOptionalAction, help="Visualize matches, only for debugging")
    parser.add_argument("--kpts_dir", default="", help="Directory where keypoints are loaded from. If not specified (default), SuperEvent will predict the keypoints.")
    parser.add_argument("--num_kpts_per_step", default=-1, help="Number of keypoints tracked in parallel. Only used when 'kpts_dir' is specified. -1 to infer (default).")
    parser.add_argument('--compile', default=False, action=argparse.BooleanOptionalAction, help="torch.compile model before inference.")
    parser.add_argument("--vis_dump_path", default="", help="Optional .npz path to dump visualization records (model inference mode only).")
    parser.add_argument("--vis_max_pairs", default=200, type=int, help="Max number of pairs saved to vis_dump_path.")
    args = parser.parse_args()

    if not args.dataset_name:
        args.dataset_name = os.path.basename(os.path.normpath(args.dataset_path))
        print(f"Evaluating on dataset {args.dataset_name}.")

    supported_datasets = ["ecd", "eds", "niu"]
    assert args.dataset_name in supported_datasets, f"Datset {args.dataset_name} not supported. Please use one of {supported_datasets}."

    if not args.sequence_names:  # Use default sequences
        if args.dataset_name == "ecd":
            args.sequence_names = ["boxes_6dof", "boxes_rotation", "poster_6dof", "poster_rotation", "shapes_6dof", "shapes_rotation"]
        elif args.dataset_name == "eds":
            args.sequence_names = ["peanuts_dark", "peanuts_light", "rocket_earth_light", "rocket_earth_dark", "ziggy_and_fuzz", "ziggy_and_fuzz_hdr", "peanuts_running", "all_characters"]
        elif args.dataset_name == "niu":
            args.sequence_names = [os.path.splitext(os.path.basename(path))[0]
                                   for path in sorted(glob(os.path.join(args.scene_data_dir, "test", "*.npz")))]
            if not args.sequence_names:
                raise ValueError(f"No .npz scene files found in {os.path.join(args.scene_data_dir, 'test')}")

    if args.dataset_name == "ecd":
        ts_shape = [180, 240]
        pose_file_name = "groundtruth.txt"
        events_file_name = "events.h5"
        image_timestampes_file_name = "images.txt"
        ransac_threshold = 1.0
    elif args.dataset_name in ["eds", "niu"]:
        ts_shape = [480, 640]
        pose_file_name = "stamped_groundtruth.txt"
        events_file_name = "events.h5"
        image_timestampes_file_name = "images_timestamps.txt"
        ransac_threshold = 3.0

    # Time measurement
    total_model_inference_time = 0.
    total_model_inference_iterations = 0
    total_nms_time = 0.
    total_nms_iterations = 0

    if args.kpts_dir:
        experiment_name = "pose_estimation_" + args.dataset_name + "_" + os.path.basename(os.path.normpath(args.kpts_dir)) + "_at_time_" + time.strftime("%Y%m%d-%H%M%S")
    elif args.dump_path is None:
        experiment_name = "pose_estimation_" + args.dataset_name + "_" + os.path.splitext(os.path.basename(args.model))[0] + "_at_time_" + time.strftime("%Y%m%d-%H%M%S")
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        print(f"Using {device} device")

        # Load config
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
            print("Loaded config from", args.config)
        if "backbone" in config:
            # Load backbone config and add
            backbone_config_path = os.path.join(os.path.dirname(args.config), "backbones", config["backbone"] + ".yaml")
            if os.path.exists(backbone_config_path):
                with open(backbone_config_path, "r") as f:
                    backbone_config = yaml.safe_load(f)
                    print("Loaded backbone config from", backbone_config_path)
                config = config | backbone_config
                config["backbone_config"]["input_channels"] = config["input_channels"]
            else:
                print("No additional config file found for backbone", config["backbone"])

        # Calculate required shape for model inference
        max_factor_required = config["grid_size"]
        if "backbone_config" in config:
            max_factor_required = 2 ** (len(config["backbone_config"]["num_blocks"]) - 1) * \
                                    config["backbone_config"]["stem"]["patch_size"] * \
                                    np.max(config["backbone_config"]["stage"]["attention"]["partition_size"])
        crop = np.array(ts_shape) % max_factor_required
        crop_mask = torch.ones(ts_shape, dtype=bool)
        crop_mask[:math.ceil(crop[0] / 2)] = False
        crop_mask[:, :math.ceil(crop[1] / 2)] = False
        if crop[0] > 1:
            crop_mask[-math.floor(crop[0] / 2):] = False
        if crop[1] > 1:
            crop_mask[:, -math.floor(crop[1] / 2):] = False
        cropped_shape = [ts_shape[0] - crop[0], ts_shape[1]- crop[1]]

        # Load model
        if args.model == "":
            # Use most recent model in saved_models
            list_of_files = glob("saved_models/*.pth")
            args.model = max(list_of_files, key=os.path.getctime)

        if config["pixel_wise_predictions"]:
            model = SuperEventFullRes(config, tracing=args.compile)
        else:
            model = SuperEvent(config, tracing=args.compile)
        model.load_state_dict(torch.load(args.model))
        model.to(device)
        model.eval()
        print("Loaded model weights from", args.model)

        if args.compile:
            model = torch.compile(model.to(torch.float16), backend="inductor", mode="max-autotune")
            print("Compiled model")
    else:
        experiment_name = "pose_estimation_" + args.dataset_name + "_dump_eval_at_time_" + time.strftime("%Y%m%d-%H%M%S")
        print(f"Using dump predictions from {args.dump_path}")

    calib_path = _resolve_calibration_path(args.dataset_path, args.tartan_base_dir, args.calib_path)
    camera_matrix, distortion_coeffs = _load_calibration(calib_path)

    results = {"r_error": [], "inlier_ratio": [], "gt_rot": [], "dt": []}
    sequence_gt_rot = {}
    vis_records = [] if args.vis_dump_path else None
    deg_intervals = np.array(range(0, 45, 1)) + 1
    for sequence in args.sequence_names:
        # Load sequence data
        sequence_path = os.path.join(args.dataset_path, sequence)
        if args.dataset_name == "niu":
            poses, timestamp_pairs = _load_niu(sequence, args.scene_data_dir, args.tartan_base_dir, args.raw_bag_dir)
            init_timestamp = 0.0
        else:
            poses = np.genfromtxt(os.path.join(sequence_path, pose_file_name))
            poses = _interpolate_pose(poses)
            timestamp_pairs, init_timestamp = _load_tartan(sequence, args.scene_data_dir, args.tartan_base_dir, args.raw_bag_dir)
        print(f"Loaded poses for sequence {sequence}.")

        if args.kpts_dir:
            if args.dataset_name == "eds":
                event_t = h5py.File(os.path.join(sequence_path, events_file_name), 'r')["t"]
                first_event_time = event_t[0] * 1e-6
                last_event_time = event_t[-1] * 1e-6 - first_event_time
                poses[:, 0] -= first_event_time
            else:
                # Avoid loading .txt, none of the approaches failed for this dataset
                last_event_time = np.inf

            baseline_name = os.path.basename(os.path.normpath(args.kpts_dir))
            if baseline_name == "RATE":
                distortion_coeffs = np.zeros(4)  # Haste (tracker in RATE) performs undistortion
                keypoints_path = os.path.join(args.kpts_dir, "tracks_" + sequence + ".txt")
                kpts = np.genfromtxt(keypoints_path)
            elif baseline_name == "LLAK":
                keypoints_path = os.path.join(args.kpts_dir, "tracks_" + sequence + ".csv")
                kpts = np.genfromtxt(keypoints_path, delimiter=',', skip_header=1)

                # Match format of RATE (id, t, x, y)
                kpts = np.vstack([kpts[:, 3], kpts[:, 2], kpts[:, 0], kpts[:, 1]]).T
                kpts[:, 1] *= 1e-6
            print(f"Loaded tracks of {np.max(kpts[:, 0])} keypoints from {keypoints_path}.")

            start_time = max(poses[0, 0], kpts[np.argmax(kpts[:, 0] >= args.num_kpts_per_step), 1])
            end_time = min(poses[-1, 0], last_event_time)
            if args.num_kpts_per_step < 0:
                # Infer predicted keypoints per time step
                pose_frequency = (poses[-1, 0] - poses[0, 0]) / len(poses)
                num_kpts_per_step = max(math.ceil(len(kpts) / (end_time - start_time) * pose_frequency), ts_shape[0] // 10)
                print(f"Assuming the latest {num_kpts_per_step} keypoint tracks to be active.")

            pred_list = process_tracked_keypoints(kpts, num_kpts_per_step, poses, start_time, end_time, max_eval_delta_t=args.max_eval_delta_t)

            if args.visualize:
                ts_vis_list = len(pred_list) * [np.zeros(ts_shape, dtype=np.uint8)]
        else:
            # Get keypoints with
            if args.dump_path is None:
                if args.dataset_name == "ecd":
                    #  events = read_csv(os.path.join(sequence_path, events_file_name), header='infer', delimiter=" ", usecols=range(4)).to_numpy()
                    #  start_time = poses[np.argmax(poses[:, 0] > events[0, 0].item() + np.max(args.model_delta_t)), 0]
                    #  end_time = min(events[-1, 0].item(), poses[-1, 0])
                    events = h5py.File(os.path.join(sequence_path, events_file_name), 'r')
                    start_time = poses[np.argmax(poses[:, 0] > events['t'][0] + np.max(args.model_delta_t)), 0]
                    end_time = min(events['t'][-1], poses[-1, 0])

                    if abs(timestamp_pairs[0, 0] - start_time) > abs(timestamp_pairs[0, 0] - init_timestamp - start_time):
                        timestamp_pairs -= init_timestamp
                elif args.dataset_name in ["eds", "niu"]:
                    events = h5py.File(os.path.join(sequence_path, events_file_name), 'r')
                    os.path.join(os.path.join(sequence_path, events_file_name))
                    start_time = poses[np.argmax(poses[:, 0] > events['t'][0] * 1e-6 + np.max(args.model_delta_t)), 0]
                    end_time = min(events['t'][-1] * 1e-6, poses[-1, 0])
                print(f"Loaded events for sequence {sequence}.")
                pred_list, ts_vis_list, model_inference_time, model_inference_iterations, nms_time, nms_iterations = \
                    predict_keypoints(args, config, ts_shape, model, events, timestamp_pairs, start_time, end_time,
                                      cropped_shape=cropped_shape, compiled=args.compile)
            else:
                pred_list = _load_dump(args.dump_path, args.tartan_base_dir, sequence)
                model_inference_time, model_inference_iterations, nms_time, nms_iterations = 0, 0, 0, 0

            total_model_inference_time += model_inference_time
            total_model_inference_iterations += model_inference_iterations
            total_nms_time += nms_time
            total_nms_iterations += nms_iterations

        # Evaluate predictions
        sequence_results = calculate_pose_estimation_error(
            pred_list,
            poses,
            deg_intervals,
            args.max_eval_delta_t,
            ransac_threshold=ransac_threshold,
            vis_records=vis_records,
            vis_max_pairs=args.vis_max_pairs,
            sequence_name=sequence,
        )
        sequence_gt_rot[sequence] = sequence_results["gt_rot"].copy()

        for key in results.keys():
            results[key].extend(sequence_results[key])

    results_dir = os.path.join("evaluation_results", experiment_name)
    os.makedirs(results_dir, exist_ok=True)
    print(f"Saving evaluation artifacts to {results_dir}")

    for sequence in args.sequence_names:
        plot_path = os.path.join(results_dir, f"gt_angle_distribution_{sequence}.png")
        summarize_and_plot_gt_rotation_distribution(
            sequence_gt_rot.get(sequence, []),
            plot_path=plot_path,
            title=f"GT angle distribution - {sequence}",
        )

    overall_plot_path = os.path.join(results_dir, "gt_angle_distribution_all_sequences.png")
    summarize_and_plot_gt_rotation_distribution(
        results["gt_rot"],
        plot_path=overall_plot_path,
        title=f"GT angle distribution - {args.dataset_name} (all sequences)",
    )

    # Calculate auc
    aucs = calculate_auc(results, args.auc_thresholds)

    improved_ratio = np.count_nonzero(np.array(results["r_error"]) < np.array(results["gt_rot"])) / len(results["gt_rot"])
    avg_model_time = total_model_inference_time / total_model_inference_iterations if total_model_inference_iterations > 0 else np.nan
    avg_nms_time = total_nms_time / total_nms_iterations if total_nms_iterations > 0 else np.nan
    print(f"Ratio of improved poses: {improved_ratio}")
    print(f"Average inlier ratio: {np.mean(results['inlier_ratio'])}")
    print(f"Average inference time of model: {avg_model_time}")
    print(f"Average runtime time of NMS: {avg_nms_time}")
    if args.vis_dump_path:
        vis_dump_dir = os.path.dirname(args.vis_dump_path)
        if vis_dump_dir:
            os.makedirs(vis_dump_dir, exist_ok=True)
        np.savez_compressed(args.vis_dump_path, records=np.array(vis_records, dtype=object))
        print(f"Saved visualization records to: {args.vis_dump_path} ({len(vis_records)} pairs)")
