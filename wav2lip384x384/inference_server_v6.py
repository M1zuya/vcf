#  根据自己需要调整 pads 和羽化 feather  的参数
from os import listdir, path
import os

# The service already parallelizes frame post-processing explicitly.  Letting
# OpenCV/BLAS create another large worker pool inside every executor task causes
# latency spikes from nested parallelism, even when aggregate CPU usage is low.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
import numpy as np
import scipy, cv2, os, sys, argparse
import audio
import requests
import subprocess, random, string, urllib
from tqdm import tqdm
from glob import glob
import torch, face_detection
from models import Wav2Lip
import platform
from datetime import datetime
import random
import time
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import base64
from fastapi.responses import StreamingResponse
from pathlib import Path
import json
from collections import deque
import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy, threading

cv2.setNumThreads(int(os.environ.get('VCF_OPENCV_THREADS', '1')))
torch.set_num_threads(int(os.environ.get('VCF_TORCH_CPU_THREADS', '4')))
torch.set_num_interop_threads(1)

WAV2LIP_ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description='Inference code to lip-sync videos in the wild using Wav2Lip models')

# parser.add_argument('--checkpoint_path', type=str, 
#                     help='Name of saved checkpoint to load weights from', required=True)

parser.add_argument('--checkpoint_path', type=str, 
                    help='Name of saved checkpoint to load weights from', required=False, default=str(WAV2LIP_ROOT / 'checkpoints' / 'checkpoint_step000760000.pth'))

# parser.add_argument('--checkpoint_path', type=str, 
#                     help='Name of saved checkpoint to load weights from', required=False, default='/home/zhouxishi/project/vcf/wav2lip384x384/color_checkpoints/checkpoint_step001810000.pth')

parser.add_argument('--face', type=str, 
                    help='Filepath of video/image that contains faces to use', required=False, default='')

parser.add_argument('--audio', type=str, 
                    help='Filepath of video/audio file to use as raw audio source', required=False)

parser.add_argument('--outfile', type=str, help='Video path to save result. See default for an e.g.', 
                                default='results/result_voice.mp4')

parser.add_argument('--static', type=bool, 
                    help='If True, then use only first video frame for inference', default=False)
parser.add_argument('--fps', type=float, help='Can be specified only if input is a static image (default: 25)', 
                    default=25., required=False)

parser.add_argument('--pads', nargs='+', type=int, default=[0, 5, 0, 0], 
                    help='Padding (top, bottom, left, right). Please adjust to include chin at least')

parser.add_argument('--cpads', nargs='+', type=int, default=[0, 0, 17, 15], 
                    help='重绘时的内容范围Padding (top, bottom, left, right). Please adjust to include chin at least')

parser.add_argument('--feather', type=int, default=int(os.environ.get('VCF_FEATHER', '8')),
                    help='羽化范围')

parser.add_argument('--face_det_batch_size', type=int, 
                    help='Batch size for face detection default=4', default=8)
parser.add_argument('--wav2lip_batch_size', type=int, help='Batch size for Wav2Lip model(s) default=12', default=12)

parser.add_argument('--resize_factor', default=float(os.environ.get('VCF_RESIZE_FACTOR', '2')), type=float,
            help='Reduce the resolution by this factor. Sometimes, best results are obtained at 480p or 720p default 1')

parser.add_argument('--crop', nargs='+', type=int, default=[0, -1, 0, -1], 
                    help='Crop video to a smaller region (top, bottom, left, right). Applied after resize_factor and rotate arg. '
                         'Useful if multiple face present. -1 implies the value will be auto-inferred based on height, width')

parser.add_argument('--box', nargs='+', type=int, default=[-1, -1, -1, -1], 
                    help='Specify a constant bounding box for the face. Use only as a last resort if the face is not detected.'
                         'Also, might work only if the face is not moving around much. Syntax: (top, bottom, left, right).')

parser.add_argument('--rotate', default=False, action='store_true',
                    help='Sometimes videos taken from a phone can be flipped 90deg. If true, will flip video right by 90deg.'
                         'Use if you get a flipped result, despite feeding a normal looking video')

parser.add_argument('--nosmooth', default=False, action='store_true',
                    help='Prevent smoothing face detections over a short temporal window')

# The original full-face compositor preserves identity details such as beard
# texture.  The experimental mouth-only ROI remains available for comparison,
# but is no longer the default because its boundary is visible on HD footage.
parser.add_argument('--legacy_full_face', dest='legacy_full_face', default=True,
                    action='store_true', help='Use the original v6 full-face compositing path')
parser.add_argument('--mouth_roi', dest='legacy_full_face', action='store_false',
                    help='Use the experimental mouth-only ROI compositor')
parser.add_argument('--mouth_top', type=float, default=0.56,
                    help='Top of mouth blend ellipse relative to detected face height')
parser.add_argument('--mouth_bottom', type=float, default=0.86,
                    help='Bottom of mouth blend ellipse relative to detected face height')
parser.add_argument('--mouth_width', type=float, default=0.64,
                    help='Width of mouth blend ellipse relative to detected face width')
parser.add_argument('--mouth_feather', type=float, default=0.18,
                    help='Normalized feather width of mouth blend ellipse')
parser.add_argument('--temporal_strength', type=float, default=float(os.environ.get('VCF_TEMPORAL_STRENGTH', '0.0')),
                    help='Causal mouth texture stabilization strength (0~0.95)')
parser.add_argument('--teeth_sharpen', type=float, default=float(os.environ.get('VCF_TEETH_SHARPEN', '0.0')),
                    help='Local teeth candidate sharpening strength (0~1.5)')

args = parser.parse_args()
args.img_size = 384
JPEG_QUALITY = int(np.clip(int(os.environ.get('VCF_JPEG_QUALITY', '68')), 60, 95))
POSTPROCESS_WORKERS = int(np.clip(int(os.environ.get('VCF_POSTPROCESS_WORKERS', '3')), 1, 8))
ENABLE_IDLE_MOUTH_STABILIZE = os.environ.get('VCF_IDLE_MOUTH_STABILIZE', '0').lower() in {'1', 'true', 'yes', 'on'}


last_tts_id = -1

index = 0

frames = []
last_index = 0
inversed = False

face_crop_data_dict = {}
model = None
full_frames = None
fps = None
out = None
pre_face_det_results = []

# 待机动作（静音时使用）
inference_videos = []

# 说话动作（有声音时使用）
inference_videos_say = []

# 推理可选视频列表，会预处理列表中的所有视频，并在推理时随机选择一个

_wav2lip_dir = os.path.dirname(os.path.abspath(__file__))


def _resolve_reference_videos(directory, override_env):
    """Resolve one explicit clip or the complete reference-video pool.

    Pool mode deliberately scans only the folder itself: backups and temporary
    render outputs in subfolders must never be selected for live inference.
    """
    override = os.environ.get(override_env)
    # Live deployment normally uses the two reference folders.  Keep the
    # single-file override available, but make it an explicit opt-out rather
    # than silently starting with no clips when no environment is configured.
    if os.environ.get('VCF_REFERENCE_VIDEO_POOL', '1') == '1':
        videos = [
            os.path.join(directory, name)
            for name in sorted(os.listdir(directory))
            if name.lower().endswith('.mp4')
            and os.path.isfile(os.path.join(directory, name))
        ] if os.path.isdir(directory) else []
        print(f"Reference pool {directory}: {len(videos)} video(s)")
        return videos
    return [override] if override and os.path.exists(override) else []


inference_videos = _resolve_reference_videos(
    os.path.join(_wav2lip_dir, 'reference videos'),
    'VCF_SILENT_VIDEO_PATH',
)
inference_videos_say = _resolve_reference_videos(
    os.path.join(_wav2lip_dir, 'reference videos talk'),
    'VCF_TALK_VIDEO_PATH',
)



num_of_videos = len(inference_videos)
all_full_frames = []
all_pre_face_det_results = []

video_frames_queue = deque()
face_data_queue = deque()
video_queue_mode = None  # 0: idle/silent footage, 1: talking footage
max_queue_len = 5  # 最大队列长度（视频序列数量）
all_video_sequences = []  # 存储所有视频的完整序列（用于快速添加）

# 存储所有视频序列
all_silent_sequences = []   # 静音序列
all_talking_sequences = []  # 说话序列
# Diagnostic-only labels.  The frame/FIFO path remains unchanged; these let
# us correlate a recorded visible pause with the exact reference MP4 selected
# by the live random pool.
silent_sequence_names = []
talking_sequence_names = []

# Persist a normalized-face EMA across 200 ms silent requests. This stabilizes
# only the mouth/moustache region while the original body/head frames keep moving.
silent_prediction_states = {0: None, 1: None}
silent_mouth_mask = None
silent_composed_mouth_state = None

# V4 蒙版按尺寸/参数缓存；时序帧状态则由每个 main_generator 请求独立持有。
_ellipse_mask_cache = {}


def randName(n=5):
    return "".join(random.sample("zyxwvutsrqponmlkjihgfedcba", n))

if os.path.isfile(args.face) and args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
    args.static = True

def get_smoothened_boxes(boxes, T):
    for i in range(len(boxes)):
        if i + T > len(boxes):
            window = boxes[len(boxes) - T:]
        else:
            window = boxes[i : i + T]
        boxes[i] = np.mean(window, axis=0)
    return boxes

def face_detect(images):
    detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D, 
                                            flip_input=False, device=device)

    batch_size = args.face_det_batch_size
    
    while 1:
        predictions = []
        try:
            for i in tqdm(range(0, len(images), batch_size)):
                predictions.extend(detector.get_detections_for_batch(np.array(images[i:i + batch_size])))
        except RuntimeError:
            if batch_size == 1: 
                raise RuntimeError('Image too big to run face detection on GPU. Please use the --resize_factor argument')
            batch_size //= 2
            print('Recovering from OOM error; New batch size: {}'.format(batch_size))
            continue
        break

    results = []
    pady1, pady2, padx1, padx2 = args.pads
    for rect, image in zip(predictions, images):
        if rect is None:
            cv2.imwrite(str(WAV2LIP_ROOT / 'temp' / 'faulty_frame.jpg'), image)  # 检查未检测到人脸的帧
            raise ValueError('Face not detected! Ensure the video contains a face in all the frames.')

        y1 = max(0, rect[1] - pady1)
        y2 = min(image.shape[0], rect[3] + pady2)
        x1 = max(0, rect[0] - padx1)
        x2 = min(image.shape[1], rect[2] + padx2)
        
        results.append([x1, y1, x2, y2])

    boxes = np.array(results)
    if not args.nosmooth: boxes = get_smoothened_boxes(boxes, T=5)
    # 保存的结果是元组(人脸，人脸位置)，对人脸进行唇形匹配，然后根据位置把唇形匹配后的人脸重绘到原图
    results = [[image[y1: y2, x1:x2], (y1, y2, x1, x2)] for image, (x1, y1, x2, y2) in zip(images, boxes)]

    del detector
    return results 

def datagen(frames, mels, pre_face_det_results=pre_face_det_results):
    img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    for i, m in enumerate(mels):
        idx = 0 if args.static else i % len(frames)
        frame_to_save = frames[idx].copy()
        if i >= len(pre_face_det_results):
            print(len(pre_face_det_results))
            break
        face, coords = pre_face_det_results[idx].copy()

        face = cv2.resize(face, (args.img_size, args.img_size))
            
        img_batch.append(face)
        mel_batch.append(m)
        frame_batch.append(frame_to_save)
        coords_batch.append(coords)

        if len(img_batch) >= args.wav2lip_batch_size:
            img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

            img_masked = img_batch.copy()
            img_masked[:, args.img_size//2:] = 0

            img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
            mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

            yield img_batch, mel_batch, frame_batch, coords_batch
            img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    if len(img_batch) > 0:
        img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

        img_masked = img_batch.copy()
        img_masked[:, args.img_size//2:] = 0

        img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
        mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

        yield img_batch, mel_batch, frame_batch, coords_batch

mel_step_size = 16
device = os.environ.get("WAV2LIP_DEVICE", "cuda:6" if torch.cuda.is_available() else "cpu")
print(
    "Using {} for inference. CUDA_VISIBLE_DEVICES={}".format(
        device, os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    )
)

def _load(checkpoint_path):
    if str(device).startswith('cuda'):
        checkpoint = torch.load(checkpoint_path, weights_only=True)
    else:
        checkpoint = torch.load(checkpoint_path,
                                map_location=lambda storage, loc: storage)
    return checkpoint

def load_model(path):
    model = Wav2Lip()
    print("Load checkpoint from: {}".format(path))
    checkpoint = _load(path)
    s = checkpoint["state_dict"]
    new_s = {}
    for k, v in s.items():
        new_s[k.replace('module.', '')] = v
    model.load_state_dict(new_s)

    model = model.to(device)
    return model.eval()


# Wav2Lip maps the audio timeline to 25 displayed frames per second.  Reference
# footage must be sampled on the same timeline, otherwise a 30fps clip plays
# 20% slow while a 24fps clip plays fast when both are consumed one frame at a
# time by the shared source FIFO.
OUTPUT_FPS = 25.0


def _probe_video_timing(video_path):
    """Return decoded-frame timestamps and container duration from ffprobe."""
    command = [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries',
        'stream=duration,avg_frame_rate,nb_frames:frame=best_effort_timestamp_time',
        '-of', 'json', video_path,
    ]
    try:
        probe = json.loads(subprocess.check_output(command, text=True))
        stream = (probe.get('streams') or [{}])[0]
        timestamps = []
        for item in probe.get('frames') or []:
            value = item.get('best_effort_timestamp_time')
            if value not in (None, 'N/A'):
                timestamps.append(float(value))
        if timestamps:
            origin = timestamps[0]
            timestamps = [max(0.0, value - origin) for value in timestamps]
        duration_value = stream.get('duration')
        duration = float(duration_value) if duration_value not in (None, 'N/A') else 0.0
        rate_text = stream.get('avg_frame_rate', '0/1')
        numerator, denominator = rate_text.split('/')
        average_fps = float(numerator) / float(denominator) if float(denominator) else 0.0
        return timestamps, duration, average_fps
    except Exception as exc:
        print(f'ffprobe timing fallback for {video_path}: {exc}')
        return [], 0.0, 0.0


def init(face_path):
    args.face = face_path
    if not os.path.isfile(args.face):
        raise ValueError('--face argument must be a valid path to video/image file')

    elif args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
        full_frames = [cv2.imread(args.face)]
        fps = args.fps

    else:
        video_stream = cv2.VideoCapture(args.face)
        declared_fps = video_stream.get(cv2.CAP_PROP_FPS)
        timestamps, stream_duration, average_fps = _probe_video_timing(args.face)
        print(f'video declared fps={declared_fps}, average fps={average_fps:.3f}, duration={stream_duration:.3f}s')

        print('Reading video frames...')

        full_frames = []
        while 1:
            still_reading, frame = video_stream.read()
            if not still_reading:
                video_stream.release()
                break

            if args.resize_factor > 1:
                target_width = max(1, int(round(frame.shape[1] / args.resize_factor)))
                target_height = max(1, int(round(frame.shape[0] / args.resize_factor)))
                frame = cv2.resize(
                    frame,
                    (target_width, target_height),
                    interpolation=cv2.INTER_AREA,
                )

            if args.rotate:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            y1, y2, x1, x2 = args.crop
            if x2 == -1: x2 = frame.shape[1]
            if y2 == -1: y2 = frame.shape[0]

            frame = frame[y1:y2, x1:x2]

            full_frames.append(frame)

        source_frame_count = len(full_frames)
        if source_frame_count == 0:
            raise ValueError(f'No video frames decoded from {args.face}')

        # Preserve each MP4's real PTS duration while making the reference-frame
        # FIFO match Wav2Lip's fixed 25fps audio timeline.  This is essential in
        # pool mode: source clips include 30fps material and 60fps-container
        # clips whose actual PTS cadence is about 24fps.
        if len(timestamps) != source_frame_count:
            fallback_fps = average_fps or declared_fps or OUTPUT_FPS
            timestamps = [index / fallback_fps for index in range(source_frame_count)]
        if stream_duration <= 0:
            fallback_fps = average_fps or declared_fps or OUTPUT_FPS
            stream_duration = timestamps[-1] + 1.0 / fallback_fps

        source_times = np.asarray(timestamps, dtype=np.float64)
        target_count = max(1, int(round(stream_duration * OUTPUT_FPS)))
        target_times = np.arange(target_count, dtype=np.float64) / OUTPUT_FPS
        right = np.searchsorted(source_times, target_times, side='left')
        previous = np.clip(right - 1, 0, source_frame_count - 1)
        following = np.clip(right, 0, source_frame_count - 1)
        choose_following = (
            np.abs(source_times[following] - target_times) <
            np.abs(target_times - source_times[previous])
        )
        source_indices = np.where(choose_following, following, previous)
        full_frames = [full_frames[int(index)] for index in source_indices]

        fps = OUTPUT_FPS
        reverse_frames = full_frames[::-1]  # ????
        # ????????????
        full_frames = full_frames + reverse_frames
        print(
            f'Resampled reference timeline: {source_frame_count} source -> '
            f'{target_count} forward at {fps:.1f}fps; '
            f'declared={declared_fps:.3f}, actual={average_fps:.3f}, '
            f'duration={stream_duration:.3f}s'
        )

    print('start face detect')
    if args.box[0] == -1:
        if not args.static:
            pre_face_det_results = face_detect(full_frames.copy())  # BGR2RGB for CNN face detection
        else:
            pre_face_det_results = face_detect([frames[0]])
    else:
        print('Using the specified bounding box instead of face detection...')
        y1, y2, x1, x2 = args.box
        pre_face_det_results = [[f[y1: y2, x1:x2], (y1, y2, x1, x2)] for f in frames]

    print("Number of frames available for inference: "+str(len(full_frames)))

    return full_frames, fps, pre_face_det_results


def add_video_sequence_to_queue(sentence_id=0):
    """随机选择一个视频序列添加到队列"""
    global video_frames_queue, face_data_queue
    
    # 清理队列（如果超过最大长度）
    while len(video_frames_queue) >= max_queue_len:
        video_frames_queue.popleft()
        face_data_queue.popleft()

    # 根据音频类型选择视频序列
    if sentence_id == 0:
        # 静音时使用待机动作序列
        if not all_silent_sequences:
            print("Warning: No silent sequences available!")
            return
        idx = random.randint(0, len(all_silent_sequences) - 1)
        full_frames_seq, face_data_seq = all_silent_sequences[idx]
        source_name = silent_sequence_names[idx]
    else:
        # 有声音时使用说话动作序列
        if not all_talking_sequences:
            print("Warning: No talking sequences available! Using silent sequences instead.")
            if not all_silent_sequences:
                return
            idx = random.randint(0, len(all_silent_sequences) - 1)
            full_frames_seq, face_data_seq = all_silent_sequences[idx]
            source_name = silent_sequence_names[idx]
        else:
            idx = random.randint(0, len(all_talking_sequences) - 1)
            full_frames_seq, face_data_seq = all_talking_sequences[idx]
            source_name = talking_sequence_names[idx]
        
    # 添加到队列
    # Copy only the sequence containers here.  Deep-copying a complete 960p
    # clip (and every precomputed face crop) blocks the first talking request
    # for several seconds.  Individual output frames are copied when consumed,
    # so the cached reference footage remains immutable.
    video_frames_queue.append(list(full_frames_seq))
    face_data_queue.append(list(face_data_seq))
    print(
        f"[reference_selected] mode={'idle' if sentence_id == 0 else 'talk'} "
        f"index={idx} file={source_name} frames={len(full_frames_seq)}",
        flush=True,
    )


def get_frames_from_queue(num_frames, sentence_id):
    """Old vcf frame queue behavior: consume the current sequence directly."""
    global video_frames_queue, face_data_queue

    collected_frames = []
    collected_face_data = []
    remaining = num_frames

    while remaining > 0:
        if not video_frames_queue:
            add_video_sequence_to_queue(sentence_id)

        current_frames = video_frames_queue[0]
        current_face_data = face_data_queue[0]

        if len(current_frames) <= remaining:
            collected_frames.extend(frame.copy() for frame in current_frames)
            collected_face_data.extend(current_face_data)
            remaining -= len(current_frames)
            video_frames_queue.popleft()
            face_data_queue.popleft()
        else:
            collected_frames.extend(frame.copy() for frame in current_frames[:remaining])
            collected_face_data.extend(current_face_data[:remaining])
            video_frames_queue[0] = current_frames[remaining:]
            face_data_queue[0] = current_face_data[remaining:]
            remaining = 0

    return collected_frames, collected_face_data

# ============================================================
# V4: 高清原帧保底 + 嘴部 ROI 时序稳定/牙齿增强
# ============================================================
def _soft_ellipse_mask(h, w, top, bottom, width, feather):
    cache_key = (
        int(h), int(w), round(float(top), 4), round(float(bottom), 4),
        round(float(width), 4), round(float(feather), 4),
    )
    cached = _ellipse_mask_cache.get(cache_key)
    if cached is not None:
        return cached

    top = float(np.clip(top, 0.0, 0.95))
    bottom = float(np.clip(bottom, top + 0.02, 1.0))
    width = float(np.clip(width, 0.1, 1.0))
    feather = float(np.clip(feather, 0.02, 0.48))
    cy = (top + bottom) * 0.5 * h
    ry = max((bottom - top) * 0.5 * h, 1.0)
    cx = 0.5 * w
    rx = max(width * 0.5 * w, 1.0)
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    mask = np.clip((1.0 - radius) / feather, 0.0, 1.0).astype(np.float32)
    _ellipse_mask_cache[cache_key] = mask
    return mask


def _color_match_boundary(generated, original, alpha):
    """利用羽化环温和对齐颜色，避免嘴部内容影响颜色统计。"""
    ring = (alpha > 0.08) & (alpha < 0.55)
    if np.count_nonzero(ring) < 32:
        return generated
    gen = generated.astype(np.float32)
    ref = original.astype(np.float32)
    delta = np.mean(ref[ring], axis=0) - np.mean(gen[ring], axis=0)
    delta = np.clip(delta, -12.0, 12.0)
    return np.clip(gen + delta.reshape(1, 1, 3), 0, 255)


def _temporal_stabilize_and_enhance(pred_384, temporal_state):
    """仅在嘴部矩形执行运动自适应因果稳定和牙齿候选锐化。"""
    current = np.clip(pred_384, 0, 255).astype(np.float32)
    h, w = current.shape[:2]
    x0 = max(0, int((1.0 - args.mouth_width) * 0.5 * w))
    x1 = min(w, int((1.0 + args.mouth_width) * 0.5 * w))
    y0 = max(0, int(args.mouth_top * h))
    y1 = min(h, int(args.mouth_bottom * h))
    if x1 <= x0 or y1 <= y0:
        return current.astype(np.uint8)

    roi = current[y0:y1, x0:x1].copy()
    mouth_mask = _soft_ellipse_mask(
        h, w, args.mouth_top, args.mouth_bottom,
        args.mouth_width, max(args.mouth_feather, 0.12),
    )[y0:y1, x0:x1]

    previous = temporal_state.get('prev')
    strength = float(np.clip(args.temporal_strength, 0.0, 0.95))
    if previous is not None and previous.shape == roi.shape and strength > 0:
        current_low = cv2.blur(roi, (5, 5))
        previous_low = cv2.blur(previous, (5, 5))
        motion = np.mean(np.abs(current_low - previous_low), axis=2)
        motion = np.clip(motion / 24.0, 0.0, 1.0)
        stable_weight = strength * (1.0 - motion) ** 2 * mouth_mask
        current_high = roi - current_low
        previous_high = previous - previous_low
        roi += (previous_high - current_high) * stable_weight[..., None]
        roi += (previous_low - current_low) * (stable_weight * 0.08)[..., None]

    amount = float(np.clip(args.teeth_sharpen, 0.0, 1.5))
    if amount > 0:
        inner_mouth = _soft_ellipse_mask(h, w, 0.57, 0.80, 0.52, 0.25)[y0:y1, x0:x1]
        max_c = np.max(roi, axis=2)
        min_c = np.min(roi, axis=2)
        saturation = (max_c - min_c) * 255.0 / (max_c + 1.0)
        gray = roi[..., 0] * 0.114 + roi[..., 1] * 0.587 + roi[..., 2] * 0.299
        local_mean = cv2.blur(gray, (15, 15))
        candidate = (
            (saturation < 105.0) &
            (max_c > 105.0) &
            (gray > local_mean + 4.0)
        ).astype(np.float32) * inner_mouth
        candidate = np.clip(cv2.blur(candidate, (3, 3)), 0.0, 1.0)
        blurred = cv2.blur(roi, (3, 3))
        sharpened = np.clip(roi + amount * (roi - blurred), 0, 255)
        roi = sharpened * candidate[..., None] + roi * (1.0 - candidate[..., None])

    roi = np.clip(roi, 0, 255)
    temporal_state['prev'] = roi.copy()
    current[y0:y1, x0:x1] = roi
    return np.clip(current, 0, 255).astype(np.uint8)


def postprocess_hd_mouth_roi(pred_384, frame, coords, temporal_state):
    """保留高清原脸，只融合 Wav2Lip 嘴部运动和稳定后的牙齿细节。"""
    y1, y2, x1, x2 = [int(v) for v in coords]
    frame_h, frame_w = frame.shape[:2]
    y1, y2 = max(0, y1), min(frame_h, y2)
    x1, x2 = max(0, x1), min(frame_w, x2)
    h, w = y2 - y1, x2 - x1
    if h < 8 or w < 8:
        return frame

    original = frame[y1:y2, x1:x2].astype(np.float32)
    pred = _temporal_stabilize_and_enhance(pred_384, temporal_state)
    generated = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LANCZOS4)
    alpha = _soft_ellipse_mask(
        h, w, args.mouth_top, args.mouth_bottom,
        args.mouth_width, args.mouth_feather,
    )

    # The actor's moustache and chin beard surround the moving lips. Wav2Lip's
    # generated face does not reliably reproduce that hair, so a broad blend
    # mask makes the beard disappear while talking and reappear during the idle
    # bypass. Preserve dark, low-saturation source texture outside the true
    # mouth-opening core while still allowing lips/teeth to animate.
    mouth_opening = _soft_ellipse_mask(h, w, 0.66, 0.82, 0.50, 0.16)
    original_gray = (
        original[..., 0] * 0.114
        + original[..., 1] * 0.587
        + original[..., 2] * 0.299
    )
    original_max = np.max(original, axis=2)
    original_min = np.min(original, axis=2)
    original_sat = (original_max - original_min) * 255.0 / (original_max + 1.0)
    dark_hair = np.clip((128.0 - original_gray) / 58.0, 0.0, 1.0)
    low_saturation = np.clip((135.0 - original_sat) / 90.0, 0.0, 1.0)
    beard_protection = (
        alpha * (1.0 - mouth_opening) * dark_hair * low_saturation
    )
    yy, xx = np.ogrid[:h, :w]
    normalized_y = yy.astype(np.float32) / max(h - 1, 1)
    normalized_x = xx.astype(np.float32) / max(w - 1, 1)
    moustache_vertical = np.clip((0.705 - normalized_y) / 0.075, 0.0, 1.0)
    moustache_vertical *= np.clip((normalized_y - 0.535) / 0.055, 0.0, 1.0)
    moustache_horizontal = np.clip(
        (0.38 - np.abs(normalized_x - 0.5)) / 0.10, 0.0, 1.0
    )
    moustache_protection = (
        moustache_vertical * moustache_horizontal * dark_hair * low_saturation
    )
    beard_protection = np.maximum(beard_protection, moustache_protection)
    # Deterministic upper-lip gate: irrespective of color classification, the
    # moustache area is original-only, then transitions smoothly into the
    # generated upper lip/mouth opening.
    upper_lip_motion_gate = np.clip(
        (normalized_y - 0.69) / 0.09, 0.0, 1.0
    )
    alpha = np.clip(
        alpha * upper_lip_motion_gate * (1.0 - 0.98 * beard_protection),
        0.0,
        1.0,
    )
    generated = _color_match_boundary(generated, original, alpha)

    original_blur = cv2.GaussianBlur(original, (0, 0), 1.15)
    original_detail = original - original_blur
    inner = _soft_ellipse_mask(h, w, 0.58, 0.82, 0.52, 0.22)
    detail_weight = alpha * (1.0 - inner) * 0.65
    generated = np.clip(
        generated + original_detail * detail_weight[..., None], 0, 255
    )
    blended = generated * alpha[..., None] + original * (1.0 - alpha[..., None])
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame


def postprocess_legacy_full_face(pred_384, frame, coords):
    """Old vcf full-face compositing path."""
    y1, y2, x1, x2 = [int(v) for v in coords]
    original_face_height = y2 - y1
    original_face_width = x2 - x1

    top_crop, bottom_crop, left_crop, right_crop = args.cpads
    adjusted_face_height = original_face_height - top_crop - bottom_crop
    adjusted_face_width = original_face_width - left_crop - right_crop

    if adjusted_face_height <= 0 or adjusted_face_width <= 0:
        adjusted_face_height = original_face_height
        adjusted_face_width = original_face_width
        top_crop, bottom_crop, left_crop, right_crop = 0, 0, 0, 0

    target_y1 = y1 + top_crop
    target_y2 = target_y1 + adjusted_face_height
    target_x1 = x1 + left_crop
    target_x2 = target_x1 + adjusted_face_width

    p_resized = cv2.resize(pred_384.astype(np.uint8), (original_face_width, original_face_height))
    p_cropped = p_resized[
        top_crop:top_crop + adjusted_face_height,
        left_crop:left_crop + adjusted_face_width,
    ]

    h, w = p_cropped.shape[:2]
    feather = args.feather
    rows = np.arange(h)
    cols = np.arange(w)
    dist_to_top = rows
    dist_to_bottom = h - 1 - rows
    dist_to_left = cols
    dist_to_right = w - 1 - cols
    dist_to_edge = np.minimum(
        np.minimum(dist_to_top[:, None], dist_to_bottom[:, None]),
        np.minimum(dist_to_left[None, :], dist_to_right[None, :]),
    )
    mask = np.where(dist_to_edge < feather, dist_to_edge / max(feather, 1), 1.0)
    mask = mask[..., None]

    original_patch = frame[target_y1:target_y2, target_x1:target_x2].astype(np.float32)
    p_cropped_float = p_cropped.astype(np.float32)
    blended = p_cropped_float * mask + original_patch * (1 - mask)
    frame[target_y1:target_y2, target_x1:target_x2] = blended.astype(np.uint8)
    return frame

def _compose_full_face(item):
    prediction, frame, coords = item
    return postprocess_legacy_full_face(prediction, frame, coords)


def _encode_jpeg_b64(frame):
    ok, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return base64.b64encode(buffer).decode('utf-8')


def _compose_and_encode_full_face(item):
    composed = _compose_full_face(item)
    return _encode_jpeg_b64(composed)


def _stabilize_and_encode_idle_composed(item):
    composed, coords = item
    composed = _stabilize_idle_composed_mouth(composed, coords)
    return _encode_jpeg_b64(composed)


def _stabilize_idle_composed_item(item):
    composed, coords = item
    return _stabilize_idle_composed_mouth(composed, coords)


def _compose_and_encode_idle_full_face(item):
    prediction, frame, coords = item
    composed = postprocess_legacy_full_face(prediction, frame, coords)
    composed = _stabilize_idle_composed_mouth(composed, coords)
    ok, buffer = cv2.imencode('.jpg', composed, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return base64.b64encode(buffer).decode('utf-8')


def _stabilize_idle_composed_mouth(frame, coords):
    global silent_composed_mouth_state
    if not ENABLE_IDLE_MOUTH_STABILIZE:
        silent_composed_mouth_state = None
        return frame
    h, w = frame.shape[:2]
    y1, y2, x1, x2 = [int(v) for v in coords]
    face_h = y2 - y1
    face_w = x2 - x1
    top_crop, bottom_crop, left_crop, right_crop = args.cpads
    adjusted_h = face_h - top_crop - bottom_crop
    adjusted_w = face_w - left_crop - right_crop
    if adjusted_h <= 0 or adjusted_w <= 0:
        adjusted_h = face_h
        adjusted_w = face_w
        top_crop, left_crop = 0, 0

    fx1 = x1 + left_crop
    fy1 = y1 + top_crop
    x1 = fx1 + int(adjusted_w * 0.36)
    x2 = fx1 + int(adjusted_w * 0.64)
    y1 = fy1 + int(adjusted_h * 0.58)
    y2 = fy1 + int(adjusted_h * 0.83)
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        silent_composed_mouth_state = None
        return frame

    patch = frame[y1:y2, x1:x2].astype(np.float32)
    previous = silent_composed_mouth_state
    if previous is None or previous.shape != patch.shape:
        silent_composed_mouth_state = patch.copy()
        return frame

    patch_delta = float(np.mean(np.abs(patch - previous)))
    if patch_delta > 7.5:
        # Large face/prop motion means the tracked mouth region changed too much
        # for temporal locking; release immediately to avoid visible afterimages.
        silent_composed_mouth_state = patch.copy()
        return frame

    ph, pw = patch.shape[:2]
    yy, xx = np.mgrid[0:ph, 0:pw]
    ellipse = ((xx - pw * 0.50) / max(pw * 0.48, 1.0)) ** 2 + (
        (yy - ph * 0.50) / max(ph * 0.45, 1.0)
    ) ** 2
    mask = (np.exp(-2.0 * ellipse) * 0.92).astype(np.float32)[..., None]
    stabilized = patch * (1.0 - mask) + previous * mask
    frame[y1:y2, x1:x2] = np.clip(stabilized, 0, 255).astype(np.uint8)
    silent_composed_mouth_state = stabilized.copy()
    return frame


def stabilize_silent_predictions(predictions, sentence_id):
    global silent_mouth_mask
    mode = 0 if sentence_id == 0 else 1
    if silent_mouth_mask is None:
        yy, xx = np.mgrid[0:args.img_size, 0:args.img_size]
        ellipse = ((xx - 192.0) / 128.0) ** 2 + ((yy - 248.0) / 92.0) ** 2
        mask = (np.exp(-1.8 * ellipse) * 0.82).astype(np.float32)
        mask[yy < 150] = 0.0
        silent_mouth_mask = mask[..., None]

    previous = silent_prediction_states[mode]
    stabilized = []
    # Idle filler still goes through Wav2Lip to preserve moustache/lip texture,
    # but true zero audio should not visibly drive vertical mouth motion.
    # Strongly pin the mouth region to the previous silent prediction after the
    # first frame; sentence-ending silence keeps the gentler transition path.
    discontinuity_limit = 64.0 if sentence_id == 0 else 24.0
    mouth_lock_mask = (
        np.clip(silent_mouth_mask * 1.22, 0.0, 0.98)
        if sentence_id == 0 else silent_mouth_mask
    )
    for current in predictions:
        current = current.astype(np.float32)
        if previous is not None:
            discontinuity = float(np.mean(np.abs(current - previous)))
            if discontinuity < discontinuity_limit:
                current = (
                    current * (1.0 - mouth_lock_mask)
                    + previous * mouth_lock_mask
                )
        stabilized.append(current)
        previous = current
    silent_prediction_states[mode] = previous.copy() if previous is not None else None
    return np.stack(stabilized, axis=0)


# 请求体
class VideoRequest(BaseModel):
    tts_id: int
    audio_url: str


def main_generator(model, audio_path, tts_id, sentence_id):
    global silent_composed_mouth_state
    tt_start = time.time()
    
    if not audio_path.endswith('.wav'):
        temp_audio_path = str(WAV2LIP_ROOT / 'temp' / 'temp.wav')
        command = f'ffmpeg -y -i {audio_path} -strict -2 {temp_audio_path}'
        subprocess.call(command, shell=True)
        audio_path = temp_audio_path

    # 读取音频文件内容
    with open(audio_path, 'rb') as f:
        audio_bytes = f.read()
    audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')

    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav)

    # Detect silence for diagnostics, but keep silent and voiced frames on the
    # same Wav2Lip/compositing path. Mixing untouched source faces with inferred
    # faces makes identity texture (especially the moustache) jump at transitions.
    audio_rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)))) if wav.size else 0.0
    is_silent_audio = sentence_id == 0 or audio_rms < 1e-4
    
    # 如果音频太短导致 mel 时间步不足 mel_step_size（16），
    # 音频编码器的 Conv2d stride 组合需要至少 11 步才能通过所有层，
    # 不足时用 mel 最后一列复制补齐，保证编码器不崩溃。
    if mel.shape[1] < mel_step_size:
        pad_width = mel_step_size - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='edge')
    
    audio_duration = len(wav) / 16000.0
    target_fps = OUTPUT_FPS
    # 计算需要的视频帧数
    num_frames = int(round(audio_duration * target_fps))
    num_frames = max(num_frames, 1)  # 至少1帧
    print(f"音频时长: {audio_duration:.3f}s, 目标帧数: {num_frames}")

    mel_chunks = []
    mel_idx_multiplier = 80.0 / target_fps  # 80是mel步长，和wav2lip的原始参数一致
    for i in range(num_frames):
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + mel_step_size > len(mel[0]):
            mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
        else:
            mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
    
    print(f"生成视频帧数: {len(mel_chunks)}")
    
    # sentence_id=0 selects idle footage. A non-zero silent filler deliberately
    # remains on talking footage while TTS prepares its next voiced chunk.
    full_frames, pre_face_det_results = get_frames_from_queue(num_frames, sentence_id)

    first_chunk = True

    if is_silent_audio:
        print(f"[Silence] Wav2Lip inference for {len(full_frames)} frames (talk_mode={sentence_id != 0})")

    gen = datagen(full_frames.copy(), mel_chunks, pre_face_det_results=pre_face_det_results)

    # 每个流请求独立维护上一帧嘴部，避免并发请求之间串帧。
    temporal_state = {'prev': None}
    for i, (img_batch, mel_batch, frames, coords) in enumerate(gen):
        # cuDNN pays a very large one-time selection cost for every unseen batch
        # shape on this host. Normalize arbitrary TTS chunk sizes to four warm
        # buckets, retaining the original number of output frames after inference.
        actual_batch = len(img_batch)
        warm_batch = next(
            size for size in (4, 6, 8, args.wav2lip_batch_size)
            if actual_batch <= size
        )
        if warm_batch > actual_batch:
            pad_count = warm_batch - actual_batch
            img_batch = np.concatenate(
                [img_batch, np.repeat(img_batch[-1:], pad_count, axis=0)], axis=0
            )
            mel_batch = np.concatenate(
                [mel_batch, np.repeat(mel_batch[-1:], pad_count, axis=0)], axis=0
            )
        img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
        mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

        with torch.no_grad():
            pred = model(mel_batch, img_batch)

        pred = pred.cpu().numpy().transpose(0, 2, 3, 1)[:actual_batch] * 255.

        if not is_silent_audio:
            silent_prediction_states[0] = None
            silent_prediction_states[1] = None
            silent_composed_mouth_state = None

        if args.legacy_full_face:
            if is_silent_audio and sentence_id == 0:
                # Idle silence must still use Wav2Lip for moustache/lip texture,
                # then lock the composed mouth region to suppress pucker drift.
                # The normalized prediction is already stabilized above.
                # Blending the previous *composed screen-space patch* a second
                # time creates a visible double image when the head turns.
                composed_frames = postprocess_executor.map(
                    _compose_full_face, zip(pred, frames, coords)
                )
                encoded_frames = postprocess_executor.map(
                    _encode_jpeg_b64, composed_frames
                )
            else:
                # OpenCV compositing and JPEG encoding release the GIL. Running
                # these CPU stages in parallel hides them behind each other and
                # gives the 30 FPS stream enough margin for short TTS chunks.
                encoded_frames = postprocess_executor.map(
                    _compose_and_encode_full_face, zip(pred, frames, coords)
                )
        else:
            encoded_frames = []
            for p, f, c in zip(pred, frames, coords):
                f = postprocess_hd_mouth_roi(p, f, c, temporal_state)
                ok, buffer = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if not ok:
                    raise RuntimeError('JPEG encoding failed')
                encoded_frames.append(base64.b64encode(buffer).decode('utf-8'))

        for img_b64 in encoded_frames:
            response_data = {
                "tts_id": tts_id,
                "img": img_b64,
                "wavs": audio_b64 if first_chunk else None
            }
            first_chunk = False
            yield json.dumps(response_data) + "\n"
    tt_end = time.time()
    print((tt_end-tt_start) * 1000)



index = 0
# 每次推理时随机选一个视频
def get_rand_video(need=None):
    # idx = random.randint(0, len(all_full_frames) - 1)
    idx = index
    index = (index + 1) % len(all_full_frames)
    # if need is not None:
    #     idx = need
    return all_full_frames[idx], all_pre_face_det_results[idx]


from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='wav2lip-inference')
postprocess_executor = ThreadPoolExecutor(max_workers=POSTPROCESS_WORKERS, thread_name_prefix='frame-postprocess')

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/generate_stream")
async def generate_stream(audio_url: str, tts_id: int, sentence_id: int):
    global full_frames, pre_face_det_results
    
    decoded_path = urllib.parse.unquote(audio_url)
    
    # 添加基本安全校验
    if not decoded_path.endswith('.wav') and not decoded_path.endswith('.mp4'):
        return JSONResponse({"error": "Invalid file type"}, status_code=400)

    # 创建生成器
    async def frame_generator():
        # Keep CUDA work, audio preprocessing and the global reference queues on
        # one persistent worker.  AnyIO's default pool can move generators
        # between cold threads; running on the event loop makes long CUDA jobs
        # much slower on this host.
        loop = asyncio.get_running_loop()
        output_queue = asyncio.Queue()
        finished = object()

        def produce():
            try:
                for chunk in main_generator(
                    model=model,
                    audio_path=decoded_path,
                    tts_id=tts_id,
                    sentence_id=sentence_id,
                ):
                    asyncio.run_coroutine_threadsafe(
                        output_queue.put(chunk), loop
                    ).result()
            except BaseException as exc:
                asyncio.run_coroutine_threadsafe(
                    output_queue.put(exc), loop
                ).result()
            finally:
                asyncio.run_coroutine_threadsafe(
                    output_queue.put(finished), loop
                ).result()

        inference_executor.submit(produce)
        while True:
            item = await output_queue.get()
            if item is finished:
                break
            if isinstance(item, BaseException):
                raise item
            yield item

    # 返回流式响应
    return StreamingResponse(
        frame_generator(),
        media_type="text/event-stream",
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive"
        }
    )


@app.on_event("startup")
async def startup_event():
    global model, full_frames, fps, all_silent_sequences, all_talking_sequences
    global silent_sequence_names, talking_sequence_names
    global video_queue_mode
    
    print("in wav2lip process")
    model = load_model(args.checkpoint_path)
    print("Model loaded")

    # Pay CUDA/cuDNN initialization and kernel-selection costs during service
    # startup instead of freezing the first spoken sentence.  Six frames is the
    # normal 200 ms streaming chunk; the configured batch covers longer calls.
    warmup_started = time.time()
    with torch.no_grad():
        for warmup_batch in sorted({6, args.wav2lip_batch_size}):
            dummy_img = torch.zeros(
                (warmup_batch, 6, args.img_size, args.img_size),
                dtype=torch.float32,
                device=device,
            )
            dummy_mel = torch.zeros(
                (warmup_batch, 1, 80, mel_step_size),
                dtype=torch.float32,
                device=device,
            )
            model(dummy_mel, dummy_img)
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
    del dummy_img, dummy_mel
    print(f"Model warmup completed in {(time.time() - warmup_started) * 1000:.1f} ms")
    
    # 预加载静音视频序列
    for face_path in inference_videos:
        try:
            full_frames_seq, fps, face_data_seq = init(face_path=face_path)
            all_silent_sequences.append((full_frames_seq, face_data_seq))
            silent_sequence_names.append(os.path.basename(face_path))
        except Exception as e:
            print(f"Error loading silent video {face_path}: {e}")
    
    # 预加载说话视频序列
    for face_path in inference_videos_say:
        try:
            full_frames_seq, fps, face_data_seq = init(face_path=face_path)
            all_talking_sequences.append((full_frames_seq, face_data_seq))
            talking_sequence_names.append(os.path.basename(face_path))
        except Exception as e:
            print(f"Error loading talking video {face_path}: {e}")

    print(f"Loaded {len(all_silent_sequences)} silent sequences and {len(all_talking_sequences)} talking sequences")

    # cuDNN's algorithm cache is thread-local on this host.  Therefore every
    # real-shape warmup must run on the same persistent executor thread that
    # serves requests; warming these shapes on FastAPI's event-loop thread does
    # not prevent a long first-request pause.
    if all_talking_sequences:
        audio_warmup_started = time.time()
        four_frame_warmup_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'temp', 'startup_warmup_010.wav'
        )
        short_warmup_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'temp', 'startup_warmup_020.wav'
        )
        medium_warmup_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'temp', 'startup_warmup_040.wav'
        )
        eight_frame_warmup_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'temp', 'startup_warmup_027.wav'
        )
        four_frame_samples = np.arange(1600, dtype=np.float32)
        four_frame_wave = (
            np.sin(2.0 * np.pi * 440.0 * four_frame_samples / 16000.0) * 12000.0
        ).astype(np.int16)
        scipy.io.wavfile.write(four_frame_warmup_path, 16000, four_frame_wave)
        samples = np.arange(3200, dtype=np.float32)
        short_wave = (np.sin(2.0 * np.pi * 440.0 * samples / 16000.0) * 12000.0).astype(np.int16)
        scipy.io.wavfile.write(short_warmup_path, 16000, short_wave)
        eight_frame_samples = np.arange(4267, dtype=np.float32)
        eight_frame_wave = (
            np.sin(2.0 * np.pi * 440.0 * eight_frame_samples / 16000.0) * 12000.0
        ).astype(np.int16)
        scipy.io.wavfile.write(eight_frame_warmup_path, 16000, eight_frame_wave)
        medium_samples = np.arange(6400, dtype=np.float32)
        medium_wave = (
            np.sin(2.0 * np.pi * 440.0 * medium_samples / 16000.0) * 12000.0
        ).astype(np.int16)
        scipy.io.wavfile.write(medium_warmup_path, 16000, medium_wave)
        warmup_audio_paths = [
            four_frame_warmup_path,
            short_warmup_path,
            eight_frame_warmup_path,
            medium_warmup_path,
        ]
        def warm_audio_generator_paths():
            for warmup_audio_path in warmup_audio_paths:
                print(
                    f"Warming inference worker with {os.path.basename(warmup_audio_path)}",
                    flush=True,
                )
                for _ in main_generator(
                    model=model,
                    audio_path=warmup_audio_path,
                    tts_id=-1,
                    sentence_id=1,
                ):
                    pass

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(inference_executor, warm_audio_generator_paths)
        print(
            f"Inference-worker warmup completed in "
            f"{(time.time() - audio_warmup_started) * 1000:.1f} ms",
            flush=True,
        )

        # Warmup deliberately consumes talking reference frames. Do not expose
        # that partial cycle to the first browser session: reset at the exact
        # initial-frame boundary before seeding the real idle loop.
        video_frames_queue.clear()
        face_data_queue.clear()
        video_queue_mode = None
    
    # 初始化队列（添加2个视频序列）
    for _ in range(2):
        add_video_sequence_to_queue()
    video_queue_mode = 0
    
    print('inference at device {}'.format(next(model.parameters()).device))


@app.get("/ping")
async def ping(s):
    print(s)
    return {"status": "ok"}


if __name__ == '__main__':
    uvicorn.run(app=app, host="0.0.0.0", port=6596)
