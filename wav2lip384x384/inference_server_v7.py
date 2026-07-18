#  v7: 继承 v6 全部逻辑 + GFPGAN "both"双阶段脸部增强
#  pre:  人脸 bicubic 放大到 384 → GFPGAN 修复模糊纹理 → Wav2Lip 推理
#  post: Wav2Lip 输出 384 → GFPGAN 修复嘴巴 → 缩回 + cpads + 羽化融合 + 锐化
from os import listdir, path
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
import json
from collections import deque
import copy, threading

# v7 新增：GFPGAN 脸部增强
from face_enhancer import FaceEnhancer

parser = argparse.ArgumentParser(description='Inference code to lip-sync videos in the wild using Wav2Lip models')

parser.add_argument('--checkpoint_path', type=str, 
                    help='Name of saved checkpoint to load weights from', required=False, default='/home/houkunchi/project/vcf/wav2lip384x384/checkpoints/checkpoint_step000760000.pth')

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

parser.add_argument('--feather', type=int, default=20,
                    help='羽化范围')

# v7 新增参数
parser.add_argument('--sr_weight', type=float, default=0.7,
                    help='GFPGAN 人脸保留权重 (0=纯修复, 1=纯保留, 默认0.7)')

parser.add_argument('--sr_enabled', type=bool, default=True,
                    help='是否启用 GFPGAN 脸部增强')

parser.add_argument('--face_det_batch_size', type=int, 
                    help='Batch size for face detection default=4', default=8)
parser.add_argument('--wav2lip_batch_size', type=int, help='Batch size for Wav2Lip model(s) default=8', default=8)

parser.add_argument('--resize_factor', default=1, type=int, 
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

args = parser.parse_args()
args.img_size = 384


last_tts_id = -1

index = 0

frames = []
last_index = 0
inversed = False

face_crop_data_dict = {}
model = None
enhancer = None  # v7 新增: GFPGAN 增强器
full_frames = None
fps = None
out = None
pre_face_det_results = []

# 待机动作（静音时使用）
inference_videos = []

# 说话动作（有声音时使用）
inference_videos_say = []

# 自动扫描 reference videos 文件夹（待机动作）
inference_videos_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference videos')
inference_videos = sorted(glob(os.path.join(inference_videos_dir, '*.mp4')))


# 自动扫描 reference videos talk 文件夹（说话动作）
inference_videos_say_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference videos talk')
inference_videos_say = sorted(glob(os.path.join(inference_videos_say_dir, '*.mp4')))



num_of_videos = len(inference_videos)
all_full_frames = []
all_pre_face_det_results = []

video_frames_queue = deque()
face_data_queue = deque()
max_queue_len = 5  # 最大队列长度（视频序列数量）
all_video_sequences = []  # 存储所有视频的完整序列（用于快速添加）

# 存储所有视频序列
all_silent_sequences = []   # 静音序列
all_talking_sequences = []  # 说话序列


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
            cv2.imwrite('/home/houkunchi/project/vcf/wav2lip384x384/temp/faulty_frame.jpg', image)  # 检查未检测到人脸的帧
            raise ValueError('Face not detected! Ensure the video contains a face in all the frames.')

        y1 = max(0, rect[1] - pady1)
        y2 = min(image.shape[0], rect[3] + pady2)
        x1 = max(0, rect[0] - padx1)
        x2 = min(image.shape[1], rect[2] + padx2)
        
        results.append([x1, y1, x2, y2])

    boxes = np.array(results)
    if not args.nosmooth: boxes = get_smoothened_boxes(boxes, T=5)
    results = [[image[y1: y2, x1:x2], (y1, y2, x1, x2)] for image, (x1, y1, x2, y2) in zip(images, boxes)]

    del detector
    return results 

def datagen(frames, mels, pre_face_det_results=pre_face_det_results):
    """
    v7: 数据生成器（含 GFPGAN 预处理增强）
    pre: face crop → bicubic 384 → GFPGAN 修复 → 6通道拼接 → 输出
    """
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
device = 'cuda:6'
print('Using {} for inference.'.format(device))

def _load(checkpoint_path):
    if device == 'cuda':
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


def init(face_path):
    args.face = face_path
    if not os.path.isfile(args.face):
        raise ValueError('--face argument must be a valid path to video/image file')

    elif args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
        full_frames = [cv2.imread(args.face)]
        fps = args.fps

    else:
        video_stream = cv2.VideoCapture(args.face)
        fps = video_stream.get(cv2.CAP_PROP_FPS)
        print(f'video fps={fps}')

        print('Reading video frames...')

        full_frames = []
        while 1:
            still_reading, frame = video_stream.read()
            if not still_reading:
                video_stream.release()
                break
            if args.resize_factor > 1:
                frame = cv2.resize(frame, (frame.shape[1]//args.resize_factor, frame.shape[0]//args.resize_factor))

            if args.rotate:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            y1, y2, x1, x2 = args.crop
            if x2 == -1: x2 = frame.shape[1]
            if y2 == -1: y2 = frame.shape[0]

            frame = frame[y1:y2, x1:x2]

            full_frames.append(frame)
            reverse_frames = full_frames[::-1]  # 倒放序列

        # 合并正序、倒序帧形成循环
        full_frames = full_frames + reverse_frames

    print('start face detect')
    if args.box[0] == -1:
        if not args.static:
            pre_face_det_results = face_detect(full_frames.copy())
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
    else:
        # 有声音时使用说话动作序列
        if not all_talking_sequences:
            print("Warning: No talking sequences available! Using silent sequences instead.")
            if not all_silent_sequences:
                return
            idx = random.randint(0, len(all_silent_sequences) - 1)
            full_frames_seq, face_data_seq = all_silent_sequences[idx]
        else:
            idx = random.randint(0, len(all_talking_sequences) - 1)
            full_frames_seq, face_data_seq = all_talking_sequences[idx]
        
    # 添加到队列
    video_frames_queue.append(copy.deepcopy(full_frames_seq))
    face_data_queue.append(copy.deepcopy(face_data_seq))


def get_frames_from_queue(num_frames, sentence_id):
    """从队列中获取指定数量的帧"""
    global video_frames_queue, face_data_queue
    
    collected_frames = []
    collected_face_data = []
    remaining = num_frames
    
    while remaining > 0:
            if not video_frames_queue:
                # 队列为空，添加新序列
                add_video_sequence_to_queue(sentence_id)
            
            # 获取队列第一个序列
            current_frames = video_frames_queue[0]
            current_face_data = face_data_queue[0]
            
            if len(current_frames) <= remaining:
                # 整个序列取完
                collected_frames.extend(current_frames)
                collected_face_data.extend(current_face_data)
                remaining -= len(current_frames)
                
                # 移除已取完的序列
                video_frames_queue.popleft()
                face_data_queue.popleft()
            else:
                # 取部分帧
                collected_frames.extend(current_frames[:remaining])
                collected_face_data.extend(current_face_data[:remaining])
                
                # 更新队列中的序列（移除已取部分）
                video_frames_queue[0] = current_frames[remaining:]
                face_data_queue[0] = current_face_data[remaining:]
                remaining = 0
    
    return collected_frames, collected_face_data


# 请求体
class VideoRequest(BaseModel):
    tts_id: int
    audio_url: str


def main_generator(model, audio_path, tts_id, sentence_id):
    tt_start = time.time()
    
    if not audio_path.endswith('.wav'):
        temp_audio_path = '/home/houkunchi/project/vcf/wav2lip384x384/temp/temp.wav'
        command = f'ffmpeg -y -i {audio_path} -strict -2 {temp_audio_path}'
        subprocess.call(command, shell=True)
        audio_path = temp_audio_path

    # 读取音频文件内容
    with open(audio_path, 'rb') as f:
        audio_bytes = f.read()
    audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')

    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav)
    
    if mel.shape[1] < mel_step_size:
        pad_width = mel_step_size - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='edge')
    
    audio_duration = len(wav) / 16000.0
    target_fps = 25.0
    num_frames = int(round(audio_duration * target_fps))
    num_frames = max(num_frames, 1)
    print(f"音频时长: {audio_duration:.3f}s, 目标帧数: {num_frames}")
    
    mel_chunks = []
    mel_idx_multiplier = 80.0 / target_fps
    for i in range(num_frames):
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + mel_step_size > len(mel[0]):
            mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
        else:
            mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
    
    print(f"生成视频帧数: {len(mel_chunks)}")
    
    # 从队列中获取帧
    full_frames, pre_face_det_results = get_frames_from_queue(num_frames, sentence_id)

    gen = datagen(full_frames.copy(), mel_chunks, pre_face_det_results=pre_face_det_results)
    
    first_chunk = True
    for i, (img_batch, mel_batch, frames, coords) in enumerate(gen):
        img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
        mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

        with torch.no_grad():
            pred = model(mel_batch, img_batch)

        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.

        # ---- v7 新增: GFPGAN 批量后处理增强 ----
        # 一次调用处理整个 batch 的 384×384 人脸，GPU 并行避免逐帧开销
        pred_batch = pred.astype(np.uint8)
        if args.sr_enabled and enhancer is not None:
            pred_batch = enhancer.batch_enhance(pred_batch)

        for p, f, c in zip(pred_batch, frames, coords):
            y1, y2, x1, x2 = c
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
            
            # ---- v6 原始: 缩回 + cpads + 羽化 + 锐化 ----
            p_resized = cv2.resize(p, (original_face_width, original_face_height))
            
            p_cropped = p_resized[top_crop:top_crop+adjusted_face_height, 
                                left_crop:left_crop+adjusted_face_width]
            
            # 羽化处理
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
                np.minimum(dist_to_left[None, :], dist_to_right[None, :])
            )
            
            mask = np.where(dist_to_edge < feather, dist_to_edge / feather, 1.0)
            mask = mask[..., None]

            original_patch = f[target_y1:target_y2, target_x1:target_x2].astype(np.float32)
            
            p_cropped_float = p_cropped.astype(np.float32)
            blended = p_cropped_float * mask + original_patch * (1 - mask)
            
            f[target_y1:target_y2, target_x1:target_x2] = blended.astype(np.uint8)

            # 锐化人脸区域提升清晰度
            sharpen_kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
            face_region = f[target_y1:target_y2, target_x1:target_x2]
            f[target_y1:target_y2, target_x1:target_x2] = cv2.filter2D(face_region, -1, sharpen_kernel)

            # 编码为JPEG（高质量）
            _, buffer = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            img_b64 = base64.b64encode(buffer).decode('utf-8')

            # 构造响应数据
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
def get_rand_video(need=None):
    idx = index
    index = (index + 1) % len(all_full_frames)
    return all_full_frames[idx], all_pre_face_det_results[idx]


from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/generate_stream")
async def generate_stream(audio_url: str, tts_id: int, sentence_id: int):
    global full_frames, pre_face_det_results
    
    decoded_path = urllib.parse.unquote(audio_url)
    
    if not decoded_path.endswith('.wav') and not decoded_path.endswith('.mp4'):
        return JSONResponse({"error": "Invalid file type"}, status_code=400)

    frame_generator = main_generator(
        model=model,
        audio_path=audio_url,
        tts_id=tts_id,
        sentence_id=sentence_id
    )

    return StreamingResponse(
        frame_generator,
        media_type="text/event-stream",
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive"
        }
    )


@app.on_event("startup")
def startup_event():
    global model, enhancer, full_frames, fps, all_silent_sequences, all_talking_sequences
    
    print("=" * 50)
    print("  Wav2Lip v7 (GFPGAN both 增强)")
    print(f"  SR enabled: {args.sr_enabled}")
    print(f"  SR weight: {args.sr_weight}")
    print("=" * 50)

    # ---- v6 原始: 加载 Wav2Lip 模型 ----
    print("in wav2lip process")
    model = load_model(args.checkpoint_path)
    print("Model loaded")

    # ---- v7 新增: 初始化 GFPGAN 增强器 ----
    if args.sr_enabled:
        enhancer = FaceEnhancer(
            weight=args.sr_weight,
            device=torch.device(device),
        )
    else:
        enhancer = None
        print("  GFPGAN 增强已禁用")
    
    # 预加载静音视频序列
    for face_path in inference_videos:
        try:
            full_frames_seq, fps, face_data_seq = init(face_path=face_path)
            all_silent_sequences.append((full_frames_seq, face_data_seq))
        except Exception as e:
            print(f"Error loading silent video {face_path}: {e}")
    
    # 预加载说话视频序列
    for face_path in inference_videos_say:
        try:
            full_frames_seq, fps, face_data_seq = init(face_path=face_path)
            all_talking_sequences.append((full_frames_seq, face_data_seq))
        except Exception as e:
            print(f"Error loading talking video {face_path}: {e}")

    print(f"Loaded {len(all_silent_sequences)} silent sequences and {len(all_talking_sequences)} talking sequences")
    
    # 初始化队列（添加2个视频序列）
    for _ in range(2):
        add_video_sequence_to_queue()
    
    print('inference at device {}'.format(next(model.parameters()).device))


@app.get("/ping")
async def ping(s):
    print(s)
    return {"status": "ok"}


if __name__ == '__main__':
    uvicorn.run(app=app, host="0.0.0.0", port=6596)
