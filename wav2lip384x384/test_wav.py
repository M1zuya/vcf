#!/usr/bin/env python3
"""
============================================================
 Wav2Lip 384×384 独立测试脚本
 完整复现 inference_server_v6.py 的视频生成逻辑
 用法：python test_wav.py --face "reference videos talk/4.mp4" --audio speech.wav
============================================================
"""
import os, sys, argparse, subprocess, time
import numpy as np
import cv2
import torch
import audio
import face_detection
from tqdm import tqdm
from datetime import datetime

# ============================================================
# 参数 (与 v6 默认值完全一致)
# ============================================================
parser = argparse.ArgumentParser(description="Wav2Lip 384×384 测试 — 完整复现 v6 逻辑")

parser.add_argument("--face", type=str, required=True,
                    help="人脸图片/视频路径")
parser.add_argument("--audio", type=str, required=True,
                    help="音频文件路径")
parser.add_argument("--outfile", type=str, default=None,
                    help="输出视频路径 (默认: test_results/result_<时间戳>.mp4)")
parser.add_argument("--checkpoint", type=str,
                    default="checkpoints/checkpoint_step000760000.pth",
                    help="模型权重路径")
parser.add_argument("--gpu", type=str, default="0",
                    help="GPU 编号")

# 以下参数默认值严格对齐 v6
parser.add_argument("--pads", nargs='+', type=int, default=[0, 5, 0, 0],
                    help="人脸检测框 padding: top bottom left right (v6默认: 0 5 0 0)")
parser.add_argument("--cpads", nargs='+', type=int, default=[0, 0, 17, 15],
                    help="生成人脸裁剪 padding: top bottom left right (v6默认: 0 0 17 15)")
parser.add_argument("--feather", type=int, default=20,
                    help="羽化范围 (v6默认: 20)")
parser.add_argument("--nosmooth", action="store_true",
                    help="禁用检测框平滑")
parser.add_argument("--static", action="store_true",
                    help="静态图片模式 (自动识别)")
parser.add_argument("--fps", type=float, default=25.0,
                    help="图片模式帧率")
parser.add_argument("--resize_factor", type=int, default=1,
                    help="缩小分辨率倍率")
parser.add_argument("--crop", nargs='+', type=int, default=[0, -1, 0, -1],
                    help="裁剪区域: top bottom left right")
parser.add_argument("--rotate", action="store_true",
                    help="顺时针旋转90度")
parser.add_argument("--box", nargs='+', type=int, default=[-1, -1, -1, -1],
                    help="手动指定人脸框: top bottom left right")
parser.add_argument("--face_det_batch_size", type=int, default=8,
                    help="人脸检测 batch size (v6默认: 8)")
parser.add_argument("--wav2lip_batch_size", type=int, default=8,
                    help="Wav2Lip batch size (v6默认: 8)")

args = parser.parse_args()
args.img_size = 384

# ---------- 初始化 ----------
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = "cuda" if torch.cuda.is_available() else "cpu"

# 自动判断静态图片
if os.path.isfile(args.face):
    ext = args.face.rsplit(".", 1)[-1].lower()
    if ext in ("jpg", "jpeg", "png", "bmp", "webp"):
        args.static = True

# 输出路径
if args.outfile is None:
    os.makedirs("test_results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.outfile = f"test_results/result_{ts}.mp4"
os.makedirs(os.path.dirname(args.outfile) or ".", exist_ok=True)

mel_step_size = 16
target_fps = 25.0

print("=" * 60)
print("  Wav2Lip 384×384 测试 (v6 逻辑完整复现)")
print("=" * 60)
print(f"  设备:         {device}")
print(f"  人脸输入:     {args.face}")
print(f"  音频输入:     {args.audio}")
print(f"  输出路径:     {args.outfile}")
print(f"  模型权重:     {args.checkpoint}")
print(f"  pads:         {args.pads}")
print(f"  cpads:        {args.cpads}")
print(f"  feather:      {args.feather}")
print(f"  smooth:       {not args.nosmooth}")
print("=" * 60)


# ============================================================
# 模型加载 (与 v6 的 _load + load_model 完全一致)
# ============================================================
from models import Wav2Lip

def _load(checkpoint_path):
    if device == 'cuda':
        checkpoint = torch.load(checkpoint_path, weights_only=True)
    else:
        checkpoint = torch.load(checkpoint_path,
                                map_location=lambda storage, loc: storage)
    return checkpoint

def load_model(path):
    model = Wav2Lip()
    print(f"\n[1/5] 加载模型: {path}")
    checkpoint = _load(path)
    s = checkpoint["state_dict"]
    new_s = {}
    for k, v in s.items():
        new_s[k.replace('module.', '')] = v
    model.load_state_dict(new_s)
    model = model.to(device)
    model = model.eval()
    print("  ✓ 模型加载完成")
    return model


# ============================================================
# 人脸检测 — get_smoothened_boxes 严格对齐 v6 (T=5, 前向窗口)
# ============================================================
def get_smoothened_boxes(boxes, T=5):
    """v6 原始平滑算法: 前向窗口, T=5"""
    for i in range(len(boxes)):
        if i + T > len(boxes):
            window = boxes[len(boxes) - T:]
        else:
            window = boxes[i : i + T]
        boxes[i] = np.mean(window, axis=0)
    return boxes


def face_detect(images):
    """与 v6 的 face_detect 完全一致"""
    print(f"\n[2/5] 人脸检测: {len(images)} 帧...")
    detector = face_detection.FaceAlignment(
        face_detection.LandmarksType._2D, flip_input=False, device=device
    )
    batch_size = args.face_det_batch_size

    while True:
        predictions = []
        try:
            for i in tqdm(range(0, len(images), batch_size), desc="  人脸检测"):
                predictions.extend(
                    detector.get_detections_for_batch(np.array(images[i:i + batch_size]))
                )
        except RuntimeError:
            if batch_size == 1:
                raise RuntimeError(
                    "图片太大无法进行人脸检测, 尝试加大 --resize_factor"
                )
            batch_size //= 2
            print(f"  OOM, 减小 batch size 到 {batch_size}")
            continue
        break

    pady1, pady2, padx1, padx2 = args.pads
    results = []
    for rect, image in zip(predictions, images):
        if rect is None:
            cv2.imwrite('temp/faulty_frame.jpg', image)
            raise ValueError("有帧未检测到人脸!")

        y1 = max(0, rect[1] - pady1)
        y2 = min(image.shape[0], rect[3] + pady2)
        x1 = max(0, rect[0] - padx1)
        x2 = min(image.shape[1], rect[2] + padx2)
        results.append([x1, y1, x2, y2])

    boxes = np.array(results)
    if not args.nosmooth:
        boxes = get_smoothened_boxes(boxes, T=5)

    # 打印人脸区域信息
    face_h = np.mean([b[3] - b[1] for b in boxes])
    face_w = np.mean([b[2] - b[0] for b in boxes])
    src_res = f"{images[0].shape[1]}×{images[0].shape[0]}"
    ratio = min(face_w, face_h) / args.img_size * 100
    print(f"  源视频分辨率: {src_res}")
    print(f"  平均人脸区域: {face_w:.0f}×{face_h:.0f} 像素")
    print(f"  人脸/模型比:  {ratio:.0f}% (模型输入 {args.img_size}×{args.img_size})")
    if ratio < 100:
        print(f"  ⚠ 人脸 < 模型, 需放大 {args.img_size/min(face_w,face_h):.1f}x 再缩回")

    # v6 格式: [(face_image, (y1,y2,x1,x2)), ...]
    results = [
        [image[y1:y2, x1:x2], (y1, y2, x1, x2)]
        for image, (x1, y1, x2, y2) in zip(images, boxes)
    ]
    del detector
    print(f"  ✓ 检测完成")
    return results


# ============================================================
# 数据生成器 (与 v6 的 datagen 完全一致)
# ============================================================
def datagen(frames, mels, pre_face_det_results):
    img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    for i, m in enumerate(mels):
        idx = 0 if args.static else i % len(frames)
        frame_to_save = frames[idx].copy()
        if i >= len(pre_face_det_results):
            break
        face, coords = pre_face_det_results[idx].copy()  # v6 原文是 copy()

        face = cv2.resize(face, (args.img_size, args.img_size))

        img_batch.append(face)
        mel_batch.append(m)
        frame_batch.append(frame_to_save)
        coords_batch.append(coords)

        if len(img_batch) >= args.wav2lip_batch_size:
            img_batch_np, mel_batch_np = np.asarray(img_batch), np.asarray(mel_batch)
            img_masked = img_batch_np.copy()
            img_masked[:, args.img_size // 2:] = 0
            img_batch_np = np.concatenate((img_masked, img_batch_np), axis=3) / 255.
            mel_batch_np = np.reshape(
                mel_batch_np, [len(mel_batch_np), mel_batch_np.shape[1], mel_batch_np.shape[2], 1]
            )
            yield img_batch_np, mel_batch_np, frame_batch, coords_batch
            img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    if len(img_batch) > 0:
        img_batch_np, mel_batch_np = np.asarray(img_batch), np.asarray(mel_batch)
        img_masked = img_batch_np.copy()
        img_masked[:, args.img_size // 2:] = 0
        img_batch_np = np.concatenate((img_masked, img_batch_np), axis=3) / 255.
        mel_batch_np = np.reshape(
            mel_batch_np, [len(mel_batch_np), mel_batch_np.shape[1], mel_batch_np.shape[2], 1]
        )
        yield img_batch_np, mel_batch_np, frame_batch, coords_batch


# ============================================================
# 主流程 — 严格复现 v6 的 main_generator 逻辑
# ============================================================
def main():
    t_start = time.time()

    # ---- [3/5] 读取视频帧 (与 v6 init 完全一致, 不做下采样, 正序+倒序) ----
    print(f"\n[3/5] 读取视频帧...")
    if args.static:
        full_frames = [cv2.imread(args.face)]
        if full_frames[0] is None:
            raise FileNotFoundError(f"无法读取图片: {args.face}")
        frame_count = 1
        print(f"  图片模式, {full_frames[0].shape[1]}×{full_frames[0].shape[0]}")
    else:
        video_stream = cv2.VideoCapture(args.face)
        if not video_stream.isOpened():
            raise FileNotFoundError(f"无法打开视频: {args.face}")
        src_fps = video_stream.get(cv2.CAP_PROP_FPS)
        print(f"  源视频帧率: {src_fps:.0f}fps")

        full_frames = []
        while True:
            still_reading, frame = video_stream.read()
            if not still_reading:
                video_stream.release()
                break
            if args.resize_factor > 1:
                frame = cv2.resize(
                    frame,
                    (frame.shape[1] // args.resize_factor,
                     frame.shape[0] // args.resize_factor)
                )
            if args.rotate:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            y1, y2, x1, x2 = args.crop
            if x2 == -1: x2 = frame.shape[1]
            if y2 == -1: y2 = frame.shape[0]
            frame = frame[y1:y2, x1:x2]
            full_frames.append(frame)
            reverse_frames = full_frames[::-1]

        # v6 只做正序+倒序 (double, 不做 triple)
        full_frames = full_frames + reverse_frames
        frame_count = len(full_frames) // 2  # 原始帧数
        print(f"  原始帧: {frame_count}, 正+倒后: {len(full_frames)} 帧")

    # ---- [2/5] 人脸检测 (检测所有帧, 与 v6 face_detect 一致) ----
    if args.box[0] != -1:
        print("  使用手动指定的 bounding box")
        y1, y2, x1, x2 = args.box
        pre_face_det_results = [
            [f[y1:y2, x1:x2], (y1, y2, x1, x2)] for f in full_frames
        ]
    elif args.static:
        pre_face_det_results = face_detect([full_frames[0]])
    else:
        pre_face_det_results = face_detect(full_frames)

    print(f"  可用于推理的帧数: {len(full_frames)}")

    # ---- [4/5] 音频处理 (与 v6 main_generator 完全一致) ----
    print(f"\n[4/5] 音频处理...")
    audio_path = args.audio
    if not audio_path.endswith('.wav'):
        tmp_wav = "temp/test_wav_temp.wav"
        os.makedirs("temp", exist_ok=True)
        # v6 原文: ffmpeg -y -i {audio_path} -strict -2 {temp_audio_path}
        cmd = f'ffmpeg -y -i {audio_path} -strict -2 {tmp_wav}'
        subprocess.call(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        audio_path = tmp_wav
        print(f"  音频已转换")

    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav)
    audio_duration = len(wav) / 16000.0

    # v6 的短音频补齐逻辑
    if mel.shape[1] < mel_step_size:
        pad_width = mel_step_size - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='edge')

    print(f"  音频时长: {audio_duration:.3f}s")
    print(f"  Mel shape: {mel.shape}")

    if np.isnan(mel.reshape(-1)).sum() > 0:
        raise ValueError("Mel 频谱含 NaN!")

    # ---- 生成 mel chunks (与 v6 完全一致) ----
    num_frames = int(round(audio_duration * target_fps))
    num_frames = max(num_frames, 1)
    print(f"  目标帧数: {num_frames} ({target_fps}fps × {audio_duration:.3f}s)")

    mel_chunks = []
    mel_idx_multiplier = 80.0 / target_fps
    for i in range(num_frames):
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + mel_step_size > len(mel[0]):
            mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
        else:
            mel_chunks.append(mel[:, start_idx: start_idx + mel_step_size])

    print(f"  Mel chunks: {len(mel_chunks)} 个")

    # ---- 加载模型 ----
    model = load_model(args.checkpoint)

    # ---- [5/5] 推理 (与 v6 main_generator 完全一致) ----
    print(f"\n[5/5] Wav2Lip 推理...")
    frame_h, frame_w = full_frames[0].shape[:2]
    tmp_avi = "temp/test_wav_result.avi"
    os.makedirs("temp", exist_ok=True)
    out = cv2.VideoWriter(
        tmp_avi, cv2.VideoWriter_fourcc(*"DIVX"), target_fps, (frame_w, frame_h)
    )

    gen = datagen(full_frames.copy(), mel_chunks, pre_face_det_results)

    for img_batch, mel_batch, frames, coords in tqdm(gen, desc="  推理进度"):
        img_tensor = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
        mel_tensor = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

        with torch.no_grad():
            pred = model(mel_tensor, img_tensor)

        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.

        for p, f, c in zip(pred, frames, coords):
            y1, y2, x1, x2 = c
            original_face_height = y2 - y1
            original_face_width = x2 - x1

            # ---- cpads 裁剪 (v6 独有的逻辑) ----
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

            # 384×384 输出 → 缩回原始人脸尺寸 → 从resize后裁剪
            p_resized = cv2.resize(p.astype(np.uint8),
                                   (original_face_width, original_face_height))
            p_cropped = p_resized[
                top_crop:top_crop + adjusted_face_height,
                left_crop:left_crop + adjusted_face_width
            ]

            # ---- 羽化融合 (与 v6 完全一致) ----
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

            # ---- 锐化 (与 v6 完全一致: Laplacian 核) ----
            sharpen_kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
            face_region = f[target_y1:target_y2, target_x1:target_x2]
            f[target_y1:target_y2, target_x1:target_x2] = cv2.filter2D(
                face_region, -1, sharpen_kernel
            )

            out.write(f)

    out.release()

    # ---- 合成最终 mp4 (v6 是流式输出, 这里用 ffmpeg 封装) ----
    print("\n合成最终视频(混入音频)...")
    cmd = (
        f'ffmpeg -y -r {target_fps} -i {tmp_avi} -i {audio_path} '
        f'-c:v libx264 -preset fast -crf 18 '
        f'-c:a aac -b:a 192k -shortest -pix_fmt yuv420p '
        f'-movflags +faststart '
        f'"{args.outfile}"'
    )
    subprocess.call(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 清理临时文件
    for f in [tmp_avi, "temp/test_wav_temp.wav"]:
        if os.path.exists(f):
            os.remove(f)

    t_end = time.time()

    # ---- 结果汇总 ----
    print("\n" + "=" * 60)
    print("  ✓ 生成完成!")
    print("=" * 60)
    print(f"  输出文件:     {os.path.abspath(args.outfile)}")
    print(f"  输出帧数:     {len(mel_chunks)}")
    print(f"  输出时长:     {len(mel_chunks)/target_fps:.1f}s (音频 {audio_duration:.2f}s)")
    print(f"  帧率:         {target_fps} fps")
    print(f"  总耗时:       {t_end - t_start:.1f}s")
    print(f"  推理速度:     {len(mel_chunks)/(t_end - t_start):.1f} FPS")
    print("=" * 60)


if __name__ == "__main__":
    main()
