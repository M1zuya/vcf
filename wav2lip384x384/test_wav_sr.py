#!/usr/bin/env python3
"""
============================================================
 Wav2Lip 384×384 + 脸部超分增强 对比测试脚本
 用法:
   # 无增强 (baseline)
   python test_wav_sr.py --face "reference videos/4.mp4" --audio speech.wav --mode none

   # 预处理增强 (人脸先超分再喂 Wav2Lip)
   python test_wav_sr.py --face "reference videos/4.mp4" --audio speech.wav --mode pre

   # 后处理增强 (Wav2Lip 输出后超分修复)
   python test_wav_sr.py --face "reference videos/4.mp4" --audio speech.wav --mode post

   # 双阶段增强
   python test_wav_sr.py --face "reference videos/4.mp4" --audio speech.wav --mode both

   # 一键对比 (生成 none/pre/post/both 四个视频)
   python test_wav_sr.py --face "reference videos/4.mp4" --audio speech.wav --compare
============================================================
"""
import os, sys, argparse, subprocess, time, copy
import numpy as np
import cv2
import torch
import audio
import face_detection
from tqdm import tqdm
from datetime import datetime

# 动态导入 face_enhancer
from face_enhancer import FaceEnhancer, build_default_enhancer

# ============================================================
# 参数
# ============================================================
parser = argparse.ArgumentParser(description="Wav2Lip 384×384 + 脸部超分对比测试")
parser.add_argument("--face", type=str, required=True, help="人脸图片/视频路径")
parser.add_argument("--audio", type=str, required=True, help="音频文件路径")
parser.add_argument("--outfile", type=str, default=None, help="输出视频路径")
parser.add_argument("--checkpoint", type=str,
                    default="checkpoints/checkpoint_step000760000.pth")
parser.add_argument("--gpu", type=str, default="0")

# 增强模式
parser.add_argument("--mode", type=str, default="none",
                    choices=["none", "pre", "post", "both"],
                    help="增强模式: none=无增强, pre=预处理, post=后处理, both=双阶段")
parser.add_argument("--compare", action="store_true",
                    help="一键生成四种模式的对比视频")
parser.add_argument("--sr_weight", type=float, default=0.5,
                    help="GFPGAN 人脸保留权重 (0=纯修复, 1=纯保留, 默认0.5)")
# 其他参数 (与 v6 一致)
parser.add_argument("--pads", nargs='+', type=int, default=[0, 5, 0, 0])
parser.add_argument("--cpads", nargs='+', type=int, default=[0, 0, 17, 15])
parser.add_argument("--feather", type=int, default=20)
parser.add_argument("--nosmooth", action="store_true")
parser.add_argument("--static", action="store_true")
parser.add_argument("--fps", type=float, default=25.0)
parser.add_argument("--resize_factor", type=int, default=1)
parser.add_argument("--crop", nargs='+', type=int, default=[0, -1, 0, -1])
parser.add_argument("--rotate", action="store_true")
parser.add_argument("--box", nargs='+', type=int, default=[-1, -1, -1, -1])
parser.add_argument("--face_det_batch_size", type=int, default=8)
parser.add_argument("--wav2lip_batch_size", type=int, default=8)

args = parser.parse_args()
args.img_size = 384

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = "cuda" if torch.cuda.is_available() else "cpu"

# 自动判断静态图片
if os.path.isfile(args.face):
    ext = args.face.rsplit(".", 1)[-1].lower()
    if ext in ("jpg", "jpeg", "png", "bmp", "webp"):
        args.static = True

from models import Wav2Lip

mel_step_size = 16
target_fps = 25.0


# ============================================================
# 模型加载
# ============================================================
def _load(checkpoint_path):
    if device == 'cuda':
        checkpoint = torch.load(checkpoint_path, weights_only=True)
    else:
        checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
    return checkpoint


def load_model(path):
    model = Wav2Lip()
    checkpoint = _load(path)
    s = checkpoint["state_dict"]
    new_s = {k.replace('module.', ''): v for k, v in s.items()}
    model.load_state_dict(new_s)
    model = model.to(device).eval()
    return model


# ============================================================
# 人脸检测
# ============================================================
def get_smoothened_boxes(boxes, T=5):
    for i in range(len(boxes)):
        if i + T > len(boxes):
            window = boxes[len(boxes) - T:]
        else:
            window = boxes[i: i + T]
        boxes[i] = np.mean(window, axis=0)
    return boxes


def face_detect(images):
    detector = face_detection.FaceAlignment(
        face_detection.LandmarksType._2D, flip_input=False, device=device
    )
    batch_size = args.face_det_batch_size
    while True:
        predictions = []
        try:
            for i in range(0, len(images), batch_size):
                predictions.extend(
                    detector.get_detections_for_batch(np.array(images[i:i + batch_size]))
                )
        except RuntimeError:
            if batch_size == 1:
                raise RuntimeError("图片太大无法进行人脸检测")
            batch_size //= 2
            continue
        break

    pady1, pady2, padx1, padx2 = args.pads
    results = []
    for rect, image in zip(predictions, images):
        if rect is None:
            raise ValueError("有帧未检测到人脸!")
        y1 = max(0, rect[1] - pady1)
        y2 = min(image.shape[0], rect[3] + pady2)
        x1 = max(0, rect[0] - padx1)
        x2 = min(image.shape[1], rect[2] + padx2)
        results.append([x1, y1, x2, y2])

    boxes = np.array(results)
    if not args.nosmooth:
        boxes = get_smoothened_boxes(boxes, T=5)

    src_res = f"{images[0].shape[1]}×{images[0].shape[0]}"
    face_h = np.mean([b[3] - b[1] for b in boxes])
    face_w = np.mean([b[2] - b[0] for b in boxes])
    ratio = min(face_w, face_h) / args.img_size * 100

    results = [
        [image[y1:y2, x1:x2], (y1, y2, x1, x2)]
        for image, (x1, y1, x2, y2) in zip(images, boxes)
    ]
    del detector
    return results, src_res, face_w, face_h, ratio


# ============================================================
# 数据生成器 (集成超分增强)
# ============================================================
def datagen_with_sr(frames, mels, pre_face_det_results,
                     enhancer=None, mode="none"):
    """
    mode: "none" / "pre" / "post" / "both"
    pre:  预处理增强 — face crop → GFPGAN → Wav2Lip
    post: 后处理增强 — Wav2Lip输出 → GFPGAN修复 → 缩回融合
    both: 双阶段
    """
    img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    for i, m in enumerate(mels):
        idx = 0 if args.static else i % len(frames)
        frame_to_save = frames[idx].copy()
        if i >= len(pre_face_det_results):
            break
        face, coords = pre_face_det_results[idx].copy()

        # ---- 先放大到 384×384，再 GFPGAN 修复 (在更高像素基底上工作) ----
        face = cv2.resize(face, (args.img_size, args.img_size))
        if mode in ("pre", "both") and enhancer is not None:
            face = enhancer.enhance(face)  # 修复 bicubic 放大引入的模糊

        img_batch.append(face)
        mel_batch.append(m)
        frame_batch.append(frame_to_save)
        coords_batch.append(coords)

        if len(img_batch) >= args.wav2lip_batch_size:
            img_batch_np = np.asarray(img_batch)
            mel_batch_np = np.asarray(mel_batch)
            img_masked = img_batch_np.copy()
            img_masked[:, args.img_size // 2:] = 0
            img_batch_np = np.concatenate((img_masked, img_batch_np), axis=3) / 255.
            mel_batch_np = np.reshape(
                mel_batch_np, [len(mel_batch_np), mel_batch_np.shape[1],
                               mel_batch_np.shape[2], 1]
            )
            yield img_batch_np, mel_batch_np, frame_batch, coords_batch
            img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    if len(img_batch) > 0:
        img_batch_np = np.asarray(img_batch)
        mel_batch_np = np.asarray(mel_batch)
        img_masked = img_batch_np.copy()
        img_masked[:, args.img_size // 2:] = 0
        img_batch_np = np.concatenate((img_masked, img_batch_np), axis=3) / 255.
        mel_batch_np = np.reshape(
            mel_batch_np, [len(mel_batch_np), mel_batch_np.shape[1],
                           mel_batch_np.shape[2], 1]
        )
        yield img_batch_np, mel_batch_np, frame_batch, coords_batch


# ============================================================
# 单次推理管线
# ============================================================
def run_pipeline(mode, enhancer, outfile_label, full_frames,
                 mel_chunks, pre_face_det_results, model,
                 audio_path):
    """
    运行完整推理管线，返回 (outfile_path, elapsed_time, fps)
    """
    t_start = time.time()
    frame_h, frame_w = full_frames[0].shape[:2]

    tmp_avi = f"temp/test_sr_{mode}.avi"
    os.makedirs("temp", exist_ok=True)
    out = cv2.VideoWriter(
        tmp_avi, cv2.VideoWriter_fourcc(*"DIVX"), target_fps, (frame_w, frame_h)
    )

    gen = datagen_with_sr(
        full_frames.copy(), mel_chunks, pre_face_det_results,
        enhancer=enhancer, mode=mode
    )

    desc_map = {"none": "无增强", "pre": "预处理增强", "post": "后处理增强", "both": "双阶段增强"}
    pbar = tqdm(gen, desc=f"  推理 [{desc_map.get(mode, mode)}]", total=len(mel_chunks) // args.wav2lip_batch_size + 1)

    for img_batch, mel_batch, frames, coords in pbar:
        img_tensor = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
        mel_tensor = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

        with torch.no_grad():
            pred = model(mel_tensor, img_tensor)

        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.

        for p, f, c in zip(pred, frames, coords):
            y1, y2, x1, x2 = c
            orig_h = y2 - y1
            orig_w = x2 - x1

            # ---- cpads 裁剪 ----
            tc, bc, lc, rc = args.cpads
            adj_h = orig_h - tc - bc
            adj_w = orig_w - lc - rc
            if adj_h <= 0 or adj_w <= 0:
                adj_h, adj_w = orig_h, orig_w
                tc, bc, lc, rc = 0, 0, 0, 0

            ty1 = y1 + tc
            ty2 = ty1 + adj_h
            tx1 = x1 + lc
            tx2 = tx1 + adj_w

            # ---- 后处理增强: 在 384×384 尺度上修复 (post / both) ----
            p_uint8 = p.astype(np.uint8)
            if mode in ("post", "both") and enhancer is not None:
                p_uint8 = enhancer.enhance(p_uint8)  # 修复整个384×384人脸
            # 384×384 → 缩回
            p_resized = cv2.resize(p_uint8, (orig_w, orig_h))
            p_cropped = p_resized[tc:tc + adj_h, lc:lc + adj_w]

            # ---- 羽化融合 ----
            h, w = p_cropped.shape[:2]
            feather = args.feather
            rows, cols = np.arange(h), np.arange(w)
            dt = rows
            db = h - 1 - rows
            dl = cols
            dr = w - 1 - cols
            de = np.minimum(np.minimum(dt[:, None], db[:, None]),
                            np.minimum(dl[None, :], dr[None, :]))
            mask = np.where(de < feather, de / feather, 1.0)[..., None]

            op = f[ty1:ty2, tx1:tx2].astype(np.float32)
            pc = p_cropped.astype(np.float32)
            blended = pc * mask + op * (1 - mask)
            f[ty1:ty2, tx1:tx2] = blended.astype(np.uint8)

            # ---- Laplacian 锐化 ----
            sk = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
            fr = f[ty1:ty2, tx1:tx2]
            f[ty1:ty2, tx1:tx2] = cv2.filter2D(fr, -1, sk)

            out.write(f)

    out.release()

    # ---- ffmpeg 编码 ----
    final_out = args.outfile if (args.outfile and mode == "none") else \
        f"test_results/sr_{mode}_{outfile_label}.mp4"
    os.makedirs(os.path.dirname(final_out) or ".", exist_ok=True)

    cmd = (
        f'ffmpeg -y -r {target_fps} -i {tmp_avi} -i {audio_path} '
        f'-c:v libx264 -preset fast -crf 18 '
        f'-c:a aac -b:a 192k -shortest -pix_fmt yuv420p '
        f'-movflags +faststart "{final_out}"'
    )
    subprocess.call(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if os.path.exists(tmp_avi):
        os.remove(tmp_avi)

    elapsed = time.time() - t_start
    fps = len(mel_chunks) / elapsed if elapsed > 0 else 0
    return final_out, elapsed, fps


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    mode_str = "全部模式对比" if args.compare else args.mode
    print(f"  Wav2Lip 384×384 + GFPGAN 脸部超分测试: {mode_str}")
    print("=" * 60)
    print(f"  人脸输入:  {args.face}")
    print(f"  音频输入:  {args.audio}")
    print(f"  GPU:       cuda:{args.gpu}")
    print(f"  SR weight: {args.sr_weight}")
    print("=" * 60)

    # ---- 读取视频帧 ----
    print(f"\n[1/5] 读取视频帧...")
    if args.static:
        full_frames = [cv2.imread(args.face)]
        if full_frames[0] is None:
            raise FileNotFoundError(f"无法读取图片: {args.face}")
    else:
        video_stream = cv2.VideoCapture(args.face)
        if not video_stream.isOpened():
            raise FileNotFoundError(f"无法打开视频: {args.face}")
        full_frames = []
        while True:
            ok, frame = video_stream.read()
            if not ok:
                video_stream.release()
                break
            if args.resize_factor > 1:
                frame = cv2.resize(frame,
                    (frame.shape[1] // args.resize_factor,
                     frame.shape[0] // args.resize_factor))
            if args.rotate:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            y1, y2, x1, x2 = args.crop
            if x2 == -1: x2 = frame.shape[1]
            if y2 == -1: y2 = frame.shape[0]
            frame = frame[y1:y2, x1:x2]
            full_frames.append(frame)
        # v6: 正序+倒序
        full_frames = full_frames + full_frames[::-1]
        print(f"  帧数: {len(full_frames)//2} 原始 + {len(full_frames)//2} 倒序 = {len(full_frames)} 总帧")

    # ---- 人脸检测 ----
    print(f"\n[2/5] 人脸检测...")
    if args.box[0] != -1:
        y1, y2, x1, x2 = args.box
        pre_face_det_results = [
            [f[y1:y2, x1:x2], (y1, y2, x1, x2)] for f in full_frames
        ]
    else:
        pre_face_det_results, src_res, fw, fh, ratio = face_detect(full_frames)
        print(f"  源分辨率:    {src_res}")
        print(f"  人脸区域:    {fw:.0f}×{fh:.0f} 像素")
        print(f"  人脸/384比:  {ratio:.0f}%", end="")
        if ratio < 100:
            print(f" ⚠ 需 {384/min(fw,fh):.1f}x 放大再缩回")
        else:
            print()

    # ---- 音频处理 ----
    print(f"\n[3/5] 音频处理...")
    audio_path = args.audio
    if not audio_path.endswith('.wav'):
        tmp_wav = "temp/test_sr_audio.wav"
        os.makedirs("temp", exist_ok=True)
        subprocess.call(
            f'ffmpeg -y -i {audio_path} -strict -2 {tmp_wav}',
            shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        audio_path = tmp_wav

    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav)
    audio_duration = len(wav) / 16000.0
    if mel.shape[1] < mel_step_size:
        mel = np.pad(mel, ((0, 0), (0, mel_step_size - mel.shape[1])), mode='edge')
    print(f"  音频时长: {audio_duration:.3f}s, Mel: {mel.shape}")

    num_frames = max(int(round(audio_duration * target_fps)), 1)
    mel_chunks = []
    mel_idx_multiplier = 80.0 / target_fps
    for i in range(num_frames):
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + mel_step_size > len(mel[0]):
            mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
        else:
            mel_chunks.append(mel[:, start_idx: start_idx + mel_step_size])
    print(f"  目标帧数: {num_frames} ({target_fps}fps)")

    # ---- 加载模型 ----
    print(f"\n[4/5] 加载 Wav2Lip 模型...")
    model = load_model(args.checkpoint)

    # ---- 构建增强器 (如果需要) ----
    enhancer = None
    modes_to_test = ["none"]
    if args.compare:
        modes_to_test = ["none", "pre", "post", "both"]
        enhancer = build_default_enhancer(gpu_id=int(args.gpu), weight=args.sr_weight)
    elif args.mode != "none":
        modes_to_test = [args.mode]
        enhancer = build_default_enhancer(gpu_id=int(args.gpu), weight=args.sr_weight)

    # ---- 生成时间戳标签 ----
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("test_results", exist_ok=True)

    # ---- 运行推理 ----
    print(f"\n[5/5] 推理 ({len(modes_to_test)} 种模式)...")
    results = {}
    for i, mode in enumerate(modes_to_test):
        if len(modes_to_test) > 1:
            print(f"\n{'─'*40}")
            print(f"  [{i+1}/{len(modes_to_test)}] 模式: {mode}")
            print(f"{'─'*40}")

        outpath, elapsed, fps = run_pipeline(
            mode=mode,
            enhancer=enhancer if mode != "none" else None,
            outfile_label=ts,
            full_frames=full_frames,
            mel_chunks=mel_chunks,
            pre_face_det_results=pre_face_det_results,
            model=model,
            audio_path=audio_path,
        )
        results[mode] = {"path": outpath, "time": elapsed, "fps": fps}

    # ---- 清理临时文件 ----
    for f in ["temp/test_sr_audio.wav"]:
        if os.path.exists(f):
            os.remove(f)

    # ---- 结果汇总 ----
    print("\n" + "=" * 60)
    print("  结果汇总")
    print("=" * 60)
    print(f"  {'模式':12s} {'耗时':>8s} {'速度':>10s} {'输出文件'}")
    print(f"  {'─'*12} {'─'*8} {'─'*10} {'─'*50}")
    for mode in modes_to_test:
        r = results[mode]
        print(f"  {mode:12s} {r['time']:7.1f}s {r['fps']:8.1f}FPS  {os.path.basename(r['path'])}")
    print("=" * 60)

    # 如果是对比模式，额外提示
    if args.compare:
        print("\n  对比视频已生成到 test_results/ 目录:")
        for mode in modes_to_test:
            print(f"    sr_{mode}_{ts}.mp4")
        print("\n  建议并排对比播放，重点关注嘴部清晰度和牙齿细节。")

    print("  ✓ 完成!")


if __name__ == "__main__":
    main()
