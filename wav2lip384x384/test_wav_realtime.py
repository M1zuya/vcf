#!/usr/bin/env python3
"""
Wav2Lip 384×384 实时优化测试
核心策略：前置超分(Pre-SR) + GFPGAN人脸修复，从源头提升清晰度

策略对比:
  baseline     → 原版 bilinear 缩放，最模糊
  optimized    → Lanczos + 预锐化，轻度提升
  pre_sr       → 人脸裁剪后 GPU bicubic 超分再送入 Wav2Lip，输入更清晰
  gfpgan       → Wav2Lip 输出后对整张人脸做 GAN 修复，纹理细节最丰富
  pre_sr+gfpgan→ 前置超分 + GFPGAN 修复，效果最好
  hd_mouth_roi → 高清原帧保底，只融合嘴部并做轻量 FSRCNN 后置超分

用法:
  python test_wav_realtime.py --face xxx.mp4 --audio xxx.wav --mode baseline
  python test_wav_realtime.py --face xxx.mp4 --audio xxx.wav --mode optimized
  python test_wav_realtime.py --face xxx.mp4 --audio xxx.wav --mode pre_sr
  python test_wav_realtime.py --face xxx.mp4 --audio xxx.wav --mode gfpgan
  python test_wav_realtime.py --face xxx.mp4 --audio xxx.wav --mode pre_sr_gfpgan
  python test_wav_realtime.py --face xxx.mp4 --audio xxx.wav --mode hd_mouth_roi
  python test_wav_realtime.py --face xxx.mp4 --audio xxx.wav --mode compare  # 对比所有模式
"""
import os, sys, argparse, subprocess, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import audio
import face_detection
from tqdm import tqdm
from datetime import datetime

# ============================================================
# PyTorch 2.6 兼容性补丁 — 在 GFPGAN 导入前必须加载
# ============================================================
def _patch_torch_load():
    """GFPGAN/facexlib 内部使用 torch.load，PyTorch 2.6 默认 weights_only=True 导致失败"""
    orig_load = torch.load
    def patched_load(f, *args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return orig_load(f, *args, **kwargs)
    torch.load = patched_load
_patch_torch_load()

# ============================================================
# 参数
# ============================================================
parser = argparse.ArgumentParser(description="Wav2Lip 实时优化测试")
parser.add_argument("--face", type=str, required=True)
parser.add_argument("--audio", type=str, required=True)
parser.add_argument("--outfile", type=str, default=None)
parser.add_argument("--checkpoint", type=str, default="checkpoints/checkpoint_step000760000.pth")
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--mode", type=str, default="optimized",
                    choices=["baseline", "optimized", "pre_sr", "gfpgan", "pre_sr_gfpgan", "hd_mouth_roi", "compare"],
                    help="baseline=原版, optimized=Lanczos+预锐化, pre_sr=GPU前置超分, "
                         "gfpgan=GFPGAN修复, pre_sr_gfpgan=前置超分+GFPGAN, "
                         "hd_mouth_roi=高清嘴部ROI融合, compare=全部对比")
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
parser.add_argument("--pre_sr_scale", type=int, default=2, choices=[2, 3, 4],
                    help="前置超分倍数（默认2x）。人脸很小时可用3x/4x")
parser.add_argument("--gfpgan_weight", type=float, default=0.5,
                    help="GFPGAN修复强度 (0~1, 默认0.5)")
parser.add_argument("--mouth_sr", choices=["none", "fsrcnn"], default="none",
                    help="hd_mouth_roi 的嘴部后置超分；none适合实时，fsrcnn适合质量对比")
parser.add_argument("--mouth_top", type=float, default=0.50,
                    help="嘴部融合椭圆顶部相对人脸高度（默认0.50）")
parser.add_argument("--mouth_bottom", type=float, default=0.92,
                    help="嘴部融合椭圆底部相对人脸高度（默认0.92）")
parser.add_argument("--mouth_width", type=float, default=0.76,
                    help="嘴部融合椭圆相对人脸宽度（默认0.76）")
parser.add_argument("--mouth_feather", type=float, default=0.18,
                    help="嘴部融合边缘羽化比例（默认0.18）")
parser.add_argument("--temporal_strength", type=float, default=0.72,
                    help="嘴部高频因果时序稳定强度（0~0.95，默认0.72）")
parser.add_argument("--teeth_sharpen", type=float, default=0.65,
                    help="牙齿候选区域锐化强度（0~1.5，默认0.65）")

args = parser.parse_args()
args.img_size = 384

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = "cuda" if torch.cuda.is_available() else "cpu"

if os.path.isfile(args.face):
    ext = args.face.rsplit(".", 1)[-1].lower()
    if ext in ("jpg", "jpeg", "png", "bmp", "webp"):
        args.static = True

from models import Wav2Lip
mel_step_size = 16
target_fps = 25.0

# 判断当前 mode 是否需要 pre_sr / gfpgan
_use_pre_sr = args.mode in ("pre_sr", "pre_sr_gfpgan", "compare")
_use_gfpgan = args.mode in ("gfpgan", "pre_sr_gfpgan", "compare")

_mouth_sr_instance = None
_temporal_prev_pred = None
_ellipse_mask_cache = {}


# ============================================================
# 模型加载
# ============================================================
def _load(checkpoint_path):
    if device == 'cuda':
        checkpoint = torch.load(checkpoint_path, weights_only=True)
    else:
        checkpoint = torch.load(checkpoint_path, map_location=lambda s, l: s)
    return checkpoint

def load_model(path):
    model = Wav2Lip()
    checkpoint = _load(path)
    s = checkpoint["state_dict"]
    new_s = {k.replace('module.', ''): v for k, v in s.items()}
    model.load_state_dict(new_s)
    return model.to(device).eval()


# ============================================================
# 人脸检测
# ============================================================
def get_smoothened_boxes(boxes, T=5):
    for i in range(len(boxes)):
        window = boxes[len(boxes)-T:] if i+T > len(boxes) else boxes[i:i+T]
        boxes[i] = np.mean(window, axis=0)
    return boxes

def face_detect(images):
    detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D,
                                            flip_input=False, device=device)
    batch_size = args.face_det_batch_size
    while True:
        predictions = []
        try:
            for i in range(0, len(images), batch_size):
                predictions.extend(detector.get_detections_for_batch(np.array(images[i:i+batch_size])))
        except RuntimeError:
            if batch_size == 1:
                raise RuntimeError("图片太大")
            batch_size //= 2
            continue
        break
    pady1, pady2, padx1, padx2 = args.pads
    results = []
    for rect, image in zip(predictions, images):
        if rect is None:
            raise ValueError("人脸未检测到!")
        y1 = max(0, rect[1]-pady1); y2 = min(image.shape[0], rect[3]+pady2)
        x1 = max(0, rect[0]-padx1); x2 = min(image.shape[1], rect[2]+padx2)
        results.append([x1, y1, x2, y2])
    boxes = np.array(results)
    if not args.nosmooth:
        boxes = get_smoothened_boxes(boxes, T=5)
    results = [[image[y1:y2, x1:x2], (y1, y2, x1, x2)] for image, (x1, y1, x2, y2) in zip(images, boxes)]
    del detector
    return results


# ============================================================
# 后处理 — baseline (原版 v6)
# ============================================================
def postprocess_baseline(pred_384, frame, coords):
    y1, y2, x1, x2 = coords
    orig_h, orig_w = y2-y1, x2-x1
    tc, bc, lc, rc = args.cpads
    adj_h, adj_w = orig_h-tc-bc, orig_w-lc-rc
    if adj_h <= 0 or adj_w <= 0:
        adj_h, adj_w = orig_h, orig_w
        tc, bc, lc, rc = 0, 0, 0, 0
    ty1, ty2 = y1+tc, y1+tc+adj_h
    tx1, tx2 = x1+lc, x1+lc+adj_w

    p_resized = cv2.resize(pred_384.astype(np.uint8), (orig_w, orig_h))
    p_cropped = p_resized[tc:tc+adj_h, lc:lc+adj_w]
    p_cropped = feather_blend(p_cropped, frame[ty1:ty2, tx1:tx2])
    sk = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
    frame[ty1:ty2, tx1:tx2] = cv2.filter2D(p_cropped, -1, sk)
    return frame


# ============================================================
# 后处理 — optimized (Lanczos + 预锐化)
# ============================================================
def postprocess_optimized(pred_384, frame, coords):
    y1, y2, x1, x2 = coords
    orig_h, orig_w = y2-y1, x2-x1
    tc, bc, lc, rc = args.cpads
    adj_h, adj_w = orig_h-tc-bc, orig_w-lc-rc
    if adj_h <= 0 or adj_w <= 0:
        adj_h, adj_w = orig_h, orig_w
        tc, bc, lc, rc = 0, 0, 0, 0
    ty1, ty2 = y1+tc, y1+tc+adj_h
    tx1, tx2 = x1+lc, x1+lc+adj_w

    p = pred_384.astype(np.float32)
    # ① 缩小前预锐化
    subtle_kernel = np.array([[0, -0.25, 0], [-0.25, 2, -0.25], [0, -0.25, 0]], dtype=np.float32)
    p = cv2.filter2D(p, -1, subtle_kernel)
    # ② Lanczos 替代 bilinear
    p = np.clip(p, 0, 255).astype(np.uint8)
    p_resized = cv2.resize(p, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
    p_cropped = p_resized[tc:tc+adj_h, lc:lc+adj_w]
    # ③ 羽化融合
    p_cropped = feather_blend(p_cropped, frame[ty1:ty2, tx1:tx2])
    # ④ 融合后轻度锐化
    light_kernel = np.array([[0, -0.3, 0], [-0.3, 2.2, -0.3], [0, -0.3, 0]])
    frame[ty1:ty2, tx1:tx2] = cv2.filter2D(p_cropped, -1, light_kernel)
    return frame


# ============================================================
# 后处理 — 高清原帧保底 + 嘴部 ROI 超分/融合
# ============================================================
def init_mouth_sr():
    """懒加载轻量 FSRCNN x2；加载失败时自动退化为 Lanczos。"""
    global _mouth_sr_instance
    if args.mouth_sr == "none":
        return None
    if _mouth_sr_instance is not None:
        return _mouth_sr_instance

    model_path = os.path.join(os.path.dirname(__file__), "models", "FSRCNN_x2.pb")
    try:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(model_path)
        sr.setModel("fsrcnn", 2)
        _mouth_sr_instance = sr
        print(f"[MouthSR] FSRCNN x2 加载成功: {model_path}")
    except Exception as e:
        print(f"[MouthSR] FSRCNN 加载失败，退化为 Lanczos: {e}")
        _mouth_sr_instance = False
    return _mouth_sr_instance if _mouth_sr_instance is not False else None


def _soft_ellipse_mask(h, w, top, bottom, width, feather):
    """生成中心为1、边缘平滑衰减到0的椭圆蒙版。"""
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
    """只利用羽化环做温和颜色对齐，避免嘴部本身影响统计。"""
    ring = (alpha > 0.08) & (alpha < 0.55)
    if np.count_nonzero(ring) < 32:
        return generated
    gen = generated.astype(np.float32)
    ref = original.astype(np.float32)
    delta = np.mean(ref[ring], axis=0) - np.mean(gen[ring], axis=0)
    delta = np.clip(delta, -12.0, 12.0)
    return np.clip(gen + delta.reshape(1, 1, 3), 0, 255)


def _temporal_stabilize_and_enhance(pred_384):
    """
    在归一化的人脸坐标中稳定嘴部高频纹理。
    低运动区域继承上一帧细节；嘴形变化大的像素使用当前帧，避免拖影。
    """
    global _temporal_prev_pred
    current = np.clip(pred_384, 0, 255).astype(np.float32)
    h, w = current.shape[:2]

    # 所有时序与牙齿运算仅在嘴部矩形执行，避免在完整384人脸上做多次滤波。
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

    strength = float(np.clip(args.temporal_strength, 0.0, 0.95))
    if (_temporal_prev_pred is not None and
            _temporal_prev_pred.shape == roi.shape and strength > 0):
        previous = _temporal_prev_pred
        current_low = cv2.blur(roi, (5, 5))
        previous_low = cv2.blur(previous, (5, 5))
        motion = np.mean(np.abs(current_low - previous_low), axis=2)
        motion = np.clip(motion / 24.0, 0.0, 1.0)
        stable_weight = strength * (1.0 - motion) ** 2 * mouth_mask

        current_high = roi - current_low
        previous_high = previous - previous_low
        roi += (previous_high - current_high) * stable_weight[..., None]
        roi += (previous_low - current_low) * (stable_weight * 0.08)[..., None]

    # 快速牙齿候选：内嘴区域、低饱和、且比局部均值更亮。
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
        blur = cv2.blur(roi, (3, 3))
        sharpened = np.clip(roi + amount * (roi - blur), 0, 255)
        roi = sharpened * candidate[..., None] + roi * (1.0 - candidate[..., None])

    roi = np.clip(roi, 0, 255)
    _temporal_prev_pred = roi.copy()
    current[y0:y1, x0:x1] = roi
    return np.clip(current, 0, 255).astype(np.uint8)


def postprocess_hd_mouth_roi(pred_384, frame, coords):
    """
    保留高清原脸，只将 Wav2Lip 的嘴部运动融合回去。
    FSRCNN 只处理嘴部 ROI；外嘴区域注回原图高频纹理，减少塑料感。
    """
    y1, y2, x1, x2 = [int(v) for v in coords]
    frame_h, frame_w = frame.shape[:2]
    y1, y2 = max(0, y1), min(frame_h, y2)
    x1, x2 = max(0, x1), min(frame_w, x2)
    h, w = y2 - y1, x2 - x1
    if h < 8 or w < 8:
        return frame

    original = frame[y1:y2, x1:x2].astype(np.float32)
    pred = _temporal_stabilize_and_enhance(pred_384)
    generated = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LANCZOS4)

    # 只增强真正参与融合的嘴部矩形，避免整脸 SR 的延迟和身份漂移。
    sr = init_mouth_sr()
    if sr is not None:
        ph, pw = pred.shape[:2]
        sx1 = int((1.0 - args.mouth_width) * 0.5 * pw)
        sx2 = int((1.0 + args.mouth_width) * 0.5 * pw)
        sy1 = int(args.mouth_top * ph)
        sy2 = int(args.mouth_bottom * ph)
        mouth = pred[max(0, sy1):min(ph, sy2), max(0, sx1):min(pw, sx2)]
        if mouth.size:
            try:
                mouth_sr = sr.upsample(mouth)
            except Exception:
                mouth_sr = cv2.resize(mouth, None, fx=2, fy=2,
                                      interpolation=cv2.INTER_LANCZOS4)
            tx1 = int((1.0 - args.mouth_width) * 0.5 * w)
            tx2 = int((1.0 + args.mouth_width) * 0.5 * w)
            ty1 = int(args.mouth_top * h)
            ty2 = int(args.mouth_bottom * h)
            if tx2 > tx1 and ty2 > ty1:
                generated[ty1:ty2, tx1:tx2] = cv2.resize(
                    mouth_sr, (tx2 - tx1, ty2 - ty1), interpolation=cv2.INTER_LANCZOS4
                )

    alpha = _soft_ellipse_mask(
        h, w, args.mouth_top, args.mouth_bottom,
        args.mouth_width, args.mouth_feather,
    )
    generated = _color_match_boundary(generated, original, alpha)

    # 将原视频的皮肤/胡须高频细节注回外嘴区域；口腔中心不注入，防止旧嘴形重影。
    original_blur = cv2.GaussianBlur(original, (0, 0), 1.15)
    original_detail = original - original_blur
    inner = _soft_ellipse_mask(h, w, 0.58, 0.82, 0.52, 0.22)
    detail_weight = alpha * (1.0 - inner) * 0.65
    generated = np.clip(
        generated + original_detail * detail_weight[..., None], 0, 255
    )

    blended = (
        generated * alpha[..., None] + original * (1.0 - alpha[..., None])
    )
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame


# ============================================================
# GFPGAN 人脸修复
# ============================================================
_gfpgan_instance = None

def init_gfpgan(model_path, weight=0.5, device="cuda"):
    global _gfpgan_instance
    if _gfpgan_instance is not None:
        return _gfpgan_instance
    if not os.path.exists(model_path):
        print(f"[GFPGAN] 模型文件不存在: {model_path}")
        return None
    try:
        from gfpgan import GFPGANer
        _gfpgan_instance = GFPGANer(
            model_path=model_path,
            upscale=1,
            bg_upsampler=None,
            device=device,
        )
        print(f"[GFPGAN] 加载成功 (weight={weight})")
        return _gfpgan_instance
    except Exception as e:
        print(f"[GFPGAN] 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def gfpgan_enhance_face(frame, coords, gfpgan_model, weight=0.5):
    y1, y2, x1, x2 = coords
    if y1 >= y2 or x1 >= x2:
        return frame
    h, w = frame.shape[:2]
    margin_x = max(10, (x2 - x1) // 4)
    margin_y = max(10, (y2 - y1) // 4)
    ey1 = max(0, y1 - margin_y)
    ey2 = min(h, y2 + margin_y)
    ex1 = max(0, x1 - margin_x)
    ex2 = min(w, x2 + margin_x)
    face_region = frame[ey1:ey2, ex1:ex2]
    if face_region.size == 0:
        return frame
    try:
        _, _, restored_img = gfpgan_model.enhance(
            face_region, has_aligned=False, weight=weight, only_center_face=False,
        )
        if restored_img is not None:
            enhanced = restored_img
            if enhanced.shape[:2] != face_region.shape[:2]:
                enhanced = cv2.resize(enhanced, (face_region.shape[1], face_region.shape[0]),
                                      interpolation=cv2.INTER_LANCZOS4)
            frame[ey1:ey2, ex1:ex2] = enhanced
    except Exception:
        pass
    return frame


def feather_blend(p_cropped, original_patch):
    h, w = p_cropped.shape[:2]
    feather = args.feather
    rows, cols = np.arange(h), np.arange(w)
    de = np.minimum(
        np.minimum(rows[:, None], h-1-rows[:, None]),
        np.minimum(cols[None, :], w-1-cols[None, :])
    )
    mask = np.where(de < feather, de/feather, 1.0)[..., None]
    blended = p_cropped.astype(np.float32)*mask + original_patch.astype(np.float32)*(1-mask)
    return blended.astype(np.uint8)


# ============================================================
# 数据生成器 — 所有模式统一 resize 到 384
# pre_sr 的超分在 pipeline 的 GPU 张量上批量做，不在这里逐帧做
# ============================================================
def datagen(frames, mels, pre_face_det_results):
    img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []
    for i, m in enumerate(mels):
        idx = 0 if args.static else i % len(frames)
        frame_to_save = frames[idx].copy()
        if i >= len(pre_face_det_results):
            break
        face, coords = pre_face_det_results[idx].copy()
        # 统一 resize 到 384×384
        face = cv2.resize(face, (args.img_size, args.img_size))
        img_batch.append(face)
        mel_batch.append(m)
        frame_batch.append(frame_to_save)
        coords_batch.append(coords)
        if len(img_batch) >= args.wav2lip_batch_size:
            ib, mb = np.asarray(img_batch), np.asarray(mel_batch)
            im = ib.copy(); im[:, args.img_size//2:] = 0
            ib = np.concatenate((im, ib), axis=3)/255.
            mb = np.reshape(mb, [len(mb), mb.shape[1], mb.shape[2], 1])
            yield ib, mb, frame_batch, coords_batch
            img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []
    if len(img_batch) > 0:
        ib, mb = np.asarray(img_batch), np.asarray(mel_batch)
        im = ib.copy(); im[:, args.img_size//2:] = 0
        ib = np.concatenate((im, ib), axis=3)/255.
        mb = np.reshape(mb, [len(mb), mb.shape[1], mb.shape[2], 1])
        yield ib, mb, frame_batch, coords_batch


# ============================================================
# GPU 批量 bicubic 超分（在已上 GPU 的张量上操作，零额外传输）
# ============================================================
def gpu_batch_bicubic_sr(tensor_bgr, scale):
    """
    对已经在 GPU 上的 (B,3,H,W) float tensor 做 bicubic 超分。
    流程: 先 bicubic 放大 scale 倍，再 bicubic 缩回 384×384。
    全程在 GPU 上，无 CPU↔GPU 传输。
    """
    # 放大
    if scale > 1:
        tensor_bgr = F.interpolate(tensor_bgr, scale_factor=scale, mode='bicubic', align_corners=False)
    # 缩回 384
    tensor_bgr = F.interpolate(tensor_bgr, (384, 384), mode='bicubic', align_corners=False)
    return tensor_bgr.clamp(0, 255)


# ============================================================
# 主管线
# ============================================================
def run_pipeline(mode_label, full_frames, mel_chunks, pre_face_det_results, model, audio_path, outfile,
                 gfpgan_model=None, gfpgan_weight=0.5):
    global _temporal_prev_pred
    if mode_label == "hd_mouth_roi":
        _temporal_prev_pred = None
    t_start = time.time()
    frame_h, frame_w = full_frames[0].shape[:2]
    tmp_avi = f"temp/test_rt_{mode_label}.avi"
    os.makedirs("temp", exist_ok=True)

    do_pre_sr = mode_label in ("pre_sr", "pre_sr_gfpgan")
    do_gfpgan = mode_label in ("gfpgan", "pre_sr_gfpgan")

    # 后处理函数选择
    if mode_label == "baseline":
        post_fn = postprocess_baseline
    elif mode_label == "hd_mouth_roi":
        post_fn = postprocess_hd_mouth_roi
    else:
        post_fn = postprocess_optimized  # optimized / pre_sr / gfpgan / pre_sr_gfpgan

    out = cv2.VideoWriter(tmp_avi, cv2.VideoWriter_fourcc(*"DIVX"), target_fps, (frame_w, frame_h))
    gen = datagen(full_frames.copy(), mel_chunks, pre_face_det_results)

    for img_batch, mel_batch, frames, coords in tqdm(gen, desc=f"  [{mode_label}]",
                                                       total=len(mel_chunks)//args.wav2lip_batch_size+1):
        # 转 GPU tensor: (B,H,W,3) → (B,3,H,W)
        it = torch.FloatTensor(np.transpose(img_batch, (0,3,1,2))).to(device)
        mt = torch.FloatTensor(np.transpose(mel_batch, (0,3,1,2))).to(device)

        # ===== 核心优化：GPU 批量 bicubic 超分 =====
        if do_pre_sr:
            # it 范围 [0,1]，先恢复到 [0,255] 做超分，再归一化回来
            it_255 = it * 255.0
            it_255 = gpu_batch_bicubic_sr(it_255, args.pre_sr_scale)
            it = it_255 / 255.0

        with torch.no_grad():
            pred = model(mt, it)
        pred = pred.cpu().numpy().transpose(0,2,3,1)*255.

        for p, f, c in zip(pred, frames, coords):
            f = post_fn(p, f, c)
            if do_gfpgan and gfpgan_model is not None:
                f = gfpgan_enhance_face(f, c, gfpgan_model, gfpgan_weight)
            out.write(f)
    out.release()

    # ffmpeg 封装
    cmd = (f'ffmpeg -y -r {target_fps} -i {tmp_avi} -i {audio_path} '
           f'-c:v libx264 -preset fast -crf 18 -c:a aac -b:a 192k '
           f'-shortest -pix_fmt yuv420p -movflags +faststart "{outfile}"')
    subprocess.call(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(tmp_avi): os.remove(tmp_avi)

    elapsed = time.time()-t_start
    realtime_ratio = (len(mel_chunks)/target_fps)/elapsed if elapsed>0 else 0
    return elapsed, len(mel_chunks)/elapsed, realtime_ratio


# ============================================================
# main
# ============================================================
def main():
    # 读取视频帧
    if args.static:
        full_frames = [cv2.imread(args.face)]
    else:
        cap = cv2.VideoCapture(args.face)
        full_frames = []
        while True:
            ok, f = cap.read()
            if not ok: cap.release(); break
            if args.resize_factor > 1:
                f = cv2.resize(f, (f.shape[1]//args.resize_factor, f.shape[0]//args.resize_factor))
            if args.rotate: f = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)
            y1,y2,x1,x2 = args.crop
            if x2==-1: x2=f.shape[1]
            if y2==-1: y2=f.shape[0]
            f = f[y1:y2, x1:x2]
            full_frames.append(f)
        full_frames = full_frames + full_frames[::-1]

    # 人脸检测
    if args.box[0] != -1:
        y1,y2,x1,x2 = args.box
        pre_face_det_results = [[f[y1:y2,x1:x2], (y1,y2,x1,x2)] for f in full_frames]
    else:
        pre_face_det_results = face_detect(full_frames)

    # 音频
    audio_path = args.audio
    if not audio_path.endswith('.wav'):
        tmp_wav = "temp/test_rt_audio.wav"
        subprocess.call(f'ffmpeg -y -i {audio_path} -strict -2 {tmp_wav}', shell=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        audio_path = tmp_wav
    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav)
    if mel.shape[1] < mel_step_size:
        mel = np.pad(mel, ((0,0),(0,mel_step_size-mel.shape[1])), mode='edge')
    audio_duration = len(wav)/16000.0
    num_frames = max(int(round(audio_duration*target_fps)), 1)
    mel_chunks = []
    mel_idx_multiplier = 80.0/target_fps
    for i in range(num_frames):
        si = int(i*mel_idx_multiplier)
        mel_chunks.append(mel[:, si:si+mel_step_size] if si+mel_step_size<=len(mel[0]) else mel[:, len(mel[0])-mel_step_size:])

    # Wav2Lip 模型
    model = load_model(args.checkpoint)

    # GFPGAN 模型（仅在需要时加载）
    gfpgan_model = None
    if _use_gfpgan:
        gfpgan_model = init_gfpgan(
            model_path=os.path.join(os.path.dirname(__file__), "checkpoints/GFPGANv1.4.pth"),
            weight=args.gfpgan_weight,
            device=device,
        )

    if _use_pre_sr:
        print(f"[PreSR] GPU bicubic 上采样: 批量 {args.pre_sr_scale}x → 缩回 384 (零额外传输)")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("test_results", exist_ok=True)

    # 确定要运行的模式列表
    if args.mode == "compare":
        modes = ["baseline", "optimized", "pre_sr", "gfpgan", "pre_sr_gfpgan", "hd_mouth_roi"]
    else:
        modes = [args.mode]

    results = {}
    for mode in modes:
        print(f"\n{'='*50}")
        print(f"  {mode}")
        print(f"{'='*50}")
        outfile = f"test_results/rt_{mode}_{ts}.mp4" if args.outfile is None else args.outfile
        if args.mode == "compare" and args.outfile is None:
            outfile = f"test_results/rt_{mode}_{ts}.mp4"
        elapsed, fps, rt = run_pipeline(
            mode, full_frames, mel_chunks, pre_face_det_results, model, audio_path, outfile,
            gfpgan_model, args.gfpgan_weight
        )
        results[mode] = (outfile, elapsed, fps, rt)

    # 汇总
    print("\n" + "="*70)
    print(f"  {'Mode':18s} {'耗时':>8s} {'FPS':>8s} {'实时率':>8s} {'输出'}")
    print(f"  {'─'*18} {'─'*8} {'─'*8} {'─'*8} {'─'*40}")
    for mode in modes:
        f, e, fps, rt = results[mode]
        flag = "✓ 实时" if rt >= 1.0 else f"{rt:.2f}x"
        print(f"  {mode:18s} {e:7.1f}s {fps:7.1f} {flag:>8s}  {os.path.basename(f)}")
    print(f"  音频时长: {audio_duration:.2f}s")
    print("="*70)

    # 清理
    for f in ["temp/test_rt_audio.wav"]:
        if os.path.exists(f): os.remove(f)


if __name__ == "__main__":
    main()
