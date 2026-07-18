#!/usr/bin/env python3
"""
GFPGAN 后处理超分测试
Wav2Lip 384×384 → GFPGAN 批量修复 → 缩回融合

用法:
  python test_wav_gfpgan.py --face temp/1.mp4 --audio reference/zhongli_reference.wav --gpu 6
"""
import os, sys, argparse, subprocess, time
import numpy as np
import cv2
import torch
import audio
import face_detection
from tqdm import tqdm
from datetime import datetime
from models import Wav2Lip
from face_enhancer import FaceEnhancer

parser = argparse.ArgumentParser()
parser.add_argument("--face", required=True)
parser.add_argument("--audio", required=True)
parser.add_argument("--gpu", default="0")
parser.add_argument("--sr_weight", type=float, default=0.5, help="0=强修复 1=保留原图")
parser.add_argument("--outdir", default="test_results")
args = parser.parse_args()
args.img_size = 384

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = "cuda" if torch.cuda.is_available() else "cpu"
mel_step_size = 16
target_fps = 25.0

# 加载模型
def _load(p): return torch.load(p, weights_only=True) if device=='cuda' else torch.load(p, map_location=lambda s,l:s)

model = Wav2Lip()
s = _load("checkpoints/checkpoint_step000760000.pth")["state_dict"]
model.load_state_dict({k.replace('module.',''):v for k,v in s.items()})
model = model.to(device).eval()

enhancer = FaceEnhancer(weight=args.sr_weight, device=torch.device(device))
print(f"GFPGAN weight={args.sr_weight}")

# 人脸检测
def get_smoothened_boxes(boxes, T=5):
    for i in range(len(boxes)):
        w = boxes[len(boxes)-T:] if i+T>len(boxes) else boxes[i:i+T]
        boxes[i] = np.mean(w, axis=0)
    return boxes

def face_detect(images):
    det = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device=device)
    bs = 8
    while True:
        preds = []
        try:
            for i in range(0, len(images), bs):
                preds.extend(det.get_detections_for_batch(np.array(images[i:i+bs])))
        except RuntimeError:
            if bs==1: raise
            bs//=2; continue
        break
    results = []
    for rect, img in zip(preds, images):
        if rect is None: raise ValueError("Face not detected!")
        y1 = max(0, rect[1]); y2 = min(img.shape[0], rect[3]+5)
        x1 = max(0, rect[0]); x2 = min(img.shape[1], rect[2])
        results.append([x1, y1, x2, y2])
    boxes = np.array(results)
    boxes = get_smoothened_boxes(boxes, T=5)
    return [[img[y1:y2, x1:x2], (y1, y2, x1, x2)] for img, (x1, y1, x2, y2) in zip(images, boxes)]

# 羽化
def feather_blend(pc, op, feather=20):
    h, w = pc.shape[:2]
    rows, cols = np.arange(h), np.arange(w)
    de = np.minimum(np.minimum(rows[:,None], h-1-rows[:,None]),
                    np.minimum(cols[None,:], w-1-cols[None,:]))
    m = np.where(de<feather, de/feather, 1.0)[...,None]
    return (pc.astype(np.float32)*m + op.astype(np.float32)*(1-m)).astype(np.uint8)

# 主流程
cap = cv2.VideoCapture(args.face)
frames = []
while True:
    ok, f = cap.read()
    if not ok: cap.release(); break
    frames.append(f)
frames = frames + frames[::-1]
face_data = face_detect(frames)

# 音频
apath = args.audio
if not apath.endswith('.wav'):
    tmp = "temp/gfpgan_tmp.wav"
    subprocess.call(f'ffmpeg -y -i {apath} -strict -2 {tmp}', shell=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    apath = tmp
wav = audio.load_wav(apath, 16000)
mel = audio.melspectrogram(wav)
if mel.shape[1] < mel_step_size:
    mel = np.pad(mel, ((0,0),(0,mel_step_size-mel.shape[1])), mode='edge')
dur = len(wav)/16000.0
nf = max(int(round(dur*target_fps)), 1)
mels = []
for i in range(nf):
    si = int(i*(80.0/target_fps))
    mels.append(mel[:, si:si+mel_step_size] if si+mel_step_size<=len(mel[0]) else mel[:, len(mel[0])-mel_step_size:])

print(f"音频: {dur:.2f}s, 帧数: {nf}")

# 推理
fh, fw = frames[0].shape[:2]
ts = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---- 两个模式: with / without GFPGAN ----
for sr_mode, suffix in [(False, "none"), (True, "gfpgan")]:
    print(f"\n{'='*50}\n  [{suffix}] GFPGAN={'ON' if sr_mode else 'OFF'}\n{'='*50}")

    t0 = time.time()
    tmp_avi = f"temp/gfpgan_{suffix}.avi"
    out = cv2.VideoWriter(tmp_avi, cv2.VideoWriter_fourcc(*"DIVX"), target_fps, (fw, fh))
    os.makedirs("temp", exist_ok=True)

    ib, mb_, fb, cb = [], [], [], []
    batch_count = 0
    gfpgan_time = 0

    for i, m in enumerate(mels):
        idx = i % len(frames)
        ff = frames[idx].copy()
        fa, co = face_data[idx].copy()
        fa = cv2.resize(fa, (384, 384))
        ib.append(fa); mb_.append(m); fb.append(ff); cb.append(co)

        if len(ib) >= 8 or i == len(mels)-1:
            i2 = np.asarray(ib); m2 = np.asarray(mb_)
            im = i2.copy(); im[:,192:] = 0
            ib_in = np.concatenate((im, i2), axis=3)/255.
            mb_in = np.reshape(m2, [len(m2), m2.shape[1], m2.shape[2], 1])

            it = torch.FloatTensor(np.transpose(ib_in, (0,3,1,2))).to(device)
            mt = torch.FloatTensor(np.transpose(mb_in, (0,3,1,2))).to(device)
            with torch.no_grad():
                pred = model(mt, it)
            pred = pred.cpu().numpy().transpose(0,2,3,1)*255.

            # ---- GFPGAN 后处理 ----
            if sr_mode:
                pred_batch = pred.astype(np.uint8)
                t_gfp = time.time()
                pred_batch = enhancer.batch_enhance(pred_batch)
                torch.cuda.synchronize()
                gfpgan_time += time.time() - t_gfp
            else:
                pred_batch = pred.astype(np.uint8)

            # 后处理
            for p, f, c in zip(pred_batch, fb, cb):
                y1, y2, x1, x2 = c
                oh, ow = y2-y1, x2-x1
                tc, bc, lc, rc = 0, 0, 17, 15
                ah, aw = oh-tc-bc, ow-lc-rc
                ty1, ty2 = y1+tc, y1+tc+ah
                tx1, tx2 = x1+lc, x1+lc+aw

                pr = cv2.resize(p.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_LANCZOS4)
                pc = pr[tc:tc+ah, lc:lc+aw]
                pc = feather_blend(pc, f[ty1:ty2, tx1:tx2])
                sk = np.array([[0, -0.3, 0], [-0.3, 2.2, -0.3], [0, -0.3, 0]])
                f[ty1:ty2, tx1:tx2] = cv2.filter2D(pc, -1, sk)
                out.write(f)

            batch_count += 1
            ib, mb_, fb, cb = [], [], [], []

    out.release()

    outfile = f"{args.outdir}/gfpgan_{suffix}_{ts}.mp4"
    subprocess.call(
        f'ffmpeg -y -r {target_fps} -i {tmp_avi} -i {apath} '
        f'-c:v libx264 -preset fast -crf 18 -c:a aac -b:a 192k '
        f'-shortest -pix_fmt yuv420p -movflags +faststart "{outfile}"',
        shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(tmp_avi): os.remove(tmp_avi)

    elapsed = time.time()-t0
    fps_rate = nf/elapsed
    rt = dur/elapsed
    flag = " ✓" if rt >= 1.0 else f"{rt:.2f}x"
    print(f"  耗时: {elapsed:.1f}s, FPS: {fps_rate:.1f}, 实时: {flag}")
    if sr_mode:
        print(f"  GFPGAN耗时: {gfpgan_time:.1f}s (占比 {gfpgan_time/elapsed*100:.0f}%)")
    print(f"  输出: {outfile}")

# 清理
if os.path.exists("temp/gfpgan_tmp.wav"):
    os.remove("temp/gfpgan_tmp.wav")
