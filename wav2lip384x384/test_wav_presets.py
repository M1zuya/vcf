#!/usr/bin/env python3
"""
Wav2Lip 384×384 后处理预设对比测试
测试维度: 锐化强度 × 锐化区域 × 插值方法

用法:
  python test_wav_presets.py --face temp/1.mp4 --audio reference/zhongli_reference.wav --gpu 6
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

# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--face", required=True)
parser.add_argument("--audio", required=True)
parser.add_argument("--gpu", default="0")
parser.add_argument("--outdir", default="test_results")
parser.add_argument("--presets", default=None, help="逗号分隔的预设名, 默认全部")
args = parser.parse_args()
args.img_size = 384

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = "cuda" if torch.cuda.is_available() else "cpu"
mel_step_size = 16
target_fps = 25.0
os.makedirs(args.outdir, exist_ok=True)

# ============================================================
# 预定义预设
# ============================================================
PRESETS = {
    # ---- 锐化强度对比（全脸Lanczos） ----
    "sharpen_weak": {
        "desc": "全脸弱锐化+Lanczos",
        "kernel": [[0, -0.12, 0], [-0.12, 1.48, -0.12], [0, -0.12, 0]],
        "mouth_only": False,
    },
    "sharpen_mid": {
        "desc": "全脸中锐化+Lanczos",
        "kernel": [[0, -0.25, 0], [-0.25, 2.0, -0.25], [0, -0.25, 0]],
        "mouth_only": False,
    },
    "sharpen_strong": {
        "desc": "全脸强锐化+Lanczos",
        "kernel": [[0, -0.35, 0], [-0.35, 2.4, -0.35], [0, -0.35, 0]],
        "mouth_only": False,
    },

    # ---- 只锐化嘴部（下半脸192px） ----
    "mouth_weak": {
        "desc": "嘴部弱锐化+Lanczos",
        "kernel": [[0, -0.12, 0], [-0.12, 1.48, -0.12], [0, -0.12, 0]],
        "mouth_only": True,
    },
    "mouth_mid": {
        "desc": "嘴部中锐化+Lanczos",
        "kernel": [[0, -0.25, 0], [-0.25, 2.0, -0.25], [0, -0.25, 0]],
        "mouth_only": True,
    },
    "mouth_strong": {
        "desc": "嘴部强锐化+Lanczos",
        "kernel": [[0, -0.35, 0], [-0.35, 2.4, -0.35], [0, -0.35, 0]],
        "mouth_only": True,
    },

    # ---- 插值方法对比 ----
    "cubic_mid": {
        "desc": "全脸中锐化+CUBIC",
        "kernel": [[0, -0.25, 0], [-0.25, 2.0, -0.25], [0, -0.25, 0]],
        "mouth_only": False,
        "interpolation": cv2.INTER_CUBIC,
    },
    "bilinear_mid": {
        "desc": "全脸中锐化+BILINEAR(原版)",
        "kernel": [[0, -0.25, 0], [-0.25, 2.0, -0.25], [0, -0.25, 0]],
        "mouth_only": False,
        "interpolation": cv2.INTER_LINEAR,
    },

    # ---- 嘴部2x超采样 (384→768画布) ----
    "ssaa_weak": {
        "desc": "嘴部2×超采样+弱锐化",
        "kernel": [[0, -0.12, 0], [-0.12, 1.48, -0.12], [0, -0.12, 0]],
        "mouth_only": True,
        "supersample": 2,
    },
    "ssaa_mid": {
        "desc": "嘴部2×超采样+中锐化",
        "kernel": [[0, -0.25, 0], [-0.25, 2.0, -0.25], [0, -0.25, 0]],
        "mouth_only": True,
        "supersample": 2,
    },
    "ssaa_strong": {
        "desc": "嘴部2×超采样+强锐化",
        "kernel": [[0, -0.35, 0], [-0.35, 2.4, -0.35], [0, -0.35, 0]],
        "mouth_only": True,
        "supersample": 2,
    },
    "ssaa_mid_full": {
        "desc": "全脸2×超采样+中锐化",
        "kernel": [[0, -0.25, 0], [-0.25, 2.0, -0.25], [0, -0.25, 0]],
        "mouth_only": False,
        "supersample": 2,
    },

    # ---- 无预锐化对照组 ----
    "lanczos_only": {
        "desc": "Lanczos无预锐化",
        "kernel": None,
        "mouth_only": False,
    },
    "baseline": {
        "desc": "原版BILINEAR+后锐化",
        "kernel": None,
        "mouth_only": False,
        "interpolation": cv2.INTER_LINEAR,
        "baseline_mode": True,
    },
}


# ============================================================
def _load(ckpt):
    return torch.load(ckpt, weights_only=True) if device=='cuda' else torch.load(ckpt, map_location=lambda s,l:s)

def load_model(path):
    m = Wav2Lip()
    s = _load(path)["state_dict"]
    m.load_state_dict({k.replace('module.',''):v for k,v in s.items()})
    return m.to(device).eval()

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


def feather_blend(p_cropped, original_patch, feather=20):
    h, w = p_cropped.shape[:2]
    rows, cols = np.arange(h), np.arange(w)
    de = np.minimum(np.minimum(rows[:,None], h-1-rows[:,None]),
                    np.minimum(cols[None,:], w-1-cols[None,:]))
    m = np.where(de<feather, de/feather, 1.0)[...,None]
    return (p_cropped.astype(np.float32)*m + original_patch.astype(np.float32)*(1-m)).astype(np.uint8)


def postprocess(pred_384, frame, coords, preset):
    y1, y2, x1, x2 = coords
    oh, ow = y2-y1, x2-x1
    tc, bc, lc, rc = 0, 0, 17, 15
    ah, aw = oh-tc-bc, ow-lc-rc
    ty1, ty2 = y1+tc, y1+tc+ah
    tx1, tx2 = x1+lc, x1+lc+aw

    p = pred_384.astype(np.float32)
    interp = preset.get("interpolation", cv2.INTER_LANCZOS4)
    ssaa = preset.get("supersample", 1)  # 1=正常, 2=2x超采样

    # ---- baseline 模式 ----
    if preset.get("baseline_mode"):
        pr = cv2.resize(p.astype(np.uint8), (ow, oh))
        pc = pr[tc:tc+ah, lc:lc+aw]
        pc = feather_blend(pc, frame[ty1:ty2, tx1:tx2])
        sk = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
        frame[ty1:ty2, tx1:tx2] = cv2.filter2D(pc, -1, sk)
        return frame

    # ---- 超采样路径 ----
    if ssaa > 1 and preset.get("kernel") is not None:
        kernel = np.array(preset["kernel"], dtype=np.float32)
        mouth_only = preset.get("mouth_only", False)

        if mouth_only:
            # 只对下半脸做超采样：192×384 → 384×768 画布上锐化
            split = args.img_size // 2
            mouth = p[split:]  # (192, 384, 3)
            big_h, big_w = mouth.shape[0] * ssaa, mouth.shape[1] * ssaa
            big = cv2.resize(mouth, (big_w, big_h), interpolation=cv2.INTER_LANCZOS4)
            big = cv2.filter2D(big, -1, kernel)
            big = np.clip(big, 0, 255).astype(np.uint8)
            # 缩回嘴部目标尺寸
            mouth_target_h = oh - split  # 嘴部在目标中的高度
            mouth_back = cv2.resize(big, (ow, mouth_target_h), interpolation=cv2.INTER_LANCZOS4)
            # 拼接：上半脸直接 Lanczos + 嘴部超采样结果
            upper = cv2.resize(p[:split].astype(np.uint8), (ow, oh), interpolation=interp)
            upper[oh-mouth_target_h:] = mouth_back
            pr = upper
        else:
            # 全脸超采样
            big = cv2.resize(p, (384*ssaa, 384*ssaa), interpolation=cv2.INTER_LANCZOS4)
            big = cv2.filter2D(big, -1, kernel)
            big = np.clip(big, 0, 255).astype(np.uint8)
            pr = cv2.resize(big, (ow, oh), interpolation=cv2.INTER_LANCZOS4)

        pc = pr[tc:tc+ah, lc:lc+aw]
        pc = feather_blend(pc, frame[ty1:ty2, tx1:tx2])
        lk = np.array([[0, -0.3, 0], [-0.3, 2.2, -0.3], [0, -0.3, 0]])
        frame[ty1:ty2, tx1:tx2] = cv2.filter2D(pc, -1, lk)
        return frame

    # ---- 正常路径 (预锐化 + Lanczos) ----
    if preset.get("kernel") is not None:
        kernel = np.array(preset["kernel"], dtype=np.float32)
        if preset.get("mouth_only"):
            split = args.img_size // 2
            p[split:] = cv2.filter2D(p[split:], -1, kernel)
        else:
            p = cv2.filter2D(p, -1, kernel)

    p = np.clip(p, 0, 255).astype(np.uint8)
    pr = cv2.resize(p, (ow, oh), interpolation=interp)
    pc = pr[tc:tc+ah, lc:lc+aw]

    # ---- 羽化融合 ----
    pc = feather_blend(pc, frame[ty1:ty2, tx1:tx2])

    # ---- 融合后轻度锐化 ----
    lk = np.array([[0, -0.3, 0], [-0.3, 2.2, -0.3], [0, -0.3, 0]])
    frame[ty1:ty2, tx1:tx2] = cv2.filter2D(pc, -1, lk)
    return frame


def datagen(frames, mels, face_data):
    ib, mb_, fb, cb = [], [], [], []
    for i, m in enumerate(mels):
        idx = i % len(frames)
        ff = frames[idx].copy()
        if i >= len(face_data): break
        fa, co = face_data[idx].copy()
        fa = cv2.resize(fa, (384, 384))
        ib.append(fa); mb_.append(m); fb.append(ff); cb.append(co)
        if len(ib) >= 8:
            i2, m2 = np.asarray(ib), np.asarray(mb_)
            im = i2.copy(); im[:,192:] = 0
            yield np.concatenate((im,i2), axis=3)/255., np.reshape(m2,[len(m2),m2.shape[1],m2.shape[2],1]), fb, cb
            ib, mb_, fb, cb = [], [], [], []
    if ib:
        i2, m2 = np.asarray(ib), np.asarray(mb_)
        im = i2.copy(); im[:,192:] = 0
        yield np.concatenate((im,i2), axis=3)/255., np.reshape(m2,[len(m2),m2.shape[1],m2.shape[2],1]), fb, cb


# ============================================================
def main():
    # 读取视频
    cap = cv2.VideoCapture(args.face)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: cap.release(); break
        frames.append(f)
    frames = frames + frames[::-1]

    # 人脸检测
    face_data = face_detect(frames)

    # 音频
    apath = args.audio
    if not apath.endswith('.wav'):
        tmp = "temp/preset_tmp.wav"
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

    # 模型
    model = load_model("checkpoints/checkpoint_step000760000.pth")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 运行预设（可通过 --presets 筛选，逗号分隔）
    selected = args.presets.split(",") if getattr(args, "presets", None) else list(PRESETS.keys())
    results = {}
    for name in selected:
        if name not in PRESETS:
            print(f"  预设不存在: {name}")
            continue
        preset = PRESETS[name]
        print(f"\n{'='*50}\n  [{name}] {preset['desc']}\n{'='*50}")

        t0 = time.time()
        fh, fw = frames[0].shape[:2]
        tmp_avi = f"temp/preset_{name}.avi"
        out = cv2.VideoWriter(tmp_avi, cv2.VideoWriter_fourcc(*"DIVX"), target_fps, (fw, fh))

        gen = datagen(frames.copy(), mels, face_data)
        for ib, mb_, fb, cb in tqdm(gen, desc=f"  [{name}]", total=nf//8+1):
            it = torch.FloatTensor(np.transpose(ib,(0,3,1,2))).to(device)
            mt = torch.FloatTensor(np.transpose(mb_,(0,3,1,2))).to(device)
            with torch.no_grad():
                pred = model(mt, it)
            pred = pred.cpu().numpy().transpose(0,2,3,1)*255.
            for p, f, c in zip(pred, fb, cb):
                f = postprocess(p, f, c, preset)
                out.write(f)
        out.release()

        # ffmpeg
        outfile = f"{args.outdir}/preset_{name}_{ts}.mp4"
        subprocess.call(
            f'ffmpeg -y -r {target_fps} -i {tmp_avi} -i {apath} '
            f'-c:v libx264 -preset fast -crf 18 -c:a aac -b:a 192k '
            f'-shortest -pix_fmt yuv420p -movflags +faststart "{outfile}"',
            shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(tmp_avi): os.remove(tmp_avi)

        elapsed = time.time()-t0
        fps_rate = nf/elapsed
        rt = dur/elapsed
        results[name] = (outfile, elapsed, fps_rate, rt, preset['desc'])

    # 汇总
    print("\n" + "="*70)
    print(f"  {'Preset':18s} {'耗时':>7s} {'FPS':>7s} {'实时':>6s}  {'说明'}")
    print(f"  {'─'*18} {'─'*7} {'─'*7} {'─'*6}  {'─'*30}")
    for name in selected:
        if name not in results: continue
        f, e, fps_r, rt, desc = results[name]
        flag = " ✓" if rt >= 1.0 else f"{rt:.2f}x"
        print(f"  {name:18s} {e:6.1f}s {fps_r:6.1f} {flag:>6s}  {desc}")
    print(f"  音频: {dur:.2f}s, 目标帧数: {nf}")
    print("="*70)
    print(f"\n  全部输出: {args.outdir}/preset_*_{ts}.mp4")

    if os.path.exists("temp/preset_tmp.wav"):
        os.remove("temp/preset_tmp.wav")


if __name__ == "__main__":
    main()
