#!/usr/bin/env python3
"""
脸部超分辨率增强模块
直接加载 GFPGAN 模型做修复/增强，绕过 FaceRestoreHelper 的人脸检测下载依赖

支持三种集成模式：
  - pre:   Wav2Lip 输入前增强（人脸裁剪后 → GFPGAN增强 → feed模型）
  - post:  Wav2Lip 输出后增强（模型输出 → GFPGAN修复 → 缩回融合）
  - both:  双阶段增强

用法:
  enhancer = FaceEnhancer(device="cuda:0")
  enhanced = enhancer.enhance(face_bgr)
"""
import os
import cv2
import numpy as np
import torch

# basicsr 提供的工具函数（不依赖 facexlib 下载）
from basicsr.utils import img2tensor, tensor2img
from torchvision.transforms.functional import normalize

# GFPGAN 模型架构（本地代码，不触发下载）
from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean

CHK_ROOT = os.path.dirname(os.path.abspath(__file__))


class FaceEnhancer:
    """
    轻量 GFPGAN 人脸增强器（无需额外的 face detection 模型下载）

    参数:
        model_path:      GFPGAN 权重路径
        weight:          人脸保留权重 (0=纯修复, 1=纯保留, 默认0.5)
        face_size:       模型内部处理尺寸 (默认512)
        device:          torch device
    """

    def __init__(
        self,
        model_path: str = None,
        weight: float = 0.5,
        face_size: int = 512,
        channel_multiplier: int = 2,
        device=None,
    ):
        if model_path is None:
            model_path = os.path.join(CHK_ROOT, "checkpoints", "GFPGANv1.4.pth")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"GFPGAN 权重未找到: {model_path}")

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[FaceEnhancer] 加载 GFPGAN, device={device}, weight={weight}, face_size={face_size}")

        # ---- 初始化 GFPGAN 模型 ----
        self.gfpgan = GFPGANv1Clean(
            out_size=face_size,
            num_style_feat=512,
            channel_multiplier=channel_multiplier,
            decoder_load_path=None,
            fix_decoder=False,
            num_mlp=8,
            input_is_latent=True,
            different_w=True,
            narrow=1,
            sft_half=True,
        )

        # ---- 加载权重 ----
        checkpoint = torch.load(model_path, map_location=device)
        keyname = 'params_ema' if 'params_ema' in checkpoint else 'params'
        self.gfpgan.load_state_dict(checkpoint[keyname], strict=True)
        self.gfpgan.eval()
        self.gfpgan = self.gfpgan.to(device)

        self.weight = weight
        self.face_size = face_size
        self.device = device
        print(f"[FaceEnhancer] 加载完成 ✓")

    @torch.no_grad()
    def enhance(self, face_bgr: np.ndarray) -> np.ndarray:
        """
        对单张裁剪好的人脸图像做增强

        参数:
            face_bgr:  BGR 格式人脸图像 (H, W, 3)，已经是对齐/裁剪的人脸

        返回:
            增强后的 BGR 人脸图像，大小与输入一致
        """
        if face_bgr is None or face_bgr.size == 0:
            return face_bgr

        h, w = face_bgr.shape[:2]

        # ---- Step 1: resize 到模型尺寸 ----
        face_resized = cv2.resize(face_bgr, (self.face_size, self.face_size))

        # ---- Step 2: 转 tensor + normalize ----
        face_t = img2tensor(face_resized / 255., bgr2rgb=True, float32=True)
        normalize(face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        face_t = face_t.unsqueeze(0).to(self.device)

        # ---- Step 3: GFPGAN 推理 ----
        try:
            output = self.gfpgan(face_t, return_rgb=False, weight=self.weight)[0]
            restored = tensor2img(output.squeeze(0), rgb2bgr=True, min_max=(-1, 1))
        except RuntimeError as e:
            print(f"[FaceEnhancer] 推理失败: {e}, 返回原图")
            return face_bgr

        restored = restored.astype('uint8')

        # ---- Step 4: 缩回原始尺寸 ----
        if restored.shape[:2] != (h, w):
            restored = cv2.resize(restored, (w, h), interpolation=cv2.INTER_LANCZOS4)

        return restored

    @torch.no_grad()
    def batch_enhance(self, face_batch: np.ndarray) -> np.ndarray:
        """
        批量增强多张人脸（GPU 并行，大幅提升吞吐）

        参数:
            face_batch:  (B, H, W, 3) BGR 人脸数组，所有人脸尺寸必须相同

        返回:
            (B, H, W, 3) 增强后的人脸数组
        """
        B, h, w, _ = face_batch.shape

        # ---- Step 1: 批量 resize + 转 tensor ----
        faces_512 = np.stack([
            cv2.resize(f, (self.face_size, self.face_size)) for f in face_batch
        ], axis=0)  # (B, 512, 512, 3)

        # BGR→RGB + HWC→CHW + normalize (手写batch版本，basicsr的img2tensor不支持batch维度)
        faces_rgb = faces_512[:, :, :, ::-1]  # BGR→RGB
        faces_t = torch.from_numpy(faces_rgb.astype(np.float32) / 255.)  # (B,H,W,C)
        faces_t = faces_t.permute(0, 3, 1, 2).contiguous().to(self.device)  # (B,3,512,512)
        normalize(faces_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        # normalize(inplace) 可能破坏连续性，强制 contiguous
        faces_t = faces_t.contiguous()

        # ---- Step 2: GFPGAN 批量推理 ----
        try:
            output = self.gfpgan(faces_t, return_rgb=False, weight=self.weight)
            # output = (restored_faces_tensor, ...), faces shape: (B, 3, 512, 512)
            output_tensor = output[0]  # (B, 3, 512, 512)
        except RuntimeError as e:
            print(f"[FaceEnhancer] 批量推理失败: {e}, 返回原图")
            return face_batch

        # ---- Step 3: 批量转回 numpy ----
        # (B, 3, 512, 512) → (B, 512, 512, 3) BGR
        output_tensor = output_tensor.detach().cpu().float()
        output_tensor = output_tensor.permute(0, 2, 3, 1)  # (B, 512, 512, 3)
        output_tensor = output_tensor[:, :, :, [2, 1, 0]]  # RGB → BGR
        output_tensor = (output_tensor + 1.0) / 2.0 * 255.0
        output_tensor = output_tensor.clamp(0, 255)
        output_np = output_tensor.numpy().astype('uint8')  # (B, 512, 512, 3)

        # ---- Step 4: 批量缩回原始尺寸 ----
        if (self.face_size, self.face_size) != (h, w):
            output_np = np.stack([
                cv2.resize(f, (w, h), interpolation=cv2.INTER_LANCZOS4)
                for f in output_np
            ], axis=0)

        return output_np


def build_default_enhancer(gpu_id: int = 0, weight: float = 0.5) -> FaceEnhancer:
    """构建默认配置的增强器"""
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    return FaceEnhancer(weight=weight, device=device)


# ============================================================
# 自我测试
# ============================================================
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="输入人脸图片路径")
    ap.add_argument("--output", default="enhanced_face.png")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--weight", type=float, default=0.5)
    args = ap.parse_args()

    enhancer = FaceEnhancer(
        weight=args.weight,
        device=torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    )

    img = cv2.imread(args.input)
    if img is None:
        raise FileNotFoundError(f"无法读取: {args.input}")
    print(f"输入: {img.shape[1]}×{img.shape[0]}")

    enhanced = enhancer.enhance(img)
    cv2.imwrite(args.output, enhanced)
    print(f"输出: {enhanced.shape[1]}×{enhanced.shape[0]}, 已保存到 {args.output}")
