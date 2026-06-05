#!/usr/bin/env python3
"""
检查 TTS 模型设备和性能问题
"""
import os
import sys

# 添加项目路径
sys.path.insert(0, "/home/houkunchi/project/vcf")

# 先检查 CUDA
import torch
print("=" * 70)
print("TTS 性能诊断")
print("=" * 70)

print(f"\n[1] CUDA 状态:")
print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA 版本: {torch.version.cuda}")
    print(f"  GPU 数量: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print(f"  ❌ CUDA 不可用！模型会在 CPU 上运行，导致极慢！")

# 检查环境变量
print(f"\n[2] 环境变量:")
print(f"  CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '未设置')}")
print(f"  TTS_DEVICE: {os.environ.get('TTS_DEVICE', '未设置')}")

# 导入模块
print(f"\n[3] 导入 TTS 模块...")
import asr_tts2

print(f"\n[4] TTS 配置:")
print(f"  TTS_DEVICE: {asr_tts2.TTS_DEVICE}")
print(f"  CUDA_AVAILABLE: {asr_tts2.CUDA_AVAILABLE}")

# 预热并检查设备
print(f"\n[5] 预热模型并检查设备...")
if not asr_tts2._tts_ready:
    print("  开始预热...")
    asr_tts2.warmup_tts_for_serve()
    
if asr_tts2._s2_model is not None:
    model_device = next(asr_tts2._s2_model.parameters()).device
    print(f"  S2 模型设备: {model_device}")
    if model_device.type == 'cpu':
        print(f"  ❌ 错误：模型在 CPU 上！")
        print(f"     解决方案：")
        print(f"     1. 检查 CUDA 是否可用")
        print(f"     2. 设置环境变量：export TTS_DEVICE=cuda:0")
        print(f"     3. 或者在代码中强制设置：TTS_DEVICE = 'cuda:0'")
else:
    print(f"  S2 模型未加载")

if asr_tts2._s2_codec is not None:
    codec_device = next(asr_tts2._s2_codec.parameters()).device
    print(f"  Codec 模型设备: {codec_device}")
    if codec_device.type == 'cpu':
        print(f"  ❌ 错误：Codec 模型在 CPU 上！")

print("\n" + "=" * 70)
print("诊断完成")
print("=" * 70)
