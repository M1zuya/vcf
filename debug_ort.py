#!/usr/bin/env python3
"""Debug onnxruntime CUDA EP for CosyVoice3"""
import sys, os
sys.path.insert(0, "CosyVoice")
sys.path.insert(0, "CosyVoice/third_party/Matcha-TTS")

import torch
import onnxruntime as ort

print(f"onnxruntime: {ort.__version__}")

# Test CUDA EP
model_path = "CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/speech_tokenizer_v3.onnx"
option = ort.SessionOptions()
option.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

try:
    sess = ort.InferenceSession(model_path, sess_options=option, providers=["CUDAExecutionProvider"])
    print("CUDA EP OK")
except Exception as e:
    print(f"CUDA EP FAILED: {e}")
    # Try different settings
    try:
        ort.set_default_logger_severity(4)
        sess = ort.InferenceSession(model_path, sess_options=option, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "EXHAUSTIVE"})])
        print("CUDA EP (with options) OK")
    except Exception as e2:
        print(f"CUDA EP (with options) FAILED: {e2}")
        # Fall back to CPU
        sess = ort.InferenceSession(model_path, sess_options=option, providers=["CPUExecutionProvider"])
        print("CPU EP OK (fallback)")
