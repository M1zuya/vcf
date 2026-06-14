#!/bin/bash
# 创建全新的 CosyVoice 环境并安装所有依赖

set -e  # 遇到错误立即退出

echo "=== 创建 conda 环境 ==="
conda create -n cosyvoice_new python=3.10 -y

echo "=== 激活环境 ==="
eval "$(conda shell.bash hook)"
conda activate cosyvoice_new

echo "=== 安装 PyTorch (CUDA 12.4) ==="
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

echo "=== 安装 CosyVoice 依赖 ==="
pip install modelscope addict simplejson sortedcontainers datasets soundfile librosa

echo "=== 安装 CosyVoice (从源代码) ==="
cd /home/houkunchi/project/vcf/CosyVoice
git submodule update --init --recursive
pip install -e ./third_party/Matcha-TTS
pip install -e .

echo "=== 安装额外依赖 ==="
pip install openai-whisper onnxruntime-gpu hyperpyyaml

echo "=== 测试 ==="
cd /home/houkunchi/project/vcf
python test_cosyvoice_minimal.py

echo "=== 完成 ==="
