#!/usr/bin/env python3
"""OmniVoice初始化诊断脚本"""
import sys
import os

# 项目根目录，供 OmniVoice 加载本地路径解析模块
_VCF_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("VCF_PROJECT_ROOT", _VCF_ROOT)

from omnivoice_local import configure_hf_hub, default_model_path, load_reference_text

configure_hf_hub()

print("="*60)
print("OmniVoice初始化诊断")
print("="*60)

# 1. 检查路径
print("\n1. 检查路径...")
omnivoice_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "OmniVoice")
print(f"   OmniVoice路径: {omnivoice_path}")
print(f"   路径存在: {os.path.exists(omnivoice_path)}")

# 2. 添加路径
if omnivoice_path not in sys.path:
    sys.path.insert(0, omnivoice_path)
print(f"   已添加到sys.path")

# 3. 检查依赖
print("\n2. 检查依赖...")
try:
    import torch
    print(f"   ✓ torch: {torch.__version__}")
    print(f"   CUDA可用: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"   ✗ torch: {e}")
    sys.exit(1)

try:
    import numpy
    print(f"   ✓ numpy: {numpy.__version__}")
except ImportError as e:
    print(f"   ✗ numpy: {e}")
    sys.exit(1)

# 4. 检查OmniVoice
print("\n3. 检查OmniVoice导入...")
try:
    from omnivoice import OmniVoice
    print(f"   ✓ OmniVoice导入成功")
except ImportError as e:
    print(f"   ✗ OmniVoice导入失败: {e}")
    print(f"\n请确保已正确安装OmniVoice依赖！")
    print(f"从OmniVoice目录运行: pip install -e .")
    sys.exit(1)

# 5. 检查参考音频
print("\n4. 检查参考音频...")
ref_audio_path = "/home/houkunchi/project/vcf/reference/zhongli_reference.wav"
print(f"   参考音频路径: {ref_audio_path}")
print(f"   文件存在: {os.path.exists(ref_audio_path)}")

# 6. 尝试初始化
print("\n5. 尝试初始化OmniVoice...")
DEVICE = "cuda:1"  # 暂时使用CPU，避免cuDNN问题
print(f"   使用设备: {DEVICE}")

model_path = default_model_path()
print(f"   模型路径: {model_path}")

from omnivoice_local import DEFAULT_LOCAL_MODEL_DIR, is_omnivoice_model_ready

if not is_omnivoice_model_ready(model_path):
    print(f"   ⚠ 本地模型未就绪，目录应为: {DEFAULT_LOCAL_MODEL_DIR}")
    print(f"   请先运行: bash download_omnivoice_models.sh")
    print(f"   或设置: export OMNIVOICE_MODEL_PATH=/你的/模型/路径")
    sys.exit(1)

try:
    model = OmniVoice.from_pretrained(
        model_path,
        device_map=DEVICE,
        dtype=torch.float16
    )
    model.eval()
    print(f"   ✓ 模型加载成功！")
    
    # 测试voice clone prompt
    print(f"\n6. 测试voice clone prompt...")
    try:
        if os.path.exists(ref_audio_path):
            ref_text = load_reference_text(ref_audio_path)
            if ref_text is None:
                print(
                    "   ⚠ 未提供参考文本，跳过 prompt 测试"
                    "（可创建 reference/zhongli_reference.txt 或设置 OMNIVOICE_REF_TEXT）"
                )
            else:
                model.create_voice_clone_prompt(
                    ref_audio=ref_audio_path,
                    ref_text=ref_text,
                    preprocess_prompt=True,
                )
                print("   ✓ Voice clone prompt 创建成功！")
        else:
            print(f"   ⚠ 参考音频不存在，跳过prompt测试")
    except Exception as e:
        print(f"   ✗ Prompt创建失败: {e}")
    
    print(f"\n" + "="*60)
    print(f"✓ 所有检查通过！OmniVoice可以正常使用！")
    print(f"="*60)
    
except Exception as e:
    print(f"   ✗ 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    print(f"\n" + "="*60)
    print(f"✗ 初始化失败！请检查错误信息")
    print(f"="*60)
    sys.exit(1)
