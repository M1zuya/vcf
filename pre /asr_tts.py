from funasr import AutoModel
from funasr.utils.postprocess_utils import sentence_postprocess
import os
import sys
import io
import soundfile as sf
# 检查 CUDA 是否可用
import torch
DEVICE = "cuda:4"

print(f"ASR 使用设备: {DEVICE}")

model_dir = "iic/SenseVoiceSmall"

model = AutoModel(
    model=model_dir,
    vad_model="fsmn-vad",
    vad_kwargs={"max_single_segment_time": 30000},
    device=DEVICE,
)

def asr(audio_path):
    res = model.generate(
        input=audio_path,
        cache={},
        language="auto",
        use_itn=True,
        batch_size_s=60,
        merge_vad=True,
        merge_length_s=15,
    )
    #print(f"原始ASR返回: {res}")
    
    # 处理不同类型的返回值
    text = ""
    if isinstance(res, list) and len(res) > 0:
        if isinstance(res[0], dict) and "text" in res[0]:
            text = res[0]["text"]
        elif isinstance(res[0], (tuple, list)):
            # 如果返回的是 tuple，取第一个元素
            text = res[0][0] if len(res[0]) > 0 else ""
        else:
            text = str(res[0])
    elif isinstance(res, dict) and "text" in res:
        text = res["text"]
    else:
        text = str(res)
    
    # 清理特殊标记
    import re
    text = re.sub(r'<\|.*?\|>', '', text)  # 移除 <|EN|> 等特殊标记
    text = text.strip()
    
    print(f"处理后的ASR结果: {text}")
    return text

# 全局 Fish Speech TTS 实例
_fish_tts = None


def _get_fish_tts():
    """获取 Fish Speech TTS 实例"""
    global _fish_tts
    if _fish_tts is None:
        try:
            from fish_speech_tts import get_fish_tts
            _fish_tts = get_fish_tts()
            print("Fish Speech TTS 初始化成功")
        except ImportError as e:
            print(f"初始化 Fish Speech TTS 失败 - 缺少依赖: {e}")
            print("建议安装: pip install ormsgpack")
            _fish_tts = None
        except Exception as e:
            import traceback
            print(f"初始化 Fish Speech TTS 失败: {e}")
            traceback.print_exc()
            _fish_tts = None
    return _fish_tts


def tts(text):
    """
    TTS 函数，使用 Fish Speech
    
    Args:
        text: 要转换的文本
    
    Returns:
        (sample_rate, audio_data): 采样率和音频数据
    """
    fish_tts = _get_fish_tts()
    if not fish_tts:
        raise Exception("Fish Speech TTS 未初始化")
    return fish_tts.tts(text)
