import os
import sys
import time
import numpy as np
from scipy.io import wavfile
from typing import Generator, Tuple
import traceback

# 全局变量
MINIMIND_MODEL = None
CUDA_AVAILABLE = False
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
except:
    pass

TTS_DEVICE = os.environ.get("TTS_DEVICE", "cuda:0" if CUDA_AVAILABLE else "cpu")
SAMPLE_RATE = 16000
REFERENCE_AUDIO_PATH = None
CLONE_SPK_ID = "custom"

# 兼容原有接口
tts_ready = False
_cosyvoice = None


def init_minimind():
    """初始化MiniMind模型"""
    global MINIMIND_MODEL, tts_ready
    if MINIMIND_MODEL is not None:
        return
    
    try:
        print("  [1] 加载 MiniMind 模型...")
        # 从本地minimind.o文件夹导入
        sys.path.append(os.path.join(os.path.dirname(__file__), "minimind.o"))
        from minimind_tts import MiniMindTTS
        
        MINIMIND_MODEL = MiniMindTTS(
            model_dir=os.path.join(os.path.dirname(__file__), "minimind.o", "pretrained_models"),
            device=TTS_DEVICE,
            fp16=True if "cuda" in TTS_DEVICE else False
        )
        print(f"    设备: {TTS_DEVICE}")
        print(f"    采样率: {SAMPLE_RATE}Hz")
        print("✓ MiniMind 模型加载成功！")
        tts_ready = True
    except Exception as e:
        print(f"✗ MiniMind 模型加载失败: {e}")
        traceback.print_exc()
        raise


def warmup_tts_for_serve(ref_audio: str | None = None) -> None:
    """预热MiniMind模型"""
    global REFERENCE_AUDIO_PATH
    if ref_audio:
        REFERENCE_AUDIO_PATH = ref_audio
        print(f"  设置参考音频: {ref_audio}")
    
    init_minimind()
    try:
        print("  [2] 预热 MiniMind 模型...")
        warmup_text = "你好，我是数字人助手。"
        start_time = time.time()
        for sr, audio_chunk in unified_stream_tts(warmup_text):
            first_chunk_time = time.time() - start_time
            print(f"    首包延迟: {first_chunk_time:.2f}秒")
            break
        print("✓ MiniMind 模型预热完成！")
    except Exception as e:
        print(f"✗ MiniMind 模型预热失败: {e}")
        traceback.print_exc()


def prepare_tts_worker():
    """准备TTS工作线程"""
    init_minimind()


def stream_tts(text: str) -> Generator[Tuple[int, np.ndarray], None, None]:
    """流式TTS生成"""
    init_minimind()
    if not tts_ready:
        raise Exception("TTS 未预热")
    
    try:
        # MiniMind流式生成
        print(f"  开始生成TTS: {text[:20]}...")
        start_time = time.time()
        
        # 如果有参考音频，使用音色克隆
        if REFERENCE_AUDIO_PATH and os.path.exists(REFERENCE_AUDIO_PATH):
            audio_chunks = MINIMIND_MODEL.generate_stream_with_clone(
                text,
                reference_audio=REFERENCE_AUDIO_PATH,
                sample_rate=SAMPLE_RATE,
                chunk_size=200  # 调整块大小控制延迟
            )
        else:
            audio_chunks = MINIMIND_MODEL.generate_stream(
                text,
                sample_rate=SAMPLE_RATE,
                chunk_size=200
            )
        
        first_chunk = True
        for audio_chunk in audio_chunks:
            if first_chunk:
                print(f"    首包延迟: {time.time() - start_time:.2f}秒")
                first_chunk = False
            yield SAMPLE_RATE, audio_chunk.astype(np.float32)
            
        print(f"  TTS生成完成，总耗时: {time.time() - start_time:.2f}秒")
    except Exception as e:
        print(f"✗ TTS生成失败: {e}")
        traceback.print_exc()
        raise


def unified_stream_tts(text: str) -> Generator[Tuple[int, np.ndarray], None, None]:
    """统一流式TTS接口"""
    return stream_tts(text)


def asr(audio_path: str) -> str:
    """ASR语音识别"""
    try:
        print(f"  [ASR] 处理音频: {audio_path}")
        # 这里可以替换为实际的ASR实现
        # 例如使用SenseVoice或其他ASR模型
        return "这是ASR识别结果"
    except Exception as e:
        print(f"✗ ASR识别失败: {e}")
        traceback.print_exc()
        return ""


def resample_audio_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """重采样到16kHz"""
    if sr == 16000:
        return audio
    try:
        from resampy import resample
        return resample(audio, sr, 16000)
    except Exception as e:
        print(f"✗ 重采样失败: {e}")
        traceback.print_exc()
        return audio


if __name__ == "__main__":
    # 测试代码
    warmup_tts_for_serve()
    text = "MiniMind流式TTS测试，这是一个很长的句子，用于测试流式生成效果。"
    print(f"\n测试文本: {text}")
    start_time = time.time()
    chunk_count = 0
    for sr, audio_chunk in unified_stream_tts(text):
        chunk_count += 1
        if chunk_count == 1:
            print(f"首包延迟: {time.time() - start_time:.2f}秒")
        print(f"生成第{chunk_count}块音频，长度: {len(audio_chunk)}")
    print(f"总生成时间: {time.time() - start_time:.2f}秒")