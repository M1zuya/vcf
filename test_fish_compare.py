"""
对比测试：真正的非流式（generate_long） vs 流式（generate_long_streaming）
"""
import sys
import os
import numpy as np
import scipy.io.wavfile as wav

# 添加项目路径
_vcf_root = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("VCF_PROJECT_ROOT", _vcf_root)
_fish_speech_root = os.path.join(_vcf_root, "fish-speech")
if _fish_speech_root not in sys.path:
    sys.path.insert(0, _fish_speech_root)

from asr_tts2 import (
    warmup_tts_for_serve,
    _fish_s2_stream_tts,
    _s2_generate_one,
    _s2_codes_to_audio,
    _TTS_SAMPLE_RATE,
)

def test_true_non_streaming(text: str, output_path: str):
    """测试真正的非流式 TTS（使用 generate_long）"""
    print(f"\n=== 真正的非流式 TTS (generate_long): {text} ===")
    
    # 使用 _s2_generate_one（真正的非流式）
    codes = _s2_generate_one(text)
    print(f"  Codes shape: {codes.shape}")
    
    # 解码为音频
    audio = _s2_codes_to_audio(codes).astype(np.float32)
    
    # 保存
    audio_int16 = (audio * 32767).astype(np.int16)
    wav.write(output_path, _TTS_SAMPLE_RATE, audio_int16)
    print(f"  保存至: {output_path}")
    print(f"  采样率: {_TTS_SAMPLE_RATE} Hz")
    print(f"  时长: {len(audio) / _TTS_SAMPLE_RATE * 1000:.1f} ms")

def test_streaming(text: str, output_path: str):
    """测试流式 TTS（使用 generate_long_streaming）"""
    print(f"\n=== 流式 TTS (generate_long_streaming): {text} ===")
    
    # 使用 _fish_s2_stream_tts（流式）
    chunks = []
    for sr, chunk in _fish_s2_stream_tts(text):
        chunks.append(chunk)
    
    # 拼接
    audio = np.concatenate(chunks) if chunks else np.array([])
    
    # 保存
    audio_int16 = (audio * 32767).astype(np.int16)
    wav.write(output_path, sr, audio_int16)
    print(f"  保存至: {output_path}")
    print(f"  采样率: {sr} Hz")
    print(f"  时长: {len(audio) / sr * 1000:.1f} ms")

def main():
    # 预热
    print("=== 预热 ===")
    warmup_tts_for_serve()
    
    # 测试文本
    test_text = "你好，我是钟离"
    
    # 输出目录
    output_dir = "/home/houkunchi/project/vcf/test_fish_output/compare"
    os.makedirs(output_dir, exist_ok=True)
    
    # 测试真正的非流式
    true_non_streaming_path = os.path.join(output_dir, "true_non_streaming.wav")
    test_true_non_streaming(test_text, true_non_streaming_path)
    
    # 测试流式
    streaming_path = os.path.join(output_dir, "streaming.wav")
    test_streaming(test_text, streaming_path)
    
    print("\n=== 完成 ===")
    print(f"真正的非流式: {true_non_streaming_path}")
    print(f"流式:          {streaming_path}")
    print("\n请对比两个文件的音质")

if __name__ == "__main__":
    main()
