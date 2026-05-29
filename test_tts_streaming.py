#!/usr/bin/env python3
"""
TTS 流式输出性能测试 - 简化版
专注于测试每个音频包的生成时间
"""

import os
import sys
import time
import numpy as np

# 设置环境变量
os.environ['TTS_ENGINE'] = 'xtts'  # 或 'cosyvoice'
os.environ['TTS_DEVICE'] = 'cuda:3'

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from asr_tts2 import warmup_tts_for_serve, unified_stream_tts, resample_audio_16k


def test_streaming_timing(text, ref_audio=None):
    """测试流式 TTS 每个包的时间"""
    
    print("=" * 80)
    print("TTS 流式输出时间测试")
    print("=" * 80)
    print(f"引擎: {os.environ.get('TTS_ENGINE', 'xtts')}")
    print(f"设备: {os.environ.get('TTS_DEVICE', 'cuda:3')}")
    print(f"文本: {text} ({len(text)} 字符)")
    print("=" * 80)
    
    # 预热（包含模型初始化）
    print("\n[预热] 正在加载和初始化模型...")
    warmup_start = time.time()
    warmup_tts_for_serve(ref_audio)
    warmup_time = time.time() - warmup_start
    print(f"✓ 预热完成 (耗时: {warmup_time:.1f}s)\n")
    
    # 流式生成测试
    print("[测试] 开始流式生成...")
    print("-" * 80)
    
    chunk_count = 0
    prev_time = None
    total_start = time.time()
    
    for sr, audio_chunk in unified_stream_tts(text):
        chunk_count += 1
        current_time = time.time()
        
        # 重采样到 16kHz
        audio_16k = resample_audio_16k(audio_chunk, sr)
        duration_ms = len(audio_16k) / 16000 * 1000
        
        if chunk_count == 1:
            # 首包
            first_chunk_delay = (current_time - total_start) * 1000
            print(f"块 {chunk_count}: 首包延迟={first_chunk_delay:.0f}ms, "
                  f"音频时长={duration_ms:.0f}ms")
        else:
            # 后续包
            interval = (current_time - prev_time) * 1000
            elapsed = (current_time - total_start) * 1000
            print(f"块 {chunk_count}: 间隔={interval:.0f}ms, "
                  f"累计={elapsed:.0f}ms, 音频时长={duration_ms:.0f}ms")
        
        prev_time = current_time
    
    total_time = (time.time() - total_start) * 1000
    
    print("-" * 80)
    print(f"\n✓ 完成！共 {chunk_count} 个音频块，总耗时 {total_time:.0f}ms")
    print(f"  首包延迟: {(prev_time - total_start) * 1000 if chunk_count == 1 else '见上方':.0f}ms")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='TTS 流式输出时间测试')
    parser.add_argument('--engine', type=str, default='xtts', 
                       choices=['xtts', 'cosyvoice'], help='TTS 引擎')
    parser.add_argument('--device', type=str, default='cuda:3', help='GPU 设备')
    parser.add_argument('--text', type=str, default='你好，这是测试。第二个句子。第三个句子。',
                       help='测试文本')
    parser.add_argument('--ref-audio', type=str, 
                       default='/home/houkunchi/project/vcf/reference/zhongli_reference.wav',
                       help='参考音频路径')
    
    args = parser.parse_args()
    
    # 设置环境变量
    os.environ['TTS_ENGINE'] = args.engine
    os.environ['TTS_DEVICE'] = args.device
    
    # 运行测试
    test_streaming_timing(args.text, args.ref_audio)
