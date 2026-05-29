#!/usr/bin/env python3
"""
TTS 流式输出快速测试 - 显示每个包的时间
"""

import os
import sys
import time

os.environ['TTS_ENGINE'] = 'xtts'
os.environ['TTS_DEVICE'] = 'cuda:3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from asr_tts2 import warmup_tts_for_serve, unified_stream_tts, resample_audio_16k

print("=" * 80)
print("TTS 流式输出时间测试")
print("=" * 80)

# 预热
print("\n正在预热模型...")
warmup_tts_for_serve()
print("✓ 预热完成\n")

# 测试文本
text = "你好，这是测试。第二个句子。第三个句子在这里。"
print(f"测试文本: {text}\n")

# 流式生成
start_time = time.time()
chunk_count = 0

print("-" * 80)
print(f"{'块ID':<6} {'距上块(ms)':<15} {'音频时长(ms)':<15} {'累计时间(ms)':<15}")
print("-" * 80)

for sr, audio_chunk in unified_stream_tts(text):
    chunk_count += 1
    current_time = time.time()
    elapsed_ms = (current_time - start_time) * 1000
    
    # 重采样
    audio_16k = resample_audio_16k(audio_chunk, sr)
    duration_ms = len(audio_16k) / 16000 * 1000
    
    if chunk_count == 1:
        print(f"{chunk_count:<6} {'首包':<15} {duration_ms:<15.0f} {elapsed_ms:<15.0f}")
    else:
        # 计算与上一块的时间差（这里简化处理）
        print(f"{chunk_count:<6} {'生成中...':<15} {duration_ms:<15.0f} {elapsed_ms:<15.0f}")

total_time = time.time() - start_time
print("-" * 80)
print(f"\n✓ 完成！共 {chunk_count} 个音频块，总耗时 {total_time*1000:.0f}ms")
print("=" * 80)
