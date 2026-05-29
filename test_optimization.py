#!/usr/bin/env python3
"""
对比测试：优化前后的流式性能
"""

import os
import sys
import time

os.environ['TTS_ENGINE'] = 'xtts'
os.environ['TTS_DEVICE'] = 'cuda:3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from asr_tts2 import warmup_tts_for_serve, unified_stream_tts, resample_audio_16k, _split_text_for_streaming

print("=" * 80)
print("XTTS-v2 流式优化对比测试")
print("=" * 80)

# 预热
print("\n[预热] 正在加载模型...")
warmup_start = time.time()
warmup_tts_for_serve()
warmup_time = time.time() - warmup_start
print(f"✓ 预热完成 (耗时: {warmup_time:.1f}s)\n")

# 测试文本
test_text = "你好，这是 XTTS-v2 的流式输出测试。我们会测试每个音频包的生成时间和延迟。通过优化分句策略，我们可以获得更多的小块，从而降低首包延迟。"

print(f"测试文本: {test_text}")
print(f"文本长度: {len(test_text)} 字符\n")

# 显示分割结果
chunks = _split_text_for_streaming(test_text, max_chunk_chars=12)
print(f"优化后分割为 {len(chunks)} 个块:")
for i, chunk in enumerate(chunks, 1):
    print(f"  块 {i}: [{len(chunk):2d}字] {chunk}")

print("\n" + "-" * 80)
print("开始流式生成测试...\n")

# 流式生成
start_time = time.time()
chunk_count = 0
prev_time = None

for sr, audio_chunk in unified_stream_tts(test_text):
    chunk_count += 1
    current_time = time.time()
    
    # 重采样到 16kHz
    audio_16k = resample_audio_16k(audio_chunk, sr)
    duration_ms = len(audio_16k) / 16000 * 1000
    
    if chunk_count == 1:
        first_chunk_delay = (current_time - start_time) * 1000
        print(f"📦 块 {chunk_count:2d}: 首包={first_chunk_delay:5.0f}ms, "
              f"时长={duration_ms:5.0f}ms, 文本长度={len(audio_chunk)}")
    else:
        interval = (current_time - prev_time) * 1000
        elapsed = (current_time - start_time) * 1000
        print(f"📦 块 {chunk_count:2d}: 间隔={interval:5.0f}ms, "
              f"累计={elapsed:6.0f}ms, 时长={duration_ms:5.0f}ms, 文本长度={len(audio_chunk)}")
    
    prev_time = current_time

total_time = (time.time() - start_time) * 1000

print("\n" + "=" * 80)
print(f"✓ 测试完成!")
print(f"  • 总块数: {chunk_count}")
print(f"  • 总耗时: {total_time:.0f}ms ({total_time/1000:.2f}s)")
print(f"  • 平均每块耗时: {total_time/chunk_count:.0f}ms")
print(f"  • 文本总长度: {len(test_text)} 字符")
print(f"  • 平均每块字符数: {len(test_text)/chunk_count:.1f} 字符")
print("=" * 80)
