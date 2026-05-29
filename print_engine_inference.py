#!/usr/bin/env python3
"""打印 self.engine.inference(req) 的实际返回格式"""

import sys
import os

sys.path.insert(0, '/home/houkunchi/project/vcf')

from fish_speech_tts import get_fish_tts

print("=" * 70)
print("测试 self.engine.inference(req) 的返回格式")
print("=" * 70)

print("\n正在初始化 TTS 引擎...")
tts_engine = get_fish_tts()
print("TTS 引擎初始化完成")

test_text = "你好"

print(f"\n测试文本: {test_text}")

# 直接访问 engine 来获取原始结果
print("\n--- 现在直接调用 self.engine.inference(req) 来查看原始返回 ---")
print("-" * 70)

req = tts_engine.ServeTTSRequest(
    text=test_text,
    references=tts_engine.references,
    reference_id=None,
    format="wav",
    max_new_tokens=1024,
    chunk_length=200,
    top_p=0.7,
    repetition_penalty=1.2,
    temperature=0.7,
    streaming=True,
    use_memory_cache="on",
)

for i, result in enumerate(tts_engine.engine.inference(req)):
    print(f"\n=== 结果 #{i+1} ===")
    print(f"result 类型: {type(result)}")
    print(f"result 内容: {result}")
    print(f"result.code: {result.code}")
    print(f"result.audio 类型: {type(result.audio)}")
    print(f"result.audio 内容: {result.audio}")
    
    if hasattr(result.audio, '__len__'):
        sr, audio = result.audio
        print(f"  采样率: {sr}")
        print(f"  音频数据类型: {type(audio)}")
        print(f"  音频数据形状: {audio.shape if hasattr(audio, 'shape') else len(audio)}")
    
    print("\n" + "-" * 70)

print("\n" + "=" * 70)
print("测试完成")
print("=" * 70)