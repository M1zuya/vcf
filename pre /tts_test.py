import time
import numpy as np
import queue
from datetime import datetime
from scipy.io import wavfile
from asr_tts2 import tts, stream_tts

text = "床前明月光，疑是地上霜，举头望明月，低头思故乡。这首诗是李白写的静夜思，非常经典"

print("=" * 60)
print("测试1: 非流式 TTS")
print("=" * 60)

start = time.time()
sr, audio_data = tts(text, use_reference=False)
total_time = time.time() - start
audio_duration = len(audio_data) / sr

print(f"文本: {text}")
print(f"耗时: {total_time:.2f}秒")
print(f"音频时长: {audio_duration:.2f}秒")
print(f"实时率: {audio_duration/total_time:.2f}倍")
wavfile.write("tts_output_normal.wav", sr, audio_data)
print(f"已保存: tts_output_normal.wav\n")

print("=" * 60)
print("测试2: 流式 TTS")
print("=" * 60)

audio_queue = queue.Queue()
start = time.time()
all_chunks = []

for sr, audio_chunk in stream_tts(text, use_reference=False):
    all_chunks.append(audio_chunk)
    audio_queue.put((len(all_chunks), audio_chunk))

total_time = time.time() - start
full_audio = np.concatenate(all_chunks)
audio_duration = len(full_audio) / sr

print(f"文本: {text}")
print(f"耗时: {total_time:.2f}秒")
print(f"音频时长: {audio_duration:.2f}秒")
print(f"实时率: {audio_duration/total_time:.2f}倍")
print(f"片段数: {len(all_chunks)}")
wavfile.write("tts_output_stream.wav", sr, full_audio)
print(f"已保存: tts_output_stream.wav")