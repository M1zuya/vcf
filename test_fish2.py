#!/usr/bin/env python3
"""
test_fish2.py — 独立 TTS 测试脚本

每次运行创建一个独立的时间戳文件夹，里面存放：
- 每个 chunk 的单独 WAV 文件
- 每个句子的完整 WAV（拼接所有 chunk）
- 全部句子的汇总 WAV

用法:
    python test_fish2.py                          # 使用内置测试文本
    python test_fish2.py "电话号码：1-8-6-1-2-3-4-5-6-7-8"      # 自定义文本
"""

import sys
import os
import time
import argparse
from datetime import datetime

# ── 必须在导入 asr_tts2 之前设置环境变量 ──
if "TTS_ENGINE" not in os.environ:
    os.environ["TTS_ENGINE"] = "fish-s2"
if "TTS_DEVICE" not in os.environ:
    os.environ["TTS_DEVICE"] = "cuda:1"

import numpy as np
from scipy.io import wavfile
from scipy.fft import rfft, rfftfreq

from asr_tts2 import (
    unified_stream_tts, warmup_tts_for_serve, prepare_tts_worker,
    resample_audio_16k, reset_xtts_first_sentence_flag
)

# ── 路径 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(BASE_DIR, "test_fish_output")
REF_AUDIO = os.path.join(BASE_DIR, "reference", "zhongli_reference.wav")


def warmup():
    """预热 TTS 模型（与 test_main.py 一致）"""
    print("=" * 60)
    print("预热 TTS...")
    print("=" * 60)
    t0 = time.time()

    prepare_tts_worker()
    if os.path.exists(REF_AUDIO):
        warmup_tts_for_serve(REF_AUDIO)
    else:
        warmup_tts_for_serve()

    # Fish Speech S2 额外预热：生成一句话确保缓存就绪
    n = 0
    warmup_start = time.time()
    for sr, chunk in unified_stream_tts("电话号码：12345678"):
        if n == 0:
            print(f'  首包实测: {(time.time()-warmup_start)*1000:.0f}ms, 采样率: {sr}')
        n += 1
        if n >= 3:
            break

    print(f"预热完成，耗时 {time.time() - t0:.1f}s")
    print("=" * 60)


def process_sentence(text: str, out_dir: str, sentence_idx: int):
    """
    复刻 test_main.py tts_thread 的处理逻辑 + 每包延迟/RTF 记录：
    1. unified_stream_tts 流式生成
    2. 保存原始音频（44100 Hz）到 raw/ 子目录
    3. resample_audio_16k 重采样
    4. 末尾淡出
    5. 每个 chunk 单独保存为 WAV
    6. 异常时自动重试（与 test_main 一致）
    7. 记录每包延迟（句子开始→该包生成时间）和累计 RTF（耗时/音频时长）
    8. 返回拼接后的完整句子音频
    """
    OUT_SR = 16000
    SHORT_THRESHOLD_S = 0.02  # 20ms 以下视为短 chunk（需合并）
    all_chunks = []
    all_chunks_raw = []  # 保存原始音频（用于诊断）
    chunk_index = 1
    short_chunk_count = 0
    pending_audio = None   # 暂存的短 chunk（gen_sr 原始采样率）
    pending_sr = None

    print(f"\n{'─' * 40}")
    print(f"句子 #{sentence_idx}: '{text}'")
    sentence_start = time.time()
    first_chunk = True
    last_chunk_time = sentence_start
    cumul_audio_s = 0.0
    chunk_rtf_log = []  # (chunk_idx, audio_s, latency_s, interval_s, cum_rtf)

    try:
        reset_xtts_first_sentence_flag()
        for gen_sr, audio_chunk in unified_stream_tts(text):
            chunk_time = time.time()
            if first_chunk:
                print(f"  首包延迟: {chunk_time - sentence_start:.2f}s")
                first_chunk = False

            orig_samples = len(audio_chunk)
            orig_dur_s = orig_samples / gen_sr

            # ── 短 chunk 合并：暂存等待下一个 chunk ──
            if orig_dur_s < SHORT_THRESHOLD_S:
                if pending_audio is not None:
                    pending_audio = np.concatenate([pending_audio, audio_chunk])
                else:
                    pending_audio = audio_chunk.copy()
                pending_sr = gen_sr
                short_chunk_count += 1
                print(f"  ⏳ 短chunk暂存: {orig_samples} smp ({orig_dur_s*1000:.1f}ms @{gen_sr}Hz), 等待合并")
                continue

            # ── 有暂存的短 chunk：拼到当前 chunk 前面 ──
            if pending_audio is not None and pending_sr == gen_sr:
                audio_chunk = np.concatenate([pending_audio, audio_chunk])
                orig_samples = len(audio_chunk)
                orig_dur_s = orig_samples / gen_sr
                pending_audio = None
                pending_sr = None
                print(f"  🔗 已合并: 当前 chunk 变为 {orig_samples} smp ({orig_dur_s*1000:.1f}ms)")

            # ── 保存原始音频（44100 Hz）──
            raw_dir = os.path.join(out_dir, "raw")
            os.makedirs(raw_dir, exist_ok=True)
            raw_chunk_path = os.path.join(raw_dir, f"s{sentence_idx:02d}_chunk_{chunk_index:03d}_raw.wav")
            wavfile.write(raw_chunk_path, gen_sr, audio_chunk)
            all_chunks_raw.append(audio_chunk)

            # ── 重采样 ──
            audio_chunk = resample_audio_16k(audio_chunk, gen_sr)

            # ── 末尾淡出 ──
            fade_len = min(int(0.02 * OUT_SR), len(audio_chunk) // 3)
            if fade_len > 0:
                fade_env = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                audio_chunk[-fade_len:] = audio_chunk[-fade_len:] * fade_env

            # ── RTF/延迟统计 ──
            chunk_dur_s = len(audio_chunk) / OUT_SR
            cumul_audio_s += chunk_dur_s
            chunk_latency = chunk_time - sentence_start
            chunk_interval = chunk_time - last_chunk_time
            last_chunk_time = chunk_time
            cumul_rtf = chunk_latency / cumul_audio_s if cumul_audio_s > 0 else 0
            chunk_rtf_log.append((chunk_index, chunk_dur_s, chunk_latency, chunk_interval, cumul_rtf))

            interval_str = f"{chunk_interval*1000:.0f}ms" if chunk_index > 1 else "-"
            print(f"  chunk #{chunk_index:02d} | dur:{chunk_dur_s:.3f}s | 延迟:{chunk_latency:.2f}s | 间隔:{interval_str} | 累计RTF:{cumul_rtf:.2f}")

            # ── 保存单独 chunk（重采样后）──
            chunk_path = os.path.join(out_dir, f"s{sentence_idx:02d}_chunk_{chunk_index:03d}.wav")
            wavfile.write(chunk_path, OUT_SR, audio_chunk)

            all_chunks.append(audio_chunk)
            chunk_index += 1

    except Exception as e:
        print(f"  ❌ TTS生成失败: {e}")
        print(f"  🔄 重试TTS生成...")
        retry_chunk_index = chunk_index
        retry_short_count = 0
        retry_pending_audio = None
        retry_pending_sr = None

        try:
            reset_xtts_first_sentence_flag()
            for gen_sr, audio_chunk in unified_stream_tts(text):
                chunk_time = time.time()

                orig_dur_s = len(audio_chunk) / gen_sr
                if orig_dur_s < SHORT_THRESHOLD_S:
                    if retry_pending_audio is not None:
                        retry_pending_audio = np.concatenate([retry_pending_audio, audio_chunk])
                    else:
                        retry_pending_audio = audio_chunk.copy()
                    retry_pending_sr = gen_sr
                    retry_short_count += 1
                    continue

                if retry_pending_audio is not None and retry_pending_sr == gen_sr:
                    audio_chunk = np.concatenate([retry_pending_audio, audio_chunk])
                    retry_pending_audio = None
                    retry_pending_sr = None

                # 重采样 + 淡出（重试时不保留原始文件以加速）
                audio_chunk = resample_audio_16k(audio_chunk, gen_sr)
                fade_len = min(int(0.02 * OUT_SR), len(audio_chunk) // 3)
                if fade_len > 0:
                    fade_env = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                    audio_chunk[-fade_len:] = audio_chunk[-fade_len:] * fade_env

                chunk_dur_s = len(audio_chunk) / OUT_SR
                cumul_audio_s += chunk_dur_s
                chunk_latency = chunk_time - sentence_start
                chunk_interval = chunk_time - last_chunk_time
                last_chunk_time = chunk_time
                cumul_rtf = chunk_latency / cumul_audio_s if cumul_audio_s > 0 else 0
                chunk_rtf_log.append((retry_chunk_index, chunk_dur_s, chunk_latency, chunk_interval, cumul_rtf))

                interval_str = f"{chunk_interval*1000:.0f}ms" if retry_chunk_index > 1 else "-"
                print(f"  [重试] chunk #{retry_chunk_index:02d} | dur:{chunk_dur_s:.3f}s | 延迟:{chunk_latency:.2f}s | 间隔:{interval_str} | 累计RTF:{cumul_rtf:.2f}")

                chunk_path = os.path.join(out_dir, f"s{sentence_idx:02d}_chunk_{retry_chunk_index:03d}.wav")
                wavfile.write(chunk_path, OUT_SR, audio_chunk)
                all_chunks.append(audio_chunk)
                retry_chunk_index += 1

            # 重试-处理残留短chunk
            if retry_pending_audio is not None:
                audio_chunk = resample_audio_16k(retry_pending_audio, retry_pending_sr)
                fade_len = min(int(0.02 * OUT_SR), len(audio_chunk) // 3)
                if fade_len > 0:
                    fade_env = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                    audio_chunk[-fade_len:] = audio_chunk[-fade_len:] * fade_env
                chunk_path = os.path.join(out_dir, f"s{sentence_idx:02d}_chunk_{retry_chunk_index:03d}.wav")
                wavfile.write(chunk_path, OUT_SR, audio_chunk)
                all_chunks.append(audio_chunk)
                print(f"  [重试-尾] chunk #{retry_chunk_index:02d}: 末尾残留短chunk, {len(audio_chunk)}smp")
                retry_chunk_index += 1

            chunk_index = retry_chunk_index
            short_chunk_count += retry_short_count
            print(f"  ✓ 重试成功")
        except Exception as retry_e:
            print(f"  ❌ 重试也失败了: {retry_e}")
            return np.array([], dtype=np.float32)

    # ── 循环结束后，处理最后残留的短 chunk（句子末尾常见）──
    if pending_audio is not None:
        # 保存原始音频
        raw_dir = os.path.join(out_dir, "raw")
        os.makedirs(raw_dir, exist_ok=True)
        raw_chunk_path = os.path.join(raw_dir, f"s{sentence_idx:02d}_chunk_{chunk_index:03d}_raw.wav")
        wavfile.write(raw_chunk_path, pending_sr, pending_audio)
        all_chunks_raw.append(pending_audio)

        # 重采样和处理
        audio_chunk = resample_audio_16k(pending_audio, pending_sr)
        fade_len = min(int(0.02 * OUT_SR), len(audio_chunk) // 3)
        if fade_len > 0:
            fade_env = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
            audio_chunk[-fade_len:] = audio_chunk[-fade_len:] * fade_env
        dur = len(audio_chunk) / OUT_SR
        print(f"  chunk #{chunk_index:02d} (尾): {len(audio_chunk)} samples ({dur:.3f}s) [末尾残留短chunk]")
        chunk_path = os.path.join(out_dir, f"s{sentence_idx:02d}_chunk_{chunk_index:03d}.wav")
        wavfile.write(chunk_path, OUT_SR, audio_chunk)
        all_chunks.append(audio_chunk)
        chunk_index += 1

    if not all_chunks:
        print("  ⚠ 未生成任何音频")
        return np.array([], dtype=np.float32)

    elapsed = time.time() - sentence_start
    
    # ── 保存完整的原始音频（44100 Hz）──
    if all_chunks_raw:
        full_audio_raw = np.concatenate(all_chunks_raw)
        raw_dir = os.path.join(out_dir, "raw")
        raw_full_path = os.path.join(raw_dir, f"s{sentence_idx:02d}_full_raw.wav")
        wavfile.write(raw_full_path, 44100, full_audio_raw)
        print(f"  ✓ 原始音频（44100 Hz）: {raw_full_path}")
    
    full_audio = np.concatenate(all_chunks)

    # ── 句间静音（与 test_main.py 一致）──
    silence = np.zeros(int(OUT_SR * 0.2), dtype=np.float32)

    total_audio_s = len(full_audio) / OUT_SR
    final_rtf = elapsed / total_audio_s if total_audio_s > 0 else 0
    short_info = f", {short_chunk_count} 个短chunk（已与相邻chunk合并）" if short_chunk_count > 0 else ""

    print(f"  ✓ 完成: {len(all_chunks)} chunks, {total_audio_s:.3f}s音频, "
          f"耗时 {elapsed:.1f}s, 最终RTF: {final_rtf:.2f}{short_info}")

    # ── RTF 逐包汇总 ──
    if chunk_rtf_log:
        latencies = [r[2] for r in chunk_rtf_log]
        if len(chunk_rtf_log) > 1:
            intervals = [r[3] for r in chunk_rtf_log[1:]]
            avg_interval_ms = np.mean(intervals) * 1000
        else:
            avg_interval_ms = 0
        print(f"  📊 RTF统计: 首包{latencies[0]:.2f}s | 平均间隔{avg_interval_ms:.0f}ms | 最终RTF{final_rtf:.2f}")

    return np.concatenate([full_audio, silence])


def main():
    # ── 解析参数 ──
    args = sys.argv[1:]

    # 测试文本
    test_texts = [
        "电话号码：1-8-6-1-2-3-4-5-6-7-8，请拨打这个号码。日期是二零二五年六月十二日，星期四下午三点半。价格是十二点九八元，优惠后只要九点九元！问号？感叹号！还有省略号...以及括号（包含的内容）。百分之七十五点五的同学通过了考试。",
    ]
    if args:
        test_texts = [" ".join(args)]

    # ── 创建本次运行的专属文件夹 ──
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUT_ROOT, f"run_{run_ts}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"输出目录: {out_dir}")

    # ── 预热 ──
    warmup()

    # ── 逐句处理 ──
    all_audio_parts = []

    for i, text in enumerate(test_texts):
        reset_xtts_first_sentence_flag()
        audio = process_sentence(text, out_dir, i + 1)
        if len(audio) > 0:
            all_audio_parts.append(audio)
            # 保存单句汇总
            sent_path = os.path.join(out_dir, f"s{i+1:02d}_full.wav")
            wavfile.write(sent_path, 16000, audio)
            print(f"  ✓ 句子音频: {sent_path}")

    # ── 拼接所有句子，保存最终汇总 ──
    if all_audio_parts:
        full_audio = np.concatenate(all_audio_parts)
        full_path = os.path.join(out_dir, "final_all.wav")
        wavfile.write(full_path, 16000, full_audio)
        print(f"\n{'=' * 60}")
        print(f"✓ 汇总音频: {full_path}")
        print(f"  总时长: {len(full_audio)/16000:.3f}s")
        print(f"{'=' * 60}")
    else:
        print("\n⚠ 没有生成任何音频")


# ── WAV 音频诊断功能 ──────────────────────────────────────────

def diagnose_wav(wav_path: str, prev_wav: str = None, next_wav: str = None):
    """
    诊断 WAV 文件的音频质量问题，重点检测擦音问题。

    分析内容：
    1. 基本信息（采样率、时长、通道数）
    2. DC 偏移检测
    3. 峰值分析（检测削波/失真）
    4. 波形跳变检测（相邻样本差分）
    5. 高频能量分析（擦音特征）
    6. 末尾截断检测
    7. 与相邻 chunk 的拼接处分析（如果提供了 prev_wav/next_wav）

    Args:
        wav_path: 要诊断的 WAV 文件路径
        prev_wav: 前一个 chunk 的 WAV 文件路径（可选）
        next_wav: 后一个 chunk 的 WAV 文件路径（可选）
    """
    print(f"\n{'=' * 60}")
    print(f"🎧 WAV 音频诊断: {os.path.basename(wav_path)}")
    print(f"{'=' * 60}")

    if not os.path.exists(wav_path):
        print(f"❌ 文件不存在: {wav_path}")
        return

    sr, data = wavfile.read(wav_path)

    # 转换为 float32 归一化到 [-1, 1]
    if data.dtype == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        audio = data.astype(np.float32) / 2147483648.0
    else:
        audio = data.astype(np.float32)

    if len(audio.shape) > 1:
        audio = audio[:, 0]  # 取单声道

    n = len(audio)
    duration = n / sr

    print(f"\n📊 基本信息:")
    print(f"   采样率: {sr} Hz")
    print(f"   样本数: {n}")
    print(f"   时长: {duration:.3f}s ({duration*1000:.1f}ms)")

    # ── 1. DC 偏移检测 ──
    dc_offset = np.mean(audio)
    print(f"\n🔍 DC 偏移检测:")
    print(f"   平均值: {dc_offset:.6f} ({dc_offset*100:.3f}%)")
    if abs(dc_offset) > 0.01:
        print(f"   ⚠️ 警告: 存在明显的直流偏移!")
    else:
        print(f"   ✓ 正常")

    # ── 2. 峰值分析 ──
    peak = np.max(np.abs(audio))
    peak_idx = np.argmax(np.abs(audio))
    print(f"\n📈 峰值分析:")
    print(f"   峰值: {peak:.6f} ({peak*100:.2f}%)")
    print(f"   峰值位置: {peak_idx} ({peak_idx/sr*1000:.1f}ms)")

    if peak >= 0.99:
        print(f"   🔴 警告: 接近/超过 0dBFS，可能存在削波失真!")
    elif peak >= 0.95:
        print(f"   ⚠️ 警告: 峰值较高 ({peak*100:.1f}%)")
    else:
        print(f"   ✓ 正常")

    # 检测削波样本
    clip_samples = np.sum(np.abs(audio) >= 0.99)
    if clip_samples > 0:
        print(f"   🔴 削波样本数: {clip_samples} ({clip_samples/n*100:.3f}%)")

    # ── 3. 波形跳变检测 ──
    diff = np.abs(np.diff(audio))
    max_diff = np.max(diff)
    max_diff_idx = np.argmax(diff)
    mean_diff = np.mean(diff)
    std_diff = np.std(diff)

    print(f"\n⚡ 波形跳变检测 (一阶差分):")
    print(f"   最大跳变: {max_diff:.6f} ({max_diff*100:.3f}%)")
    print(f"   跳变位置: {max_diff_idx} ({max_diff_idx/sr*1000:.1f}ms)")
    print(f"   平均跳变: {mean_diff:.6f}")
    print(f"   跳变标准差: {std_diff:.6f}")

    # 异常跳变阈值
    jump_threshold = mean_diff + 5 * std_diff
    abnormal_jumps = np.sum(diff > jump_threshold)
    print(f"   异常跳变数 (>{jump_threshold:.4f}): {abnormal_jumps}")

    if abnormal_jumps > 0:
        # 找出最严重的跳变位置
        severe_jumps = np.where(diff > jump_threshold)[0]
        print(f"   🔍 严重跳变位置 (前5个):")
        for i, idx in enumerate(severe_jumps[:5]):
            print(f"      [{i+1}] 位置 {idx} ({idx/sr*1000:.1f}ms): 跳变 {diff[idx]:.4f}")
        if len(severe_jumps) > 5:
            print(f"      ... 共 {len(severe_jumps)} 处")

    # ── 4. 高频能量分析 (擦音特征) ──
    # 使用 FFT 计算频谱
    n_fft = min(2048, n)
    spectrum = np.abs(rfft(audio[:n - n % n_fft], n=n_fft))
    freqs = rfftfreq(n_fft, 1/sr)

    # 计算各频段能量
    low_energy = np.sum(spectrum[(freqs >= 100) & (freqs < 1000)]**2)
    mid_energy = np.sum(spectrum[(freqs >= 1000) & (freqs < 3000)]**2)
    high_energy = np.sum(spectrum[(freqs >= 3000) & (freqs < 8000)]**2)
    very_high_energy = np.sum(spectrum[(freqs >= 8000)]**2)
    total_energy = low_energy + mid_energy + high_energy + very_high_energy

    print(f"\n🎵 频谱分析 (擦音特征):")
    if total_energy > 0:
        print(f"   低频 (100-1kHz):  {low_energy/total_energy*100:.1f}%")
        print(f"   中频 (1-3kHz):    {mid_energy/total_energy*100:.1f}%")
        print(f"   高频 (3-8kHz):    {high_energy/total_energy*100:.1f}%  ← 擦音特征频段")
        print(f"   甚高频 (8kHz+):   {very_high_energy/total_energy*100:.1f}%")

        # 擦音判断：高频能量占比
        fricative_ratio = (high_energy + very_high_energy) / total_energy
        if fricative_ratio > 0.5:
            print(f"   🔴 高频能量占比 {fricative_ratio*100:.1f}%, 存在明显擦音特征")
        elif fricative_ratio > 0.3:
            print(f"   ⚠️ 高频能量占比较高 ({fricative_ratio*100:.1f}%), 可能有轻微擦音")
        else:
            print(f"   ✓ 高频能量正常")

    # ── 5. 末尾截断检测 ──
    tail_check_samples = min(int(0.03 * sr), n)  # 检查最后 30ms
    tail_samples = audio[-tail_check_samples:]
    tail_mean = np.mean(np.abs(tail_samples))

    print(f"\n✂️ 末尾截断检测 (最后 {tail_check_samples} 样本 / {tail_check_samples/sr*1000:.0f}ms):")
    print(f"   末尾均值: {tail_mean:.6f}")
    print(f"   末尾最大值: {np.max(np.abs(tail_samples)):.6f}")

    if tail_mean < 0.001 and np.max(np.abs(tail_samples)) < 0.01:
        print(f"   ✓ 末尾已淡出，正常")
    elif tail_mean > 0.05:
        print(f"   🔴 警告: 末尾可能存在突然截断（未淡出）!")
    else:
        print(f"   ⚠️ 末尾有残留信号，可能需要检查")

    # ── 6. 与相邻 chunk 的拼接分析 ──
    if prev_wav:
        print(f"\n🔗 与前一个 chunk 拼接分析:")
        if os.path.exists(prev_wav):
            _, prev_data = wavfile.read(prev_wav)
            if prev_data.dtype == np.int16:
                prev_audio = prev_data.astype(np.float32) / 32768.0
            else:
                prev_audio = prev_data.astype(np.float32)
            if len(prev_audio.shape) > 1:
                prev_audio = prev_audio[:, 0]

            # 拼接处的跳变
            if len(prev_audio) > 0:
                last_sample = prev_audio[-1]
                first_sample = audio[0]
                jump_at_join = abs(first_sample - last_sample)

                print(f"   前一个文件末尾值: {last_sample:.6f}")
                print(f"   当前文件起始值:   {first_sample:.6f}")
                print(f"   拼接处跳变: {jump_at_join:.6f}")

                if jump_at_join > 0.1:
                    print(f"   🔴 警告: 拼接处存在巨大跳变 ({jump_at_join*100:.1f}%)!")
                elif jump_at_join > 0.01:
                    print(f"   ⚠️ 拼接处有轻微跳变")
                else:
                    print(f"   ✓ 拼接处连续")
        else:
            print(f"   ⚠️ 前一个文件不存在: {prev_wav}")

    if next_wav:
        print(f"\n🔗 与后一个 chunk 拼接分析:")
        if os.path.exists(next_wav):
            _, next_data = wavfile.read(next_wav)
            if next_data.dtype == np.int16:
                next_audio = next_data.astype(np.float32) / 32768.0
            else:
                next_audio = next_data.astype(np.float32)
            if len(next_audio.shape) > 1:
                next_audio = next_audio[:, 0]

            # 拼接处的跳变
            if len(next_audio) > 0:
                last_sample = audio[-1]
                first_sample = next_audio[0]
                jump_at_join = abs(first_sample - last_sample)

                print(f"   当前文件末尾值: {last_sample:.6f}")
                print(f"   后一个文件起始值: {first_sample:.6f}")
                print(f"   拼接处跳变: {jump_at_join:.6f}")

                if jump_at_join > 0.1:
                    print(f"   🔴 警告: 拼接处存在巨大跳变 ({jump_at_join*100:.1f}%)!")
                elif jump_at_join > 0.01:
                    print(f"   ⚠️ 拼接处有轻微跳变")
                else:
                    print(f"   ✓ 拼接处连续")
        else:
            print(f"   ⚠️ 后一个文件不存在: {next_wav}")

    # ── 7. 整体评估 ──
    print(f"\n{'=' * 60}")
    print(f"📋 诊断总结:")
    issues = []

    if abs(dc_offset) > 0.01:
        issues.append("DC 偏移")
    if peak >= 0.99:
        issues.append("削波失真")
    if abnormal_jumps > 10:
        issues.append(f"大量异常跳变 ({abnormal_jumps} 处)")
    if fricative_ratio > 0.5 if total_energy > 0 else False:
        issues.append("高频能量过高 (擦音)")
    if tail_mean > 0.05:
        issues.append("末尾未淡出 (截断)")

    if issues:
        print(f"   发现问题: {', '.join(issues)}")
    else:
        print(f"   ✓ 未发现明显问题")
    print(f"{'=' * 60}\n")


def diagnose_wav_auto(wav_dir: str, chunk_idx: int = None, sentence_idx: int = None):
    """
    自动诊断目录下的一系列 chunk 文件。

    Args:
        wav_dir: 目录路径
        chunk_idx: 指定诊断某个 chunk（如 5）
        sentence_idx: 指定诊断某个句子（如 3）
    """
    import glob

    # 找出所有 chunk 文件
    pattern = os.path.join(wav_dir, "s*_chunk_*.wav")
    chunks = sorted(glob.glob(pattern))

    if not chunks:
        print(f"❌ 在 {wav_dir} 中未找到 chunk 文件")
        return

    print(f"找到 {len(chunks)} 个 chunk 文件")

    for i, chunk_path in enumerate(chunks):
        basename = os.path.basename(chunk_path)

        # 过滤指定句子
        if sentence_idx is not None:
            # 从文件名提取句子编号 s03_chunk_005.wav
            parts = basename.split("_")
            if not parts:
                continue
            sent_num = int(parts[0][1:])
            if sent_num != sentence_idx:
                continue

        # 过滤指定 chunk
        if chunk_idx is not None:
            parts = basename.split("_")
            if len(parts) >= 2:
                chunk_num = int(parts[-1].replace(".wav", ""))
                if chunk_num != chunk_idx:
                    continue

        # 确定相邻文件
        prev_wav = chunks[i - 1] if i > 0 else None
        next_wav = chunks[i + 1] if i < len(chunks) - 1 else None

        diagnose_wav(chunk_path, prev_wav, next_wav)


# ── 主程序入口 ──────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="TTS 测试脚本")
    parser.add_argument("--diagnose", "-d", type=str, metavar="WAV_PATH",
                        help="诊断指定的 WAV 文件")
    parser.add_argument("--diagnose-dir", type=str, metavar="DIR",
                        help="诊断目录下所有 chunk 文件")
    parser.add_argument("--chunk", "-c", type=int, metavar="N",
                        help="配合 --diagnose-dir，指定 chunk 编号")
    parser.add_argument("--sentence", "-s", type=int, metavar="N",
                        help="配合 --diagnose-dir，指定句子编号")
    parser.add_argument("text", nargs="*", help="测试文本")

    args = parser.parse_args()

    # 诊断模式
    if args.diagnose:
        diagnose_wav(args.diagnose)
        sys.exit(0)

    if args.diagnose_dir:
        diagnose_wav_auto(args.diagnose_dir, args.chunk, args.sentence)
        sys.exit(0)

    # 正常运行 TTS 测试
    main()
