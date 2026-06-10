#!/usr/bin/env python3
"""
音频突变/爆音检测脚本
分析 WAV 文件中的波形跳变、频谱异常、DC 偏移等问题
"""

import sys
import os
import numpy as np
from scipy.io import wavfile
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks

def analyze_audio(file_path):
    """分析音频文件的各项指标"""
    print(f"\n{'=' * 60}")
    print(f"分析文件: {file_path}")
    print(f"{'=' * 60}")
    
    # 读取音频
    sr, audio = wavfile.read(file_path)
    
    # 转换为 float32 [-1, 1]
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    elif audio.dtype == np.float32:
        audio = audio.astype(np.float32)
    
    # 如果是立体声，取单声道
    if len(audio.shape) > 1:
        audio = audio[:, 0]
        print(f"  ⚠ 检测到立体声，取左声道分析")
    
    duration = len(audio) / sr
    print(f"\n基本信息:")
    print(f"  采样率: {sr} Hz")
    print(f"  时长: {duration:.3f} s")
    print(f"  样本数: {len(audio)}")
    print(f"  数据类型: {audio.dtype}")
    
    # ── 1. 波形跳变检测 ──
    print(f"\n{'─' * 40}")
    print("1. 波形跳变检测")
    print(f"{'─' * 40}")
    
    diff = np.diff(audio)
    diff_threshold = 0.1  # 跳变阈值（归一化后）
    jumps = np.where(np.abs(diff) > diff_threshold)[0]
    
    if len(jumps) > 0:
        print(f"  ⚠ 检测到 {len(jumps)} 处波形跳变 (阈值={diff_threshold})")
        for i, idx in enumerate(jumps[:10]):  # 只显示前10个
            print(f"    位置 {idx}: 跳变幅度 {diff[idx]:.4f} ({idx/sr:.3f}s)")
        if len(jumps) > 10:
            print(f"    ... (还有 {len(jumps) - 10} 处)")
    else:
        print(f"  ✓ 未检测到波形跳变")
    
    # ── 2. 峰值检测（爆音）──
    print(f"\n{'─' * 40}")
    print("2. 峰值检测（爆音）")
    print(f"{'─' * 40}")
    
    peak_threshold = 0.95  # 接近满载的阈值
    peaks = np.where(np.abs(audio) > peak_threshold)[0]
    
    if len(peaks) > 0:
        print(f"  ⚠ 检测到 {len(peaks)} 个峰值点 (阈值={peak_threshold})")
        for i, idx in enumerate(peaks[:10]):
            print(f"    位置 {idx}: 峰值 {audio[idx]:.4f} ({idx/sr:.3f}s)")
        if len(peaks) > 10:
            print(f"    ... (还有 {len(peaks) - 10} 处)")
    else:
        print(f"  ✓ 未检测到异常峰值")
    
    # 全局峰值
    max_peak = np.max(np.abs(audio))
    print(f"  全局峰值: {max_peak:.4f}")
    if max_peak > 1.0:
        print(f"  ⚠ 峰值超过 1.0，可能存在裁剪/clip")
    
    # ── 3. DC 偏移检测 ──
    print(f"\n{'─' * 40}")
    print("3. DC 偏移检测")
    print(f"{'─' * 40}")
    
    dc_offset = np.mean(audio)
    print(f"  DC 偏移: {dc_offset:.6f}")
    
    if abs(dc_offset) > 0.01:
        print(f"  ⚠ DC 偏移较大，可能导致爆音")
    else:
        print(f"  ✓ DC 偏移在正常范围内")
    
    # ── 4. 频谱分析 ──
    print(f"\n{'─' * 40}")
    print("4. 频谱分析")
    print(f"{'─' * 40}")
    
    # 计算频谱
    window = np.hanning(len(audio))
    spectrum = np.abs(rfft(audio * window))
    freqs = rfftfreq(len(audio), 1/sr)
    
    # 查找高频异常（可能表示爆音）
    nyquist = sr // 2
    high_freq_start = nyquist * 0.9  # 90% 奈奎斯特频率以上
    high_freq_idx = np.where(freqs > high_freq_start)[0]
    
    if len(high_freq_idx) > 0:
        high_freq_energy = np.sum(spectrum[high_freq_idx] ** 2)
        total_energy = np.sum(spectrum ** 2)
        high_freq_ratio = high_freq_energy / total_energy
        
        print(f"  高频能量占比 (>{(high_freq_start/1000):.1f} kHz): {high_freq_ratio:.4%}")
        if high_freq_ratio > 0.01:
            print(f"  ⚠ 高频能量异常，可能存在爆音或采样率问题")
        else:
            print(f"  ✓ 高频能量正常")
    
    # ── 5. 分帧分析（检测局部异常）──
    print(f"\n{'─' * 40}")
    print("5. 分帧分析（检测局部异常）")
    print(f"{'─' * 40}")
    
    frame_size = int(0.02 * sr)  # 20ms 帧
    num_frames = len(audio) // frame_size
    
    frame_peaks = []
    frame_diffs = []
    
    for i in range(num_frames):
        frame = audio[i * frame_size:(i + 1) * frame_size]
        frame_peaks.append(np.max(np.abs(frame)))
        frame_diffs.append(np.mean(np.abs(np.diff(frame))))
    
    frame_peaks = np.array(frame_peaks)
    frame_diffs = np.array(frame_diffs)
    
    # 检测异常帧
    peak_threshold = np.mean(frame_peaks) + 3 * np.std(frame_peaks)
    diff_threshold = np.mean(frame_diffs) + 3 * np.std(frame_diffs)
    
    abnormal_peaks = np.where(frame_peaks > peak_threshold)[0]
    abnormal_diffs = np.where(frame_diffs > diff_threshold)[0]
    
    if len(abnormal_peaks) > 0:
        print(f"  ⚠ 检测到 {len(abnormal_peaks)} 个异常峰值帧")
        for idx in abnormal_peaks[:5]:
            print(f"    帧 {idx}: {idx*frame_size/sr:.3f}s - {(idx+1)*frame_size/sr:.3f}s, 峰值 {frame_peaks[idx]:.4f}")
    else:
        print(f"  ✓ 未检测到异常峰值帧")
    
    if len(abnormal_diffs) > 0:
        print(f"  ⚠ 检测到 {len(abnormal_diffs)} 个异常跳变帧")
        for idx in abnormal_diffs[:5]:
            print(f"    帧 {idx}: {idx*frame_size/sr:.3f}s - {(idx+1)*frame_size/sr:.3f}s, 平均跳变 {frame_diffs[idx]:.4f}")
    else:
        print(f"  ✓ 未检测到异常跳变帧")
    
    # ── 6. 末尾截断检测 ──
    print(f"\n{'─' * 40}")
    print("6. 末尾截断检测")
    print(f"{'─' * 40}")
    
    tail_duration = 0.1  # 检查末尾 100ms
    tail_samples = int(tail_duration * sr)
    tail_audio = audio[-tail_samples:]
    
    tail_peak = np.max(np.abs(tail_audio))
    tail_dc = np.mean(tail_audio)
    
    print(f"  末尾 {tail_duration*1000:.0f}ms 峰值: {tail_peak:.4f}")
    print(f"  末尾 {tail_duration*1000:.0f}ms DC 偏移: {tail_dc:.6f}")
    
    if tail_peak > 0.5:
        print(f"  ⚠ 末尾峰值较大，可能存在截断爆音")
    else:
        print(f"  ✓ 末尾无明显异常")
    
    # ── 总结 ──
    print(f"\n{'=' * 60}")
    print("总结")
    print(f"{'=' * 60}")
    
    issues = []
    if len(jumps) > 0:
        issues.append(f"波形跳变 ({len(jumps)} 处)")
    if len(peaks) > 0:
        issues.append(f"异常峰值 ({len(peaks)} 处)")
    if abs(dc_offset) > 0.01:
        issues.append(f"DC 偏移 ({dc_offset:.6f})")
    if len(abnormal_peaks) > 0 or len(abnormal_diffs) > 0:
        issues.append(f"局部异常帧")
    
    if issues:
        print(f"⚠ 检测到以下问题：")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print(f"✓ 未检测到明显异常")
    
    print(f"{'=' * 60}\n")
    
    return len(issues) == 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python diagnose_audio.py <wav_file>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        sys.exit(1)
    
    analyze_audio(file_path)
