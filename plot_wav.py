#!/usr/bin/env python3
"""
WAV 文件可视化脚本：波形图、频谱图、跳变检测
"""

import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from pathlib import Path
import sys

def plot_wav_analysis(file_path: str, output_path: str = None):
    """生成 WAV 文件的综合可视化图表"""
    
    # 读取 WAV 文件
    sample_rate, audio_data = wav.read(file_path)
    
    # 转换到 float32 归一化
    if audio_data.dtype == np.int16:
        audio = audio_data.astype(np.float32) / 32768.0
    elif audio_data.dtype == np.int32:
        audio = audio_data.astype(np.float32) / 2147483648.0
    elif audio_data.dtype == np.float32:
        audio = audio_data.astype(np.float32)
    else:
        audio = audio_data.astype(np.float32)
    
    # 确保是单声道
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    # 计算时间轴
    time_axis = np.arange(len(audio)) / sample_rate
    
    # 计算差分（跳变检测）
    diff = np.diff(audio)
    diff_abs = np.abs(diff)
    diff_mean = diff_abs.mean()
    diff_std = diff_abs.std()
    jump_threshold = diff_mean + 3 * diff_std
    jump_indices = np.where(diff_abs > jump_threshold)[0]
    
    # 创建图表
    fig, axes = plt.subplots(4, 1, figsize=(15, 12))
    fig.suptitle(f'WAV 文件分析: {Path(file_path).name}', fontsize=16, fontweight='bold')
    
    # 1. 完整波形图
    ax1 = axes[0]
    ax1.plot(time_axis, audio, linewidth=0.5, color='blue', alpha=0.7)
    ax1.set_xlabel('时间 (秒)')
    ax1.set_ylabel('振幅')
    ax1.set_title('完整波形')
    ax1.grid(True, alpha=0.3)
    
    # 标记跳变位置
    if len(jump_indices) > 0:
        jump_times = time_axis[jump_indices]
        jump_values = audio[jump_indices]
        ax1.scatter(jump_times, jump_values, color='red', s=10, alpha=0.5, label=f'跳变 ({len(jump_indices)} 个)')
        ax1.legend()
    
    # 2. 放大查看开头部分（前 100ms）
    ax2 = axes[1]
    zoom_samples = int(0.1 * sample_rate)  # 前 100ms
    ax2.plot(time_axis[:zoom_samples], audio[:zoom_samples], linewidth=1, color='green')
    ax2.set_xlabel('时间 (秒)')
    ax2.set_ylabel('振幅')
    ax2.set_title('开头部分 (前 100ms) - 检查边界效应')
    ax2.grid(True, alpha=0.3)
    
    # 3. 放大查看跳变周围的区域
    ax3 = axes[2]
    if len(jump_indices) > 0:
        # 选择前 5 个跳变，每个跳变前后各显示 50 个样本
        context = 50
        for i, jump_idx in enumerate(jump_indices[:5]):
            start = max(0, jump_idx - context)
            end = min(len(audio), jump_idx + context + 1)
            context_time = time_axis[start:end]
            context_audio = audio[start:end]
            ax3.plot(context_time, context_audio, label=f'跳变 {i+1} (样本 {jump_idx})', alpha=0.7)
        
        ax3.set_xlabel('时间 (秒)')
        ax3.set_ylabel('振幅')
        ax3.set_title('跳变周围波形 (前 5 个跳变)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, '未检测到跳变', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('跳变周围波形 (无跳变)')
    
    # 4. 频谱图
    ax4 = axes[3]
    from scipy.signal import stft
    frequencies, times, Zxx = stft(audio, fs=sample_rate, nperseg=1024, noverlap=512)
    spectrogram = np.abs(Zxx)
    spectrogram_db = 20 * np.log10(spectrogram + 1e-10)
    
    im = ax4.imshow(spectrogram_db, aspect='auto', origin='lower',
                     extent=[times.min(), times.max(), frequencies.min(), frequencies.max()])
    ax4.set_xlabel('时间 (秒)')
    ax4.set_ylabel('频率 (Hz)')
    ax4.set_title('频谱图 (STFT)')
    plt.colorbar(im, ax=ax4, label='幅度 (dB)')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存或显示
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ 图表已保存到: {output_path}")
    else:
        output_path = Path(file_path).stem + '_analysis.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ 图表已保存到: {output_path}")
    
    plt.close()
    
    return output_path

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python plot_wav.py <wav_file_path> [output_path]")
        print("示例: python plot_wav.py /home/houkunchi/project/vcf/test_fish_output/run_20260610_095301/s02_chunk_002.wav")
        sys.exit(1)
    
    wav_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    plot_wav_analysis(wav_path, output_path)
    print("✓ 分析完成!")
