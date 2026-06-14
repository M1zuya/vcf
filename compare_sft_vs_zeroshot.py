#!/usr/bin/env python3
"""
对比测试: SFT vs Zero-Shot 性能
测量首包延迟和RTF
"""

import os
import sys
import time
import torch

# 添加路径
cosyvoice_dir = os.path.join(os.path.dirname(__file__), "CosyVoice")
sys.path.insert(0, cosyvoice_dir)
sys.path.insert(0, os.path.join(cosyvoice_dir, "third_party", "Matcha-TTS"))

from cosyvoice.cli.cosyvoice import AutoModel

# 配置
REFERENCE_AUDIO = os.path.join(os.path.dirname(__file__), "reference", "zhongli_reference.wav")
REFERENCE_TEXT = "希望你以后能够做的比我还好呦。"
TEST_TEXT = "收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐。"


def test_sft(model, text, speed=1.0):
    """测试 SFT 模型"""
    print(f"\n{'='*60}")
    print("测试 SFT 模型")
    print(f"{'='*60}")
    
    start_time = time.perf_counter()
    first_chunk_time = None
    audio_list = []
    
    output_generator = model.inference_sft(
        tts_text=text,
        spk_id='中文女',
        stream=True,
        speed=speed,
        text_frontend=False,
    )
    
    for i, output in enumerate(output_generator):
        if first_chunk_time is None:
            first_chunk_time = time.perf_counter()
        
        if isinstance(output, dict) and 'tts_speech' in output:
            audio_list.append(output['tts_speech'])
    
    end_time = time.perf_counter()
    total_time = end_time - start_time
    first_chunk_latency = (first_chunk_time - start_time) * 1000
    
    if audio_list:
        audio = torch.cat(audio_list, dim=1) if len(audio_list) > 1 else audio_list[0]
        audio_duration = audio.shape[1] / model.sample_rate
        rtf = total_time / audio_duration
        
        print(f"✓ 首包延迟: {first_chunk_latency:.0f}ms")
        print(f"✓ 总推理时间: {total_time:.2f}s")
        print(f"✓ 音频时长: {audio_duration:.2f}s")
        print(f"✓ RTF: {rtf:.3f} {'(✓ 实时)' if rtf < 1.0 else '(✗ 非实时)'}")
        print(f"✓ 生成音频块数: {len(audio_list)}")
        
        return {
            'first_chunk_latency': first_chunk_latency,
            'total_time': total_time,
            'rtf': rtf,
            'audio_duration': audio_duration,
        }
    return None


def test_zero_shot(model, text, prompt_text, prompt_wav, speed=1.0):
    """测试 Zero-Shot 模型"""
    print(f"\n{'='*60}")
    print("测试 Zero-Shot 模型")
    print(f"{'='*60}")
    
    start_time = time.perf_counter()
    first_chunk_time = None
    audio_list = []
    
    output_generator = model.inference_zero_shot(
        tts_text=text,
        prompt_text=prompt_text,
        prompt_wav=prompt_wav,
        stream=True,
        speed=speed,
        text_frontend=False,
    )
    
    for i, output in enumerate(output_generator):
        if first_chunk_time is None:
            first_chunk_time = time.perf_counter()
        
        if isinstance(output, dict) and 'tts_speech' in output:
            audio_list.append(output['tts_speech'])
    
    end_time = time.perf_counter()
    total_time = end_time - start_time
    first_chunk_latency = (first_chunk_time - start_time) * 1000
    
    if audio_list:
        audio = torch.cat(audio_list, dim=1) if len(audio_list) > 1 else audio_list[0]
        audio_duration = audio.shape[1] / model.sample_rate
        rtf = total_time / audio_duration
        
        print(f"✓ 首包延迟: {first_chunk_latency:.0f}ms")
        print(f"✓ 总推理时间: {total_time:.2f}s")
        print(f"✓ 音频时长: {audio_duration:.2f}s")
        print(f"✓ RTF: {rtf:.3f} {'(✓ 实时)' if rtf < 1.0 else '(✗ 非实时)'}")
        print(f"✓ 生成音频块数: {len(audio_list)}")
        
        return {
            'first_chunk_latency': first_chunk_latency,
            'total_time': total_time,
            'rtf': rtf,
            'audio_duration': audio_duration,
        }
    return None


def main():
    print("="*60)
    print("对比测试: SFT vs Zero-Shot")
    print("="*60)
    
    # 检查参考音频
    if not os.path.exists(REFERENCE_AUDIO):
        print(f"✗ 参考音频不存在: {REFERENCE_AUDIO}")
        return
    
    print(f"✓ 参考音频: {REFERENCE_AUDIO}")
    print(f"✓ 测试文本: {TEST_TEXT}")
    
    # 加载 SFT 模型
    print(f"\n{'='*60}")
    print("加载 SFT 模型...")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    model_sft = AutoModel(
        model_dir=os.path.join(cosyvoice_dir, "pretrained_models", "CosyVoice-300M-SFT"),
        fp16=True,
        load_jit=False,
    )
    load_time_sft = time.perf_counter() - t0
    print(f"✓ SFT 模型加载耗时: {load_time_sft:.2f}s")
    print(f"✓ 采样率: {model_sft.sample_rate}Hz")
    
    # 测试 SFT
    sft_result = test_sft(model_sft, TEST_TEXT, speed=1.0)
    
    # 清理显存
    del model_sft
    torch.cuda.empty_cache()
    
    # 加载 Zero-Shot 模型
    print(f"\n{'='*60}")
    print("加载 Zero-Shot 模型...")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    model_zs = AutoModel(
        model_dir=os.path.join(cosyvoice_dir, "pretrained_models", "CosyVoice-300M"),
        fp16=True,
        load_jit=False,
    )
    load_time_zs = time.perf_counter() - t0
    print(f"✓ Zero-Shot 模型加载耗时: {load_time_zs:.2f}s")
    print(f"✓ 采样率: {model_zs.sample_rate}Hz")
    
    # 测试 Zero-Shot
    zs_result = test_zero_shot(model_zs, TEST_TEXT, REFERENCE_TEXT, REFERENCE_AUDIO, speed=1.0)
    
    # 清理显存
    del model_zs
    torch.cuda.empty_cache()
    
    # 对比结果
    print(f"\n{'='*60}")
    print("性能对比")
    print(f"{'='*60}")
    
    if sft_result and zs_result:
        print(f"\n{'指标':<30} {'SFT':<20} {'Zero-Shot':<20} {' winner'}")
        print("-" * 80)
        
        # 首包延迟
        sft_latency = sft_result['first_chunk_latency']
        zs_latency = zs_result['first_chunk_latency']
        winner = "SFT" if sft_latency < zs_latency else "Zero-Shot"
        print(f"{'首包延迟 (ms)':<30} {sft_latency:<20.0f} {zs_latency:<20.0f} {winner}")
        
        # RTF
        sft_rtf = sft_result['rtf']
        zs_rtf = zs_result['rtf']
        winner = "SFT" if sft_rtf < zs_rtf else "Zero-Shot"
        print(f"{'RTF':<30} {sft_rtf:<20.3f} {zs_rtf:<20.3f} {winner}")
        
        # 总推理时间
        sft_time = sft_result['total_time']
        zs_time = zs_result['total_time']
        winner = "SFT" if sft_time < zs_time else "Zero-Shot"
        print(f"{'总推理时间 (s)':<30} {sft_time:<20.2f} {zs_time:<20.2f} {winner}")
        
        print("-" * 80)
        
        # 建议
        print(f"\n{'='*60}")
        print("建议:")
        if sft_latency < zs_latency:
            print("✓ SFT 模型首包延迟更低，适合对延迟敏感的场景")
        else:
            print("✓ Zero-Shot 模型首包延迟更低，适合对延迟敏感的场景")
        
        if sft_rtf < zs_rtf:
            print("✓ SFT 模型 RTF 更低，整体速度更快")
        else:
            print("✓ Zero-Shot 模型 RTF 更低，整体速度更快")
        
        print("⚠ SFT 模型无法克隆音色，Zero-Shot 可以克隆音色")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
