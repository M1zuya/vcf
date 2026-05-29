#!/usr/bin/env python3
"""
Fish Speech 直接推理脚本
可以在 fish-speech conda 环境中直接运行，不需要启动 API 服务器
"""

import os
import sys
import gc
import queue
import numpy as np
import torch
from scipy.io import wavfile

# 确保 fish-speech 在路径中
FISH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fish-speech")
if FISH_DIR not in sys.path:
    sys.path.insert(0, FISH_DIR)
os.chdir(FISH_DIR)

from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.dac.inference import load_model as load_decoder_model
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from fish_speech.utils.schema import ServeTTSRequest, ServeReferenceAudio
from fish_speech.utils.file import audio_to_bytes, read_ref_text


class FishSpeechInference:
    """Fish Speech 直接推理类"""
    
    def __init__(
        self,
        llama_checkpoint_path: str = "checkpoints/s2-pro",
        decoder_checkpoint_path: str = "checkpoints/s2-pro/codec.pth",
        decoder_config_name: str = "modded_dac_vq",
        device: str = None,  # 默认使用环境变量 FISH_DEVICE
        half: bool = False,
        compile: bool = False,
    ):
        # 默认使用环境变量指定的设备
        if device is None:
            device = os.environ.get("FISH_DEVICE", "cuda:2")
        
        self.llama_checkpoint_path = llama_checkpoint_path
        self.decoder_checkpoint_path = decoder_checkpoint_path
        self.decoder_config_name = decoder_config_name
        self.device = device
        self.half = half
        self.compile = compile
        
        self.model_manager = None
        self.engine = None
        
    def load_models(self):
        """加载模型"""
        print("正在加载模型...")
        
        # 检查设备
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            print("CUDA 不可用，切换到 CPU")
            self.device = "cpu"
        
        print(f"使用设备: {self.device}")
        
        try:
            # 简化版，直接加载模型（参考 ModelManager）
            precision = torch.half if self.half else torch.bfloat16
            
            # 加载 Llama 队列
            self.llama_queue = launch_thread_safe_queue(
                checkpoint_path=self.llama_checkpoint_path,
                device=self.device,
                precision=precision,
                compile=self.compile,
            )
            print("LLama 模型加载成功")
            
            # 加载解码器
            self.decoder_model = load_decoder_model(
                config_name=self.decoder_config_name,
                checkpoint_path=self.decoder_checkpoint_path,
                device=self.device,
            )
            print("解码器加载成功")
            
            # 创建推理引擎
            self.engine = TTSInferenceEngine(
                llama_queue=self.llama_queue,
                decoder_model=self.decoder_model,
                precision=precision,
                compile=self.compile,
            )
            print("推理引擎创建成功")
            
            return True
        except Exception as e:
            print(f"加载模型失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def tts(
        self,
        text: str,
        reference_audio: str = None,
        reference_text: str = None,
        temperature: float = 0.7,
        top_p: float = 0.7,
        repetition_penalty: float = 1.2,
        max_new_tokens: int = 1024,
        chunk_length: int = 200,
    ):
        """
        文本到语音转换
        
        Returns:
            (sample_rate, audio_data)
        """
        if not self.engine:
            if not self.load_models():
                raise Exception("模型加载失败")
        
        print(f"生成文本: {text}")
        
        # 准备参考音频
        references = []
        if reference_audio and os.path.exists(reference_audio):
            try:
                ref_audio_bytes = audio_to_bytes(reference_audio)
                ref_text_str = read_ref_text(reference_text) if reference_text else ""
                references = [
                    ServeReferenceAudio(
                        audio=ref_audio_bytes,
                        text=ref_text_str
                    )
                ]
                print(f"已加载参考音频: {reference_audio}")
            except Exception as e:
                print(f"加载参考音频失败: {e}")
        
        # 创建请求
        req = ServeTTSRequest(
            text=text,
            references=references,
            reference_id=None,
            format="wav",
            max_new_tokens=max_new_tokens,
            chunk_length=chunk_length,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            streaming=False,
        )
        
        # 推理
        final_audio = None
        sample_rate = 44100
        
        try:
            # 直接使用 inference_engine 的 inference 方法
            from tools.server.inference import inference_wrapper as inference
            
            for result in inference(req, self.engine):
                if isinstance(result, bytes):
                    # 流式输出的字节
                    pass
                elif isinstance(result, tuple):
                    sample_rate, audio_data = result
                    if final_audio is None:
                        final_audio = audio_data
                    else:
                        final_audio = np.concatenate([final_audio, audio_data], axis=0)
        
        except Exception as e:
            print(f"推理过程出错: {e}")
            import traceback
            traceback.print_exc()
            
            # 备用方案：直接调用 engine.inference
            print("尝试直接调用 engine.inference...")
            segments = []
            for result in self.engine.inference(req):
                if result.code == "error":
                    raise Exception(result.error)
                elif result.code == "segment" or result.code == "final":
                    if isinstance(result.audio, tuple):
                        sr, audio = result.audio
                        sample_rate = sr
                        segments.append(audio)
            
            if segments:
                final_audio = np.concatenate(segments, axis=0)
        
        if final_audio is None:
            raise Exception("未能生成音频")
        
        print(f"成功生成音频: 采样率={sample_rate}, 长度={len(final_audio)}")
        return sample_rate, final_audio


# 全局实例
_global_inference = None


def get_inference() -> FishSpeechInference:
    global _global_inference
    if _global_inference is None:
        _global_inference = FishSpeechInference()
    return _global_inference


def tts(text: str, **kwargs):
    """便捷函数"""
    inference = get_inference()
    return inference.tts(text, **kwargs)


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("Fish Speech 直接推理测试")
    print("=" * 60)
    print()
    
    # 测试参数
    test_text = "你好，我是苏轼。"
    test_output = "fish_test_output.wav"
    
    reference_audio = os.path.join(
        os.path.dirname(os.path.dirname(FISH_DIR)),
        "reference",
        "zhongli_reference.wav"
    )
    reference_text = "你我既有契约之交，那么凡在契约范围内的事都可同我商量。"
    
    print(f"测试文本: {test_text}")
    print(f"参考音频: {reference_audio}")
    print(f"输出文件: {test_output}")
    print()
    
    try:
        inference = FishSpeechInference()
        
        # 先不使用参考音频测试
        print("测试 1: 不使用参考音频")
        print("-" * 60)
        sr, audio = inference.tts(test_text)
        wavfile.write(test_output, sr, audio)
        print(f"✓ 测试 1 成功! 保存到: {test_output}")
        
        # 如果有参考音频，也测试一下
        if os.path.exists(reference_audio):
            print()
            print("测试 2: 使用参考音频")
            print("-" * 60)
            test_output_ref = "fish_test_output_ref.wav"
            sr, audio = inference.tts(
                test_text,
                reference_audio=reference_audio,
                reference_text=reference_text
            )
            wavfile.write(test_output_ref, sr, audio)
            print(f"✓ 测试 2 成功! 保存到: {test_output_ref}")
        
        print()
        print("=" * 60)
        print("所有测试完成!")
        print("=" * 60)
        
    except Exception as e:
        print()
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
