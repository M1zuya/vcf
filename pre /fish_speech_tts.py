#!/usr/bin/env python3
"""
Fish Speech TTS 模块 - 嵌入式调用版本
仅支持直接推理模式（需要在 fish-speech conda 环境中运行）
"""

import os
import sys
import numpy as np
from scipy.io import wavfile
from typing import Optional, Tuple, Generator

# 配置参数
FISH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fish-speech")
FISH_DEVICE = os.environ.get("FISH_DEVICE", "cuda:2")
FISH_DEVICE_LIST = os.environ.get("FISH_DEVICE_LIST", "cuda:2,cuda:3")

REFERENCE_AUDIO_PATH = os.environ.get(
    "REFERENCE_AUDIO_PATH", 
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference", "zhongli_reference.wav")
)

REFERENCE_PROMPT_TEXT = os.environ.get(
    "REFERENCE_PROMPT_TEXT",
    "你我既有契约之交，那么凡在契约范围内的事都可同我商量。"
)


class FishSpeechTTS:
    """嵌入式 Fish Speech TTS（直接推理模式）"""
    
    def __init__(
        self,
        llama_checkpoint_path: str = "checkpoints/s2-pro",
        decoder_checkpoint_path: str = "checkpoints/s2-pro/codec.pth",
        decoder_config_name: str = "modded_dac_vq",
        device: Optional[str] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
    ):
        self.reference_audio = reference_audio or REFERENCE_AUDIO_PATH
        self.reference_text = reference_text or REFERENCE_PROMPT_TEXT
        self.has_reference = os.path.exists(self.reference_audio)
        print(f"FishSpeechTTS 初始化: has_reference={self.has_reference}")
        
        self.llama_checkpoint_path = llama_checkpoint_path
        self.decoder_checkpoint_path = decoder_checkpoint_path
        self.decoder_config_name = decoder_config_name
        self.device = device or FISH_DEVICE
        
        # 切换工作目录并加载模型
        self._original_cwd = os.getcwd()
        os.chdir(FISH_DIR)
        
        # 导入必要模块
        import torch
        self.torch = torch
        
        from fish_speech.inference_engine import TTSInferenceEngine
        from fish_speech.models.dac.inference import load_model as load_decoder_model
        from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
        from fish_speech.utils.schema import ServeTTSRequest, ServeReferenceAudio
        from fish_speech.utils.file import audio_to_bytes, read_ref_text
        
        self.TTSInferenceEngine = TTSInferenceEngine
        self.load_decoder_model = load_decoder_model
        self.launch_thread_safe_queue = launch_thread_safe_queue
        self.ServeTTSRequest = ServeTTSRequest
        self.ServeReferenceAudio = ServeReferenceAudio
        self.audio_to_bytes = audio_to_bytes
        self.read_ref_text = read_ref_text
        
        # 加载参考音频
        self.ref_audio_bytes = None
        self.ref_text_str = None
        self.references = []
        if self.has_reference:
            try:
                self.ref_audio_bytes = self.audio_to_bytes(self.reference_audio)
                self.ref_text_str = self.read_ref_text(self.reference_text)
                self.references = [
                self.ServeReferenceAudio(
                    audio=self.ref_audio_bytes,
                    text=self.ref_text_str
                )
            ]
            except Exception as e:
                print(f"警告: 加载参考音频失败: {e}")
                self.has_reference = False
        
        # 加载模型
        self.engine = None
        self._load_models()
    
    def _load_models(self):
        """加载模型"""
        print("正在加载 Fish Speech 模型...")
        
        try:
            # 检查设备
            if self.device.startswith("cuda") and not self.torch.cuda.is_available():
                print("CUDA 不可用，切换到 CPU")
                self.device = "cpu"
            
            precision = self.torch.bfloat16
            
            # 加载 Llama 队列
            llama_queue = self.launch_thread_safe_queue(
                checkpoint_path=self.llama_checkpoint_path,
                device=self.device,
                precision=precision,
                compile=True,
            )
            print("LLama 模型加载成功")

            # 加载解码器
            decoder_model = self.load_decoder_model(
                config_name=self.decoder_config_name,
                checkpoint_path=self.decoder_checkpoint_path,
                device=self.device,
            )
            print("解码器加载成功")

            # 创建推理引擎
            self.engine = self.TTSInferenceEngine(
                llama_queue=llama_queue,
                decoder_model=decoder_model,
                precision=precision,
                compile=True,
            )
            print(f"推理引擎创建成功，使用设备: {self.device}")
            
            # 预热（触发 torch.compile 编译）
            self._warmup()
        except Exception as e:
            print(f"加载模型失败: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _warmup(self):
        """预热引擎，触发 torch.compile 编译"""
        print("开始预热引擎（触发编译）...")
        import time
        start = time.time()
        
        try:
            # 创建最小请求用于预热
            warmup_req = self.ServeTTSRequest(
                text="你好",
                references=self.references,
                reference_id=None,
                format="wav",
                max_new_tokens=50,
                chunk_length=100,
                top_p=0.7,
                repetition_penalty=1.2,
                temperature=0.7,
                streaming=False,
            )
            
            # 触发编译（不保存结果）
            for _ in self.engine.inference(warmup_req):
                pass
            
            print(f"预热完成，编译耗时: {time.time() - start:.2f}秒")
        except Exception as e:
            print(f"预热时出现警告: {e}")
            print("预热未成功，但不影响后续使用")
    
    def tts(
        self,
        text: str,
        temperature: float = 0.7,
        top_p: float = 0.7,
        repetition_penalty: float = 1.2,
        max_new_tokens: int = 1024,
        chunk_length: int = 100,
    ) -> Tuple[int, np.ndarray]:
        
        if self.engine is None:
            raise Exception("模型未加载")
        

        
        # 创建请求
        req = self.ServeTTSRequest(
            text=text,
            references=self.references,
            reference_id=None,
            format="wav",
            max_new_tokens=max_new_tokens,
            chunk_length=chunk_length,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            streaming=False,
            use_memory_cache="on",  # 启用参考音频缓存
        )
        
        # 推理 - 收集所有 segment
        # segments = []
        #sample_rate = 44100
        
        # 推理 - 非流式获取完整音频
        for result in self.engine.inference(req):
            if result.code == "segment":
                sr, segment = result.audio
                return sr, segment  # 拿到第一个segment就返回
            elif result.code == "final":
                sr, segment = result.audio
                return sr, segment  # 如果没有segment，从final获取
            elif result.code == "error":
                raise Exception(result.error)
        # if result.code == "segment":
        #         # 拿到第一个 segment 就可以开始用了，不过为了完整性还是收集所有
        #         sr, segment = result.audio
        #         yield sr, segment
        #         #sample_rate = sr
        #         #segments.append(segment)
        #     elif result.code == "final":
        #         # sr, segment = result.audio
        #         # yield sr, segment
        #         #sample_rate = sr
        #         #segments.append(audio_data)
        #         break
        #     elif result.code == "error":
        #         raise Exception(result.error)
        
        # if len(segments) == 0:
        #     raise Exception("未能生成音频")
        
        # 合并所有 segment
        # final_audio = np.concatenate(segments, axis=0)
        # return self._postprocess_audio(sample_rate, final_audio)
    
    def _postprocess_audio(self, sr: int, audio_data: np.ndarray) -> Tuple[int, np.ndarray]:
        """后处理音频数据"""
        # 确保音频是 float32 格式
        if audio_data.dtype != np.float32:
            if audio_data.dtype == np.int16:
                audio_data = audio_data.astype(np.float32) / 32768.0
            elif audio_data.dtype == np.int32:
                audio_data = audio_data.astype(np.float32) / 2147483648.0
            elif audio_data.dtype == np.uint8:
                audio_data = (audio_data.astype(np.float32) - 128.0) / 128.0
        
        # 如果是多声道，合并为单声道
        if len(audio_data.shape) > 1 and audio_data.shape[1] > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        return sr, audio_data
    
    def __del__(self):
        """析构函数，恢复工作目录"""
        if hasattr(self, "_original_cwd"):
            os.chdir(self._original_cwd)


# 全局实例和便捷函数
_fish_tts: Optional[FishSpeechTTS] = None


def init_fish_tts(**kwargs) -> FishSpeechTTS:
    """初始化 Fish Speech TTS（直接推理模式）"""
    global _fish_tts
    _fish_tts = FishSpeechTTS(**kwargs)
    return _fish_tts


def get_fish_tts() -> FishSpeechTTS:
    """获取 TTS 实例"""
    if _fish_tts is None:
        print("重新创建fish_tts")
        init_fish_tts()
    return _fish_tts


def tts(text: str, **kwargs) -> Tuple[int, np.ndarray]:
    """便捷 TTS 函数"""
    tts_instance = get_fish_tts()
    return tts_instance.tts(text, **kwargs)


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("Fish Speech TTS 嵌入式测试")
    print("=" * 60)
    print()
    
    test_text = "你好，我是苏轼。"
    test_output = "fish_speech_test.wav"
    
    print(f"测试文本: {test_text}")
    print()
    
    try:
        init_fish_tts()
        sr, audio = tts(test_text)
        
        print(f"成功生成音频: 采样率={sr}, 长度={len(audio)}")
        
        # 保存测试音频
        wavfile.write(test_output, sr, audio)
        print(f"测试音频已保存到: {test_output}")
        
    except Exception as e:
        print()
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
        print()
        print("提示: 请在 fish-speech conda 环境中运行:")
        print("  conda activate fish-speech")
        print("  python fish_speech_tts.py")
