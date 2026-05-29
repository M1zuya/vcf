import os
import re
import sys
import time
这是修改
_VCF_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("VCF_PROJECT_ROOT", _VCF_ROOT)

_COSYVOICE_DIR = os.path.join(_VCF_ROOT, "CosyVoice")
sys.path.insert(0, os.path.join(_COSYVOICE_DIR, "third_party", "Matcha-TTS"))
sys.path.insert(0, _COSYVOICE_DIR)

import numpy as np
import scipy.signal as sps
import torch
import warnings

warnings.filterwarnings("ignore")
import torch.serialization as _ts
if hasattr(_ts, 'add_safe_globals'):
    _ts.add_safe_globals(['numpy.core.multiarray.scalar', 'numpy.dtype', 'numpy.ndarray'])

CUDA_AVAILABLE = torch.cuda.is_available()
ASR_DEVICE = os.environ.get("ASR_DEVICE", "cuda:4" if CUDA_AVAILABLE else "cpu")
TTS_DEVICE = os.environ.get("TTS_DEVICE", "cuda:3" if CUDA_AVAILABLE else "cpu")

REFERENCE_AUDIO_PATH = os.environ.get(
    "COSYVOICE_REF_AUDIO",
    os.path.join(_VCF_ROOT, "reference", "zhongli_reference.wav"),
)
REFERENCE_TEXT = "你我既有契约之交，那么凡在契约范围内的事都可同我商量。"
CLONE_SPK_ID = "zhongli_clone"

_COSYVOICE_MODEL_DIR = os.path.join(_COSYVOICE_DIR, "pretrained_models", "CosyVoice-300M-SFT")

# TTS 引擎选择: 'cosyvoice' 或 'xtts'
TTS_ENGINE = os.environ.get("TTS_ENGINE", "xtts")  # 默认使用 XTTS-v2

_cosyvoice = None
_xtts_model = None
_asr_model = None
_tts_ready = False
_resample_warmed = False
_TTS_SAMPLE_RATE = 24000  # XTTS-v2 默认采样率
d_xtts_first_sentence_done = False

def reset_xtts_first_sentence_flag():
    """重置首句标记，确保新一轮对话能触发前3字优先逻辑"""
    global d_xtts_first_sentence_done
    d_xtts_first_sentence_done = False

def resample_audio_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == 16000:
        return audio
    n = round(len(audio) * 16000.0 / sample_rate)
    return sps.resample(audio, n)


def _init_xtts():
    """初始化 XTTS-v2 模型（FP16 半精度）"""
    global _xtts_model
    
    if _xtts_model is not None:
        return
    
    # 是否使用 FP16（可通过环境变量控制）
    USE_FP16 = os.environ.get("TTS_USE_FP16", "true").lower() == "true"
    
    print("\n=== 初始化 XTTS-v2 (流式 TTS) ===")
    print(f"  TTS 设备: {TTS_DEVICE}")
    print(f"  参考音频: {REFERENCE_AUDIO_PATH}")
    print(f"  FP16 模式: {'启用' if USE_FP16 else '禁用'}")
    
    # 添加 TTS 库路径
    _TTS_DIR = os.path.join(_VCF_ROOT, "TTS")
    sys.path.insert(0, _TTS_DIR)
    
    from TTS.api import TTS
    
    print("  [1] 加载 XTTS-v2 模型...")
    _xtts_model = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")
    
    # 移动到指定设备
    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"
    _xtts_model.to(device)
    
    # 转换为 FP16（仅在 CUDA 模式下）
    if USE_FP16 and "cuda" in device and torch.cuda.is_available():
        print("  [1.5] 转换为 FP16 半精度...")
        try:
            # 获取内部的 synthesizer 模型
            if hasattr(_xtts_model, 'synthesizer') and _xtts_model.synthesizer:
                _xtts_model.synthesizer.model = _xtts_model.synthesizer.model.half()
                print("    ✓ 模型已转换为 FP16")
            else:
                print("    ⚠ 无法访问内部模型，跳过 FP16 转换")
        except Exception as e:
            print(f"    ⚠ FP16 转换失败: {e}，继续使用 FP32")
    
    print(f"    设备: {device}")
    print(f"    精度: {'FP16 (半精度)' if USE_FP16 else 'FP32 (全精度)'}")
    print(f"    支持语言: zh-cn, en, ja, ko, fr, de, es, it, pt, pl, tr, ru, nl, cs, ar, zh-hk, hu")
    
    print("  [2] CUDA kernel 预热...")
    # 预热：生成短音频
    _xtts_model.tts_to_file(
        text="测试",
        speaker_wav=REFERENCE_AUDIO_PATH,
        language="zh-cn",
        file_path="/tmp/xtts_warmup.wav"
    )
    if TTS_DEVICE != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    print("  [2] CUDA kernel 预热完成")
    
    print("=== XTTS-v2 初始化完成 ===\n")


def _init_cosyvoice():
    global _cosyvoice

    if _cosyvoice is not None:
        return

    print("\n=== 初始化 CosyVoice (真流式 TTS) ===")
    print(f"  TTS 设备: {TTS_DEVICE}")
    print(f"  模型目录: {_COSYVOICE_MODEL_DIR}")
    print(f"  参考音频: {REFERENCE_AUDIO_PATH}")

    from cosyvoice.cli.cosyvoice import AutoModel

    print("  [1] 加载 CosyVoice 模型 (FP16)...")
    _cosyvoice = AutoModel(model_dir=_COSYVOICE_MODEL_DIR, fp16=True)
    print(f"    采样率: {_cosyvoice.sample_rate}Hz")
    print(f"    预置说话人: {_cosyvoice.list_available_spks()}")

    print("  [2] 注册参考音频声纹...")
    success = _cosyvoice.add_zero_shot_spk(REFERENCE_TEXT, REFERENCE_AUDIO_PATH, CLONE_SPK_ID)
    if success:
        print(f"    音色 '{CLONE_SPK_ID}' 注册成功")
    else:
        raise RuntimeError("参考音频声纹注册失败")

    print("  [3] 调整流式分块参数...")
    m = _cosyvoice.model
    m.mel_cache_len = 8
    m.source_cache_len = int(m.mel_cache_len * 256)
    m.speech_window = np.hamming(2 * m.source_cache_len)
    m.token_min_hop_len = 5
    m.token_max_hop_len = 30
    m.stream_scale_factor = 1.5
    print(f"    mel_cache_len: {20} -> {m.mel_cache_len}")
    print(f"    source_cache_len: {5120} -> {m.source_cache_len}")
    print(f"    token_min_hop_len: {100} -> {m.token_min_hop_len}")

    print("  [4] CUDA kernel 预热...")
    list(_cosyvoice.inference_zero_shot(
        "测试预热", REFERENCE_TEXT, REFERENCE_AUDIO_PATH, CLONE_SPK_ID, stream=False
    ))
    if TTS_DEVICE != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    print("  [4] CUDA kernel 预热完成")

    print("=== CosyVoice 初始化完成 ===\n")


def warmup_tts_for_serve(ref_audio: str | None = None) -> None:
    global REFERENCE_AUDIO_PATH, _tts_ready, _cosyvoice, _xtts_model

    if _tts_ready:
        print("TTS 已预热，跳过重复预热")
        return

    _tts_ready = False
    _cosyvoice = None
    _xtts_model = None

    if ref_audio:
        REFERENCE_AUDIO_PATH = ref_audio

    print("=" * 60)
    print(f"TTS 预热（引擎: {TTS_ENGINE}）")
    print("=" * 60)

    t0 = time.perf_counter()
    
    # 根据配置的引擎初始化
    if TTS_ENGINE == "xtts":
        _init_xtts()
    else:
        _init_cosyvoice()

    _warmup_resample()
    _tts_ready = True
    print(f"预热完成，总耗时 {time.perf_counter() - t0:.2f}s")
    print("=" * 60)


def prepare_tts_worker() -> None:
    if not _tts_ready:
        warmup_tts_for_serve()
    else:
        _warmup_resample()


def warmup_asr(audio_path: str | None = None) -> str:
    audio_path = audio_path or REFERENCE_AUDIO_PATH
    _init_asr()
    text = asr(audio_path)
    print(f"ASR 预热: {text[:80]}")
    return text


def _init_asr() -> None:
    global _asr_model
    if _asr_model is not None:
        return

    print("\n=== 初始化 ASR ===")
    print(f"  ASR 设备: {ASR_DEVICE}")

    from funasr import AutoModel

    _asr_model = AutoModel(
        model="iic/SenseVoiceSmall",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device=ASR_DEVICE,
        disable_update=True,
    )
    print("  ✓ ASR 就绪")


def _split_text_for_streaming(text: str, max_chunk_chars: int = 15):
    """
    将文本分割成更小的块以实现更好的流式效果
    
    策略：
    1. 首先按标点符号分割
    2. 如果句子太长，再按逗号、顿号等进一步分割
    3. 确保每个块不超过 max_chunk_chars 个字符
    """
    import re
    
    # 第一级分割：句号、问号、感叹号
    sentences = re.split(r'([。！？\.!?])', text)
    
    chunks = []
    for i in range(0, len(sentences), 2):
        sentence = sentences[i].strip()
        if not sentence:
            continue
        
        # 加上标点
        if i + 1 < len(sentences):
            sentence += sentences[i + 1]
        
        # 如果句子太长，进一步分割
        if len(sentence) > max_chunk_chars:
            # 第二级分割：逗号、顿号、分号
            sub_parts = re.split(r'([，、；,;])', sentence)
            
            current_chunk = ""
            for j in range(0, len(sub_parts), 2):
                part = sub_parts[j].strip()
                if not part:
                    continue
                
                # 加上标点
                if j + 1 < len(sub_parts):
                    part_with_punct = part + sub_parts[j + 1]
                else:
                    part_with_punct = part
                
               # 如果当前块加上新部分不超过限制，就合并
                if len(current_chunk) + len(part_with_punct) <= max_chunk_chars:
                    current_chunk += part_with_punct
                else:
                    # 否则先保存当前块，开始新块
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = part_with_punct
            
            # 添加最后一个块
            if current_chunk:
                chunks.append(current_chunk)
        else:
            chunks.append(sentence)
    
    return chunks

def _xtts_stream_tts(text: str):
    global d_xtts_first_sentence_done
    if not _tts_ready or _xtts_model is None:
        raise RuntimeError("TTS 未预热")
    
    try:
        if not d_xtts_first_sentence_done:
            # 第一次调用：特殊分割
            if len(text) > 3:
                first_chunk = text[:3]
                remaining = text[3:]
                # 第一个块：前3字
                wav1 = _xtts_model.tts(text=first_chunk, speaker_wav=REFERENCE_AUDIO_PATH, language="zh-cn")
                audio1 = np.array(wav1, dtype=np.float32) if not isinstance(wav1, np.ndarray) else wav1
                yield _TTS_SAMPLE_RATE, audio1
                # 剩余部分：整句生成（不拆分小块）
                if remaining:
                    wav2 = _xtts_model.tts(text=remaining, speaker_wav=REFERENCE_AUDIO_PATH, language="zh-cn")
                    audio2 = np.array(wav2, dtype=np.float32) if not isinstance(wav2, np.ndarray) else wav2
                    yield _TTS_SAMPLE_RATE, audio2
            else:
                # 整句生成
                wav = _xtts_model.tts(text=text, speaker_wav=REFERENCE_AUDIO_PATH, language="zh-cn")
                audio = np.array(wav, dtype=np.float32) if not isinstance(wav, np.ndarray) else wav
                yield _TTS_SAMPLE_RATE, audio
            d_xtts_first_sentence_done = True
        else:
            # 后续句子：整句生成
            wav = _xtts_model.tts(text=text, speaker_wav=REFERENCE_AUDIO_PATH, language="zh-cn")
            audio = np.array(wav, dtype=np.float32) if not isinstance(wav, np.ndarray) else wav
            yield _TTS_SAMPLE_RATE, audio
    except Exception as e:
        print(f"XTTS 生成错误: {e}")
        raise


def _cosyvoice_stream_tts(text: str):
    if not _tts_ready:
        raise RuntimeError("TTS 未预热")

    import cosyvoice.cli.model as _model_module
    _real_sleep = _model_module.time.sleep

    def _fast_poll(_s):
        return _real_sleep(_s * 0.2)

    _model_module.time.sleep = _fast_poll
    try:
        for result in _cosyvoice.inference_zero_shot(
            text, REFERENCE_TEXT, REFERENCE_AUDIO_PATH, CLONE_SPK_ID, stream=True
        ):
            audio = result['tts_speech']
            if audio.ndim == 2 and audio.shape[0] == 1:
                audio = audio.squeeze(0)
            audio = audio.cpu().numpy()
            if audio.ndim > 1:
                audio = audio.squeeze()
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            yield _cosyvoice.sample_rate, audio
    finally:
        _model_module.time.sleep = _real_sleep


def unified_stream_tts(text: str):
    """统一的流式 TTS 接口，根据配置选择引擎"""
    if not _tts_ready:
        raise RuntimeError("TTS 未预热")
    
    if TTS_ENGINE == "xtts":
        yield from _xtts_stream_tts(text)
    else:
        yield from _cosyvoice_stream_tts(text)


def unified_tts(text: str):
    chunks = []
    sr = _TTS_SAMPLE_RATE
    for s, chunk in unified_stream_tts(text):
        sr = s
        chunks.append(chunk)
    if not chunks:
        raise RuntimeError("TTS 未生成音频")
    return sr, np.concatenate(chunks)


def asr(audio_path: str) -> str:
    if _asr_model is None:
        _init_asr()

    res = _asr_model.generate(
        input=audio_path,
        cache={},
        language="auto",
        use_itn=True,
        batch_size_s=60,
        merge_vad=True,
        merge_length_s=15,
    )

    text = ""
    if isinstance(res, list) and len(res) > 0:
        if isinstance(res[0], dict) and "text" in res[0]:
            text = res[0]["text"]
        elif isinstance(res[0], (tuple, list)):
            text = res[0][0] if len(res[0]) > 0 else ""
        else:
            text = str(res[0])
    elif isinstance(res, dict) and "text" in res:
        text = res["text"]
    else:
        text = str(res)

    text = re.sub(r"<\|.*?\|>", "", text)
    text = re.sub(r"<.*?>", "", text)
    return text.strip()


def _warmup_resample() -> None:
    global _resample_warmed
    if _resample_warmed:
        return
    dummy = np.zeros(24000, dtype=np.float32)
    sps.resample(dummy, 16000)
    _resample_warmed = True


def warmup_all(ref_audio=None, warmup_text=None):
    warmup_tts_for_serve(ref_audio)