"""
ASR + TTS 模块（Fish Speech S2 Pro 引擎）
- ASR: FunASR SenseVoiceSmall（保持不变）
- TTS: Fish Speech S2 Pro（DualARTransformer + DAC Codec）
- 支持流式 TTS，音色克隆通过参考音频实现
"""
import os
import sys
import time
import re
from pathlib import Path

# 在导入任何模块之前就禁用 flash-attn
os.environ['FLASH_ATTENTION_DISABLE'] = '1'
os.environ['TRANSFORMERS_NO_FLASH_ATTENTION'] = '1'
os.environ["TOKENIZERS_PARALLELISM"] = "false"

_VCF_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("VCF_PROJECT_ROOT", _VCF_ROOT)

# Fish Speech 项目路径
_FISH_SPEECH_ROOT = os.path.join(os.path.dirname(_VCF_ROOT), "fish-speech")
if _FISH_SPEECH_ROOT not in sys.path:
    sys.path.insert(0, _FISH_SPEECH_ROOT)

import numpy as np
import scipy.signal as sps
import torch
import torchaudio
import warnings

warnings.filterwarnings("ignore")
import torch.serialization as _ts
if hasattr(_ts, 'add_safe_globals'):
    _ts.add_safe_globals(['numpy.core.multiarray.scalar', 'numpy.dtype', 'numpy.ndarray'])

CUDA_AVAILABLE = torch.cuda.is_available()
ASR_DEVICE = os.environ.get("ASR_DEVICE", "cuda:4" if CUDA_AVAILABLE else "cpu")
TTS_DEVICE = os.environ.get("TTS_DEVICE", "cuda:3" if CUDA_AVAILABLE else "cpu")

# 参考音频路径（用于音色克隆）
REFERENCE_AUDIO_PATH = os.environ.get("TTS_REF_AUDIO", "").strip() or os.path.join(
    _VCF_ROOT, "reference", "zhongli_reference.wav"
)
# 参考文本（与参考音频对应的文本内容）
REFERENCE_TEXT = "你我既有契约之交，那么凡在契约范围内的事都可同我商量。"

# Fish Speech S2 checkpoint 路径
S2_CHECKPOINT_PATH = os.environ.get(
    "S2_CHECKPOINT_PATH",
    os.path.join(_FISH_SPEECH_ROOT, "checkpoints", "s2-pro")
)

# TTS 引擎标识
TTS_ENGINE = "fish-s2"
# Codec 输出采样率（44100Hz）
_TTS_SAMPLE_RATE = 44100

# 全局模型对象
_s2_model = None          # DualARTransformer
_s2_decode_fn = None      # decode_one_token 函数
_s2_codec = None          # DAC codec 模型
_s2_prompt_tokens = None  # 参考音频编码后的 VQ tokens (torch.Tensor)
_asr_model = None
_tts_ready = False
_resample_warmed = False
d_xtts_first_sentence_done = False  # 保持兼容命名

# 【优化】缓存 system prompt 编码结果，避免每次推理都重新构建 Conversation + deepcopy + encode
# _s2_cached_system_prompt: (encoded_tensor, audio_masks, audio_parts)
# _s2_cached_system_len: system prompt 的 token 长度（用于拼接 user text）
_s2_cached_system_prompt = None
_s2_cached_system_len = 0


def reset_xtts_first_sentence_flag():
    """重置首句标记，确保新一轮对话能触发前3字优先逻辑"""
    global d_xtts_first_sentence_done
    d_xtts_first_sentence_done = False


def resample_audio_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """将音频重采样到 16kHz"""
    if sample_rate == 16000:
        return audio
    n = round(len(audio) * 16000.0 / sample_rate)
    return sps.resample(audio, n)


# ============================================================
# Fish Speech S2 初始化
# ============================================================

def _init_fish_s2():
    """初始化 Fish Speech S2 Pro 模型（DualARTransformer + DAC Codec）"""
    global _s2_model, _s2_decode_fn, _s2_codec, _s2_prompt_tokens

    if _s2_model is not None:
        return

    print("\n=== 初始化 Fish Speech S2 Pro (流式 TTS) ===")
    print(f"  TTS 设备: {TTS_DEVICE}")
    print(f"  参考音频: {REFERENCE_AUDIO_PATH}")
    print(f"  参考文本: {REFERENCE_TEXT}")
    print(f"  Checkpoint: {S2_CHECKPOINT_PATH}")

    checkpoint_path = Path(S2_CHECKPOINT_PATH)
    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"
    # 通过环境变量控制精度：默认 float16（推理更快），可选 bfloat16
    _precision_env = os.environ.get("TTS_PRECISION", "float16").strip().lower()
    if _precision_env == "bfloat16":
        precision = torch.bfloat16
    elif _precision_env == "float32":
        precision = torch.float32
    else:
        precision = torch.float16
    print(f"  TTS 精度: {_precision_env}")

    # ---- 1. 加载 DualARTransformer ----
    print("  [1/4] 加载 DualARTransformer...")
    t0 = time.time()
    from fish_speech.models.text2semantic.llama import DualARTransformer
    from fish_speech.models.text2semantic.inference import (
        init_model as _init_text2semantic,
        encode_audio,
        load_codec_model,
    )

    # 启用 compile 加速 decode_one_token（首次编译较慢，后续推理加速 20-30%）
    _s2_model, _s2_decode_fn = _init_text2semantic(
        str(checkpoint_path), device, precision, compile=True
    )

    # 确保 tokenizer 已加载（from_pretrained 中 tokenizer 加载失败会被静默忽略）
    if _s2_model.tokenizer is None:
        print("    ⚠ tokenizer 未随模型加载，手动加载中...")
        from fish_speech.tokenizer import FishTokenizer
        _s2_model.tokenizer = FishTokenizer.from_pretrained(str(checkpoint_path))
        print("    ✓ tokenizer 手动加载完成")

    with torch.device(device):
        _s2_model.setup_caches(
            max_batch_size=1,
            max_seq_len=_s2_model.config.max_seq_len,
            dtype=next(_s2_model.parameters()).dtype,
        )
    _s2_model._cache_setup_done = True
    print(f"    ✓ DualARTransformer 加载完成, 耗时 {time.time() - t0:.1f}s")

    # ---- 2. 加载 DAC Codec ----
    print("  [2/4] 加载 DAC Codec...")
    t0 = time.time()
    codec_path = checkpoint_path / "codec.pth"
    _s2_codec = load_codec_model(codec_path, device, precision)
    print(f"    ✓ Codec 加载完成, 耗时 {time.time() - t0:.1f}s")

    # ---- 3. 编码参考音频为 VQ tokens ----
    print("  [3/4] 编码参考音频...")
    t0 = time.time()
    if os.path.exists(REFERENCE_AUDIO_PATH):
        _s2_prompt_tokens = encode_audio(REFERENCE_AUDIO_PATH, _s2_codec, device).cpu()
        print(f"    ✓ 参考音频编码完成, tokens shape: {_s2_prompt_tokens.shape}, 耗时 {time.time() - t0:.1f}s")
    else:
        print(f"    ⚠ 参考音频不存在: {REFERENCE_AUDIO_PATH}, 将使用无参考模式")
        _s2_prompt_tokens = None

    # ---- 4. CUDA kernel 预热 ----
    # 使用较长文本 + 较多 token 预热，确保 torch.compile 充分触发所有优化路径
    print("  [4/4] CUDA kernel 预热（compile + warmup）...")
    t0 = time.time()
    try:
        # 第一轮：短文本快速预热，建立基本 CUDA context
        codes = _s2_generate_fast("测试预热", max_new_tokens=64)
        if "cuda" in device:
            torch.cuda.synchronize()
        # 第二轮：长文本预热，确保 compile 覆盖所有 decode 路径
        codes = _s2_generate_fast("这是一段较长的测试文本用于充分预热编译优化路径", max_new_tokens=256)
        if "cuda" in device:
            torch.cuda.synchronize()
        # 第三轮：预热 codec 解码路径
        _s2_codes_to_audio(codes)
        if "cuda" in device:
            torch.cuda.synchronize()
        print(f"    ✓ 预热完成, 耗时 {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"    ⚠ 预热跳过: {e}")

    # ---- 5. 缓存 system prompt 编码结果 ----
    _build_system_prompt_cache(device)

    print("=== Fish Speech S2 Pro 初始化完成 ===\n")


def _build_system_prompt_cache(device: str):
    """
    【策略 A】预编码 system prompt（参考音频 + 参考文本），缓存结果。
    每次推理时只需编码 user text 部分并拼接，省去 deepcopy + encode 开销。
    """
    global _s2_cached_system_prompt, _s2_cached_system_len

    from fish_speech.content_sequence import TextPart, VQPart
    from fish_speech.conversation import Conversation, Message
    from fish_speech.tokenizer import IM_END_TOKEN

    tokenizer = _s2_model.tokenizer
    num_codebooks = _s2_model.config.num_codebooks

    # 构建 system message（与 generate_long 中完全一致）
    if _s2_prompt_tokens is not None:
        # 自动添加 speaker tag
        ref_text = REFERENCE_TEXT
        if not re.search(r"<\|speaker:\d+\|>", ref_text):
            ref_text = f"<|speaker:0|>{ref_text}"

        system_parts = [
            TextPart(
                text="convert the provided text to speech reference to the following:\n\nText:\n",
                cal_loss=False,
            ),
            TextPart(text=ref_text, cal_loss=False),
            TextPart(text="\n\nSpeech:\n", cal_loss=False),
            VQPart(codes=_s2_prompt_tokens, cal_loss=False),
        ]
    else:
        system_parts = [
            TextPart(text="convert the provided text to speech", cal_loss=False)
        ]

    base_conversation = Conversation()
    base_conversation.append(
        Message(
            role="system",
            parts=system_parts,
            cal_loss=False,
            add_im_start=True,
            add_im_end=True,
        )
    )

    # 编码 system prompt
    encoded, audio_masks, audio_parts = base_conversation.encode_for_inference(
        tokenizer, num_codebooks=num_codebooks
    )
    _s2_cached_system_prompt = (encoded, audio_masks, audio_parts)
    _s2_cached_system_len = encoded.size(1)
    print(f"    ✓ System prompt 缓存完成, 长度: {_s2_cached_system_len} tokens")


def _s2_encode_user_text(text: str):
    """
    【策略 A】编码 user text，拼接 system prompt + user text + assistant header，
    直接返回 generate() 所需的 (prompt_tensor, audio_masks, audio_parts)。
    绕过 generate_long 中的 deepcopy ×2 + visualize 开销。
    """
    from fish_speech.content_sequence import TextPart, VQPart
    from fish_speech.conversation import Conversation, Message
    from fish_speech.tokenizer import IM_END_TOKEN, IM_START_TOKEN, MODALITY_TOKENS

    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"
    tokenizer = _s2_model.tokenizer
    num_codebooks = _s2_model.config.num_codebooks

    base_encoded, base_audio_masks, base_audio_parts = _s2_cached_system_prompt

    # 构建 user message
    user_conversation = Conversation()
    user_conversation.append(
        Message(
            role="user",
            parts=[TextPart(text=text, cal_loss=False)],
            cal_loss=False,
            add_im_start=True,
            add_im_end=True,
        )
    )
    # 构建 assistant header（无内容，仅 im_start）
    user_conversation.append(
        Message(
            role="assistant",
            parts=[],
            cal_loss=False,
            modality="voice",
            add_im_start=True,
            add_im_end=False,
        )
    )

    user_encoded, user_audio_masks, user_audio_parts = user_conversation.encode_for_inference(
        tokenizer, num_codebooks=num_codebooks
    )

    # 拼接 system prompt + user message + assistant header
    combined_encoded = torch.cat([base_encoded, user_encoded], dim=1)

    # 拼接 audio_masks（如果存在）
    if base_audio_masks is not None and user_audio_masks is not None:
        combined_audio_masks = torch.cat([base_audio_masks, user_audio_masks], dim=1)
    elif base_audio_masks is not None:
        combined_audio_masks = base_audio_masks
    elif user_audio_masks is not None:
        combined_audio_masks = user_audio_masks
    else:
        combined_audio_masks = None

    # 拼接 audio_parts（如果存在）
    if base_audio_parts is not None and user_audio_parts is not None:
        combined_audio_parts = torch.cat([base_audio_parts, user_audio_parts], dim=0)
    elif base_audio_parts is not None:
        combined_audio_parts = base_audio_parts
    elif user_audio_parts is not None:
        combined_audio_parts = user_audio_parts
    else:
        combined_audio_parts = None

    return combined_encoded.to(device=device), combined_audio_masks, combined_audio_parts


def _s2_generate_one(text: str, max_new_tokens: int = None) -> torch.Tensor:
    """
    用 Fish Speech S2 生成一段语音的 VQ codes。
    返回: codes tensor (num_codebooks, T)
    """
    from fish_speech.models.text2semantic.inference import generate_long

    # 根据文本长度自动估算 max_new_tokens（中文每字约需 8-15 个 semantic tokens）
    if max_new_tokens is None:
        estimated_tokens = max(len(text) * 12, 32)
        max_new_tokens = min(estimated_tokens, 512)  # 上限 512，避免短文本浪费 token 预算

    # 准备参数
    prompt_text = [REFERENCE_TEXT] if _s2_prompt_tokens is not None else None
    prompt_tokens = [_s2_prompt_tokens] if _s2_prompt_tokens is not None else None

    codes_list = []
    generator = generate_long(
        model=_s2_model,
        device=TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu",
        decode_one_token=_s2_decode_fn,
        text=text,
        num_samples=1,
        max_new_tokens=max_new_tokens,
        top_p=0.9,
        top_k=30,
        repetition_penalty=1.1,
        temperature=1.0,
        compile=True,
        iterative_prompt=True,
        chunk_length=512,
        prompt_text=prompt_text,
        prompt_tokens=prompt_tokens,
    )

    for response in generator:
        if response.action == "sample":
            codes_list.append(response.codes)

    if codes_list:
        return torch.cat(codes_list, dim=1)
    else:
        raise RuntimeError("Fish Speech S2 未生成任何 codes")


def _s2_codes_to_audio(codes: torch.Tensor) -> np.ndarray:
    """将 VQ codes 解码为音频波形"""
    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"
    from fish_speech.models.text2semantic.inference import decode_to_audio
    audio = decode_to_audio(codes.to(device), _s2_codec)
    return audio.float().cpu().numpy()


@torch.no_grad()
def _s2_generate_fast(text: str, max_new_tokens: int) -> torch.Tensor:
    """
    【策略 C】快速推理路径：绕过 generate_long 的 deepcopy ×2 + visualize 开销，
    直接使用缓存的 system prompt + 快速编码 user text，调用 generate() 生成 codes。

    与 _s2_generate_one 的区别：
    - 跳过 Conversation.deepcopy ×2（省 50-150ms）
    - 跳过 visualize() 日志输出（省 10-30ms）
    - system prompt 预编码缓存（省 100-300ms）
    """
    from fish_speech.models.text2semantic.inference import generate

    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"

    # 使用缓存的 system prompt + 快速编码 user text
    prompt, audio_masks, audio_parts = _s2_encode_user_text(text)

    # 直接调用 generate()
    y = generate(
        model=_s2_model,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        audio_masks=audio_masks,
        audio_parts=audio_parts,
        decode_one_token=_s2_decode_fn,
        temperature=1.0,
        top_p=0.9,
        top_k=30,
    )

    prompt_length = prompt.size(1)
    codes = y[1:, prompt_length:-1].clone()

    del y, prompt
    return codes


# ============================================================
# 流式 TTS 接口（保持与原有 XTTS 相同接口）
# ============================================================

# def _split_text_into_sentences(text: str, max_chars: int = 15, first_sentence_max: int = 8) -> list[str]:
#     """
#     将中文文本按标点分句，超长句子进一步按 max_chars 切分。
#     返回句子列表。
#     """
#     # 按中文标点分句
#     parts = re.split(r'([，。！？；：、,\.!\?;:])', text)
#     sentences = []
#     current = ""
#     for part in parts:
#         if not part:
#             continue
#         current += part
#         # 如果是标点符号（单字符），说明一个子句结束
#         if re.match(r'^[，。！？；：、,\.!\?;:]$', part):
#             if current.strip():
#                 sentences.append(current.strip())
#             current = ""
#     if current.strip():
#         sentences.append(current.strip())

#     # 如果分句为空（没有标点），直接返回原文本
#     if not sentences:
#         return [text]

#     # 超长句子按 max_chars 进一步切分
#     result = []
#     for s in sentences:
#         if len(s) <= max_chars:
#             result.append(s)
#         else:
#             # 按 max_chars 切分长句
#             for i in range(0, len(s), max_chars):
#                 chunk = s[i:i + max_chars].strip()
#                 if chunk:
#                     result.append(chunk)

#     # 如果第一句太长，进一步拆分以降低首包延迟
#     if result and len(result[0]) > first_sentence_max:
#         first = result[0]
#         result[0] = first[:first_sentence_max]
#         result.insert(1, first[first_sentence_max:])

#     return result if result else [text]


def _fish_s2_stream_tts(text: str):
    """
    Fish Speech S2 流式 TTS（优化版）。
    使用缓存 system prompt + 快速编码，绕过 generate_long 的 deepcopy 开销。
    """
    global d_xtts_first_sentence_done

    if not _tts_ready or _s2_model is None:
        raise RuntimeError("TTS 未预热")

    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"

    # 分句
    sentences = [text]
    if not d_xtts_first_sentence_done:
        d_xtts_first_sentence_done = True
        if len(text) > 3:
            sentences = [text[:3], text[3:]]

    try:
        for idx, sentence in enumerate(sentences):
            # 估算 max_new_tokens
            estimated_tokens = max(len(sentence) * 12, 32)
            max_new_tokens = min(estimated_tokens, 512)

            # 使用快速路径：绕过 generate_long 的 deepcopy + visualize 开销
            codes = _s2_generate_fast(sentence, max_new_tokens)
            print(f"  [Fish-S2] 句{idx+1}/{len(sentences)}: "
                  f"'{sentence[:15]}...' codes={codes.shape}")
            audio = _s2_codes_to_audio(codes)
            yield _TTS_SAMPLE_RATE, audio

    except Exception as e:
        print(f"❌ Fish-S2 生成错误: {e}")
        import traceback
        traceback.print_exc()
        raise


def unified_stream_tts(text: str, spk_id: str | None = None):
    """统一的流式 TTS 接口（保持与原有接口兼容）"""
    if not _tts_ready:
        raise RuntimeError("TTS 未预热")
    yield from _fish_s2_stream_tts(text)


def unified_tts(text: str):
    """非流式 TTS：收集所有 chunk 后拼接返回"""
    chunks = []
    sr = _TTS_SAMPLE_RATE
    for s, chunk in unified_stream_tts(text):
        sr = s
        chunks.append(chunk)
    if not chunks:
        raise RuntimeError("TTS 未生成音频")
    return sr, np.concatenate(chunks)


# ============================================================
# 预热接口（保持与原有接口兼容）
# ============================================================

def warmup_tts_for_serve(ref_audio: str | None = None) -> None:
    """TTS 预热入口（在子进程中调用）"""
    global REFERENCE_AUDIO_PATH, _tts_ready, _s2_model, _s2_codec, _s2_prompt_tokens
    global _s2_cached_system_prompt, _s2_cached_system_len

    if _tts_ready:
        print("TTS 已预热，跳过重复预热")
        return

    _tts_ready = False
    _s2_model = None
    _s2_codec = None
    _s2_prompt_tokens = None
    _s2_cached_system_prompt = None
    _s2_cached_system_len = 0

    if ref_audio:
        REFERENCE_AUDIO_PATH = ref_audio

    print("=" * 60)
    print("TTS 预热（引擎: Fish Speech S2 Pro）")
    print("=" * 60)

    t0 = time.perf_counter()
    _init_fish_s2()
    _warmup_resample()
    _tts_ready = True
    print(f"预热完成，总耗时 {time.perf_counter() - t0:.2f}s")
    print("=" * 60)


def prepare_tts_worker() -> None:
    """子进程 TTS 工作线程准备"""
    if not _tts_ready:
        warmup_tts_for_serve()
    else:
        _warmup_resample()


# ============================================================
# ASR 接口（保持原有 FunASR 不变）
# ============================================================

def warmup_asr(audio_path: str | None = None) -> str:
    """ASR 预热"""
    audio_path = audio_path or REFERENCE_AUDIO_PATH
    _init_asr()
    text = asr(audio_path)
    print(f"ASR 预热: {text[:80]}")
    return text


def _init_asr() -> None:
    """初始化 ASR 模型（FunASR SenseVoiceSmall）"""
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


def asr(audio_path: str) -> str:
    """ASR 识别：将音频文件转为文本"""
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


# ============================================================
# 工具函数
# ============================================================

def _warmup_resample() -> None:
    """scipy resample 预热"""
    global _resample_warmed
    if _resample_warmed:
        return
    dummy = np.zeros(24000, dtype=np.float32)
    sps.resample(dummy, 16000)
    _resample_warmed = True


def warmup_all(ref_audio=None, warmup_text=None):
    """全部预热入口"""
    warmup_tts_for_serve(ref_audio)
