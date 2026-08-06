"""
ASR + TTS 模块（Fish Speech S2 Pro 引擎）
- ASR: FunASR SenseVoiceSmall（保持不变）
- TTS: Fish Speech S2 Pro（DualARTransformer + DAC Codec）— 依靠 TF32 加速
- 支持流式 TTS，音色克隆通过参考音频实现

加速手段：
1. TF32 矩阵乘法 → Ampere/Ada GPU 免费 2x matmul 加速
2. PyTorch SDPA 自动选择后端（不强制 cuDNN，因 11 维 codebook attention 不兼容）
3. torch.inference_mode() → 比 no_grad 更快的内核路径
4. cudnn.benchmark + expandable_segments → CUDA 分配器优化
5. System prompt 缓存 → 省去每次 deepcopy + encode 开销
6. 自适应首包解码 → 首包 2 chunk 即输出，后续批量 8 chunk 解码

注意：不用 torch.compile（自回归 decode 动态 shape 触发 CUDA illegal memory access）；
不用 cuDNN SDPA（DualARTransformer 非标准 attention pattern 触发 mha_graph 错误）。
"""
import os
import sys
import time
import gc
import re
import json
import threading
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ── CUDA 环境优化 ──
if "PYTORCH_CUDA_ALLOC_CONF_SET" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["PYTORCH_CUDA_ALLOC_CONF_SET"] = "1"

_VCF_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("VCF_PROJECT_ROOT", _VCF_ROOT)

# Fish Speech 项目路径
_FISH_SPEECH_ROOT = os.path.join(_VCF_ROOT, "fish-speech")
if _FISH_SPEECH_ROOT not in sys.path:
    sys.path.insert(0, _FISH_SPEECH_ROOT)

import math
import numpy as np
import scipy.signal as sps
import torch
import torchaudio
import warnings

from asr_ctc_context_bias import (
    CTCContextDecision,
    rerank_with_ctc_context,
    unavailable_decision,
)

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# 设置默认 CUDA 设备，避免在 cuda:0 上创建不必要的 CUDA Context
# ═══════════════════════════════════════════════════════════════
_default_cuda = os.environ.get("TTS_DEVICE", "cuda:4")
if _default_cuda.startswith("cuda"):
    torch.cuda.set_device(int(_default_cuda.split(":")[1]))

# ═══════════════════════════════════════════════════════════════
# 【加速】TF32 + cudnn.benchmark
# ═══════════════════════════════════════════════════════════════
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")  # TF32, 免费 2x matmul
    torch.backends.cudnn.benchmark = True

# ⚠ 显式禁用所有 cuDNN SDPA 后端，仅用 Math 回退：
# Fish Speech DualARTransformer 的 attention 使用 11 维度 codebook + 自定义 attn_mask +
# is_causal=False，cuDNN 的 mha_graph 不支持此组合（mha_graph->execute 报错）。
# PyTorch 2.5 有 3 个 cuDNN 开关：flash_sdp / mem_efficient_sdp / cudnn_sdp，全部禁掉。
if hasattr(torch.backends.cuda, "enable_flash_sdp"):
    torch.backends.cuda.enable_flash_sdp(False)          # 禁 cuDNN Flash
if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
    torch.backends.cuda.enable_mem_efficient_sdp(False)  # 禁 cuDNN MemEff
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)          # 禁 cuDNN SDPA (PyTorch 2.5+)
if hasattr(torch.backends.cuda, "enable_math_sdp"):
    torch.backends.cuda.enable_math_sdp(True)            # 仅用 Math 回退
import torch.serialization as _ts
if hasattr(_ts, 'add_safe_globals'):
    _ts.add_safe_globals(['numpy.core.multiarray.scalar', 'numpy.dtype', 'numpy.ndarray'])

CUDA_AVAILABLE = torch.cuda.is_available() and not os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
ASR_DEVICE = os.environ.get("ASR_DEVICE", "cuda:0")
TTS_DEVICE = os.environ.get("TTS_DEVICE", "cuda:0")
ASR_CTC_CONTEXT_ENABLED = os.environ.get(
    "ASR_CTC_CONTEXT_ENABLED", "1"
).lower() in {"1", "true", "yes", "on"}
ASR_CTC_NORMAL_MAX_LOSS = float(os.environ.get("ASR_CTC_NORMAL_MAX_LOSS", "3.0"))
ASR_CTC_REPEAT_MAX_LOSS = float(os.environ.get("ASR_CTC_REPEAT_MAX_LOSS", "5.2"))

# 参考音频路径（用于音色克隆）
REFERENCE_AUDIO_PATH = os.environ.get("TTS_REF_AUDIO", "").strip() or os.path.join(
    _VCF_ROOT, "reference", "zhongli_reference.wav"
)
# 参考文本（与参考音频对应的文本内容）
REFERENCE_TEXT = os.environ.get("TTS_REF_TEXT", "").strip() or "你我既有契约之交，那么凡在契约范围内的事都可同我商量。"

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
_s2_tail_silence_codes = None  # 一次预编码的真实静音 codec tokens（句尾自然衰减）
_s2_tail_right_context_codes = 0  # actual available right-context count
_asr_model = None
_asr_inference_lock = threading.Lock()
_tts_ready = False
_resample_warmed = False
d_xtts_first_sentence_done = False  # 保持兼容命名
_tts_inference_warmed = False  # 推理预热是否完成（防止重复预热）

# 【优化】缓存 system prompt 编码结果，避免每次推理都重新构建 Conversation + deepcopy + encode
# _s2_cached_system_prompt: (encoded_tensor, audio_masks, audio_parts)
# _s2_cached_system_len: system prompt 的 token 长度（用于拼接 user text）
_s2_cached_system_prompt = None
_s2_cached_system_len = 0
# Per-character Fish prompt cache.  The TTS model/codec stay shared; changing
# characters swaps only the already encoded voice prompt and system prefix.
_s2_voice_caches = {}
_s2_active_voice_key = None

# CUDA Graph 重新编译检测
# torch.compile(reduce-overhead) 在遇到新的 tensor shape 时会触发重新编译
# 通过监控 torch._dynamo.utils.counters 来检测编译事件
try:
    import torch._dynamo.utils as _dynamo_utils
    _ = _dynamo_utils.counters["frames"]["total"]  # 确保计数器已初始化
    _dynamo_counters_available = True
except (ImportError, AttributeError, KeyError):
    _dynamo_utils = None
    _dynamo_counters_available = False
# 标记首次编译是否已完成（预热后才开始检测重新编译）
_s2_first_compile_done = False

# 诊断模式：设为 True 后，每次 TTS 会保存 «一次性全量解码» 和 «流式增量解码» 两份 WAV，
# 用于对比判断问题是在 S2 codes 生成还是 codec 解码
def _estimate_dac_decoder_left_context_codes(codec) -> int:
    """Estimate the causal DAC decoder left context in codec-token units.

    For the Fish-S2 modded DAC used here:
      - one causal Conv1d(k=7) runs before upsampling;
      - DecoderBlock rates are normally [8, 8, 4, 2];
      - each block has ConvTranspose1d(k=2*stride, stride=stride), then
        three causal residual Conv1d(k=7) layers with dilations [1, 3, 9];
      - one final causal Conv1d(k=7) runs at waveform rate.

    That works out to about 18.4 codec tokens for the default rates, so the
    streaming window uses ceil(context) plus a small safety margin.
    """
    rates = getattr(codec, "decoder_rates", None) or [8, 8, 4, 2]
    context = 6.0  # initial causal Conv1d(k=7)
    step = 1.0
    for stride in rates:
        context += step  # ConvTranspose(k=2s,s=s) can touch one previous step
        step /= float(stride)
        context += 6.0 * (1 + 3 + 9) * step
    context += 6.0 * step  # final causal Conv1d(k=7)
    return max(1, int(math.ceil(context)))


_S2_DIAGNOSTIC_MODE = os.environ.get("FISH_S2_TAIL_DIAG", "0").lower() in {"1", "true", "yes", "on"}
_S2_DIAGNOSTIC_LIMIT = max(0, int(os.environ.get("FISH_S2_TAIL_DIAG_LIMIT", "1")))
_s2_diag_counter = 0
_S2_CODEC_TAIL_SILENCE_ENABLED = os.environ.get(
    "FISH_S2_CODEC_TAIL_SILENCE", "0"
).lower() in {"1", "true", "yes", "on"}
# Terminal zeros provide the decoder's right context.  They are not played as
# an arbitrary silence: only the first short, naturally-decaying decoder tail
# after the final speech code is emitted.  Keep the duration setting for
# backwards-compatible diagnostics, but do not add its samples to the normal
# playable stream.
_S2_CODEC_TAIL_SILENCE_SEC = max(
    0.0, float(os.environ.get("FISH_S2_CODEC_TAIL_SILENCE_SEC", "0.300"))
)
# Offline DAC A/B showed four real zero codes are sufficient; 32 does not
# improve the boundary but costs extra terminal decoding work.
_S2_CODEC_TAIL_RIGHT_CONTEXT_CODES = max(
    0, int(os.environ.get("FISH_S2_CODEC_TAIL_RIGHT_CONTEXT_CODES", "0"))
)
# Hold one speech code until the generator emits its true terminal `next`.
# With the 2048 / 44.1 kHz codec hop this is ~46 ms, isolated to the sentence
# tail and therefore does not add first-packet latency.
_S2_CODEC_STREAM_HOLDBACK_CODES = max(
    0, int(os.environ.get("FISH_S2_CODEC_STREAM_HOLDBACK_CODES", "0"))
)
# Diagnostic streaming mode: do not decode the newest complete codec batch
# until the following generator batch (or the terminal `next`) arrives.  This
# makes the whole final batch available when the terminal right-context codes
# are appended.  It is deliberately opt-in: it adds one codec-batch of
# latency, but is the clean way to determine whether a tail artefact can occur
# anywhere in the final decode batch rather than only in its final code.
_S2_CODEC_DELAY_FINAL_BATCH = os.environ.get(
    "FISH_S2_CODEC_DELAY_FINAL_BATCH", "0"
).strip().lower() in {"1", "true", "yes", "on"}
# The first ~10 ms after the speech-code boundary contains the DAC's natural
# state decay; 20 ms gives margin, while the following audio is noise-floor
# silence.  This is not a PCM fade.
_S2_CODEC_TAIL_POST_CONTEXT_SEC = max(
    0.0, float(os.environ.get("FISH_S2_CODEC_TAIL_POST_CONTEXT_SEC", "0.0"))
)


def reset_xtts_first_sentence_flag():
    """重置首句标记，确保新一轮对话能触发前3字优先逻辑"""
    global d_xtts_first_sentence_done
    d_xtts_first_sentence_done = False


def resample_audio_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """将音频重采样到 16kHz（多相滤波，边界 padding 消除 FIR 振铃）"""
    if sample_rate == 16000:
        return audio
    g = math.gcd(sample_rate, 16000)
    up = 16000 // g
    down = sample_rate // g
    # 边界 reflect padding 消除 FIR 滤波器首尾振铃效应
    pad_len = min(512, len(audio) // 2)
    audio = np.asarray(audio, dtype=np.float32)
    if pad_len > 0:
        padded = np.pad(audio, (pad_len, pad_len), mode='reflect')
        resampled = sps.resample_poly(padded, up, down)
        trim = int(pad_len * up / down)
        return resampled[trim:-trim].astype(np.float32)
    return sps.resample_poly(audio, up, down).astype(np.float32)


# ============================================================
# Fish Speech S2 初始化
# ============================================================

def _remove_all_weight_norm(module: torch.nn.Module):
    """
    递归移除 module 中所有 weight_norm parametrization。
    weight_norm 是训练优化，推理时不需要；且其内部 hook 依赖 tensor version
    counter，与 @torch.inference_mode() 冲突导致报错。
    """
    from torch.nn.utils.parametrize import remove_parametrizations
    removed = 0
    for sub in module.modules():
        if hasattr(sub, 'parametrizations'):
            for pname in list(sub.parametrizations.keys()):
                try:
                    remove_parametrizations(sub, pname)
                    removed += 1
                except (ValueError, KeyError):
                    pass
    if removed > 0:
        print(f"    ✓ 移除了 {removed} 处 weight_norm parametrization")


def _init_fish_s2():
    """初始化 Fish Speech S2 Pro 模型（DualARTransformer + DAC Codec）"""
    global _s2_model, _s2_decode_fn, _s2_codec, _s2_prompt_tokens, _s2_tail_silence_codes

    if _s2_model is not None:
        return

    print("\n=== 初始化 Fish Speech S2 Pro (流式 TTS) ===")

    print(f"  TTS 设备: {TTS_DEVICE}")
    print(f"  参考音频: {REFERENCE_AUDIO_PATH}")
    print(f"  参考文本: {REFERENCE_TEXT}")
    print(f"  Checkpoint: {S2_CHECKPOINT_PATH}")

    checkpoint_path = Path(S2_CHECKPOINT_PATH)
    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"
    # 通过环境变量控制精度：默认 bfloat16（推理更稳定更快），可选 float16
    _precision_env = os.environ.get("TTS_PRECISION", "bfloat16").strip().lower()  # 默认改为 bfloat16
    if _precision_env == "bfloat16":
        precision = torch.bfloat16
    elif _precision_env == "float32":
        precision = torch.float32
    else:
        precision = torch.float16
    print(f"  TTS 精度: {_precision_env} (默认 bfloat16 更稳定)")

    # ---- 1. 加载 DualARTransformer ----
    print("  [1/4] 加载 DualARTransformer...")
    t0 = time.time()
    from fish_speech.models.text2semantic.llama import DualARTransformer
    from fish_speech.models.text2semantic.inference import (
        init_model as _init_text2semantic,
        encode_audio,
        load_codec_model,
    )

    # 加载模型 (compile=False，我们后面手动 compile)
    _s2_model, _s2_decode_fn = _init_text2semantic(
        str(checkpoint_path), device, precision, compile=False
    )

    # 确保 tokenizer 已加载（from_pretrained 中 tokenizer 加载失败会被静默忽略）
    if _s2_model.tokenizer is None:
        print("    ⚠ tokenizer 未随模型加载，手动加载中...")
        from fish_speech.tokenizer import FishTokenizer
        _s2_model.tokenizer = FishTokenizer.from_pretrained(str(checkpoint_path))
        print("    ✓ tokenizer 手动加载完成")

    # [加速] int8 weight-only 权重量化（省 2x 显存带宽，实测 RTF 提升 37%）
    int8_enabled = os.environ.get("FISH_S2_INT8", "1").lower() in {"1", "true", "yes", "on"}
    if torch.cuda.is_available() and int8_enabled:
        try:
            from tools.llama.quantize import WeightOnlyInt8QuantHandler
            t_quant = time.time()
            handler = WeightOnlyInt8QuantHandler(_s2_model)
            quantized_sd = handler.create_quantized_state_dict()
            handler.convert_for_runtime()
            _s2_model.load_state_dict(quantized_sd, strict=False, assign=True)
            del quantized_sd, handler
            print(f"    ✓ int8 量化完成 ({time.time() - t_quant:.1f}s, Linear weights: bf16 → int8)")
        except Exception as e:
            print(f"    ⚠ int8 量化跳过: {e}")
    elif torch.cuda.is_available():
        print("    ℹ int8 量化已关闭（FISH_S2_INT8=1 可重新启用）")

    # [加速] torch.compile decode_one_token with reduce-overhead
    # reduce-overhead 模式内部使用 CUDA Graph 消除 kernel launch overhead
    # 这对自回归 decode 循环（>50 次相同 shape 调用）效果显著，预期 30-50% 加速
    compile_enabled = os.environ.get("FISH_S2_COMPILE", "1").lower() in {"1", "true", "yes", "on"}
    if torch.cuda.is_available() and compile_enabled:
        t_compile = time.time()
        compiled_fn = torch.compile(
            _s2_decode_fn,
            mode="reduce-overhead",  # CUDA Graph 加速重复调用
            fullgraph=False,         # 允许部分 graph break（RAS 分支）
            dynamic=False,           # 固定 shape 执行
        )
        _s2_model._original_decode_one_token = _s2_decode_fn
        _s2_decode_fn = compiled_fn
        print(f"    ✓ torch.compile(reduce-overhead) 完成 ({time.time() - t_compile:.1f}s)")
    elif torch.cuda.is_available():
        print("    ℹ torch.compile 已关闭（FISH_S2_COMPILE=0）；Fish-S2 实时模式默认开启 compile")
    else:
        print(f"    ⚠ torch.compile 跳过（需要 CUDA）")

    with torch.device(device):
        # KV cache 长度需容纳: system prompt(~200) + user text + 生成 tokens(~512)
        # 4090 24GB 显存充裕，设 4096 避开 generate_long 内 max_length > 2048 的边界检查
        OPTIMIZED_MAX_SEQ_LEN = 4096
        print(f"    ℹ 设置 OPTIMIZED_MAX_SEQ_LEN = {OPTIMIZED_MAX_SEQ_LEN}")
        
        # 清理显存
        torch.cuda.empty_cache()
        print(f"    ✓ 已清理 CUDA 缓存")
        
        _s2_model.setup_caches(
            max_batch_size=1,
            max_seq_len=OPTIMIZED_MAX_SEQ_LEN,
            dtype=next(_s2_model.parameters()).dtype,
        )
        # 关键：同步 model.config，否则 generate_streaming 的自动截断不生效
        _s2_model.config.max_seq_len = OPTIMIZED_MAX_SEQ_LEN
    _s2_model._cache_setup_done = True
    print(f"    ✓ KV Cache 设置完成 (max_seq_len={OPTIMIZED_MAX_SEQ_LEN})")
    print(f"    ✓ DualARTransformer 加载完成, 耗时 {time.time() - t0:.1f}s")

    # ---- 2. 加载 DAC Codec ----
    print("  [2/4] 加载 DAC Codec...")
    t0 = time.time()
    codec_path = checkpoint_path / "codec.pth"
    
    # 尝试清理显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"    ✓ 已清理 CUDA 缓存")
    
    # Keep the codec on the same precision selected for the semantic model.
    # The tuned realtime version uses bfloat16 by default on RTX 4090, which is
    # more stable than forcing float16 while retaining the same memory class.
    try:
        _s2_codec = load_codec_model(codec_path, device, precision)
        print(f"    ✓ Codec 加载完成 (GPU), 耗时 {time.time() - t0:.1f}s")
    except torch.cuda.OutOfMemoryError as first_oom:
        # A previous backend/media process may still be releasing GPU memory.
        # Retry once after clearing partial allocations.  Silently moving the
        # realtime DAC decoder to CPU is not a valid production fallback: it
        # makes TTS slower than playback, drains the Wav2Lip/RTC runway and
        # freezes the avatar for 0.5-3 seconds between speech segments.
        _s2_codec = None
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(0.5)
        try:
            _s2_codec = load_codec_model(codec_path, device, precision)
            print(
                f"    ✓ Codec GPU 重试加载完成, 耗时 {time.time() - t0:.1f}s",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as retry_oom:
            _s2_codec = None
            gc.collect()
            torch.cuda.empty_cache()
            allow_cpu_codec = os.environ.get(
                "FISH_S2_ALLOW_CPU_CODEC", "0"
            ).strip().lower() in {"1", "true", "yes", "on"}
            if not allow_cpu_codec:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device)
                raise RuntimeError(
                    "Fish-S2 realtime startup refused CPU Codec fallback: "
                    f"GPU free={free_bytes / 2**30:.2f}GiB/"
                    f"{total_bytes / 2**30:.2f}GiB. Stop stale TTS/media "
                    "processes and restart; set FISH_S2_ALLOW_CPU_CODEC=1 "
                    "only for offline diagnostics."
                ) from retry_oom
            print(
                "    ⚠ FISH_S2_ALLOW_CPU_CODEC=1: 使用 CPU Codec；"
                "该模式不满足实时视频连续性要求",
                flush=True,
            )
            _s2_codec = load_codec_model(codec_path, "cpu", torch.float32)
            print(f"    ✓ Codec 加载完成 (CPU), 耗时 {time.time() - t0:.1f}s")

    # Do this during warmup, never on the live sentence-completion path.
    _s2_tail_silence_codes = None
    _prepare_s2_tail_silence_codes(_TTS_SAMPLE_RATE)

    # ---- 3. 编码参考音频为 VQ tokens ----
    print("  [3/4] 编码参考音频...")
    t0 = time.time()
    if os.path.exists(REFERENCE_AUDIO_PATH):
        # 动态检测 codec 的设备
        codec_device = next(_s2_codec.parameters()).device
        print(f"    ℹ Codec 设备在: {codec_device}")
        _s2_prompt_tokens = encode_audio(REFERENCE_AUDIO_PATH, _s2_codec, codec_device).cpu()
        print(f"    ✓ 参考音频编码完成, tokens shape: {_s2_prompt_tokens.shape}, 耗时 {time.time() - t0:.1f}s")
    else:
        print(f"    ⚠ 参考音频不存在: {REFERENCE_AUDIO_PATH}, 将使用无参考模式")
        _s2_prompt_tokens = None

    # ---- 4. 缓存 system prompt 编码结果 ----
    # 【重要】必须在预热之前执行，否则 _s2_generate_fast 会因缓存未初始化而失败
    _build_system_prompt_cache(device)

    # ---- 5. 推理流程预热 ----
    # The model and torch.compile wrapper are already initialized above.
    # Allow production startup to defer the expensive multi-text graph sweep so
    # the video WebSocket is not held closed for several minutes.
    if os.environ.get("SKIP_TTS_COMPILE_WARMUP", "0").lower() in {"1", "true", "yes", "on"}:
        print("SKIP_TTS_COMPILE_WARMUP=1: deferred multi-text graph warmup")
    else:
        warmup_tts_inference()
    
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
        compile=False,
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


@torch.no_grad()
def _s2_codes_to_audio(codes: torch.Tensor) -> np.ndarray:
    """将 VQ codes 解码为音频波形"""
    codec_device = next(_s2_codec.parameters()).device
    audio = _s2_codec.from_indices(codes[None].to(codec_device))
    return audio[0, 0].float().cpu().numpy()


@torch.inference_mode()
def _prepare_s2_tail_silence_codes(sample_rate: int = 44100):
    """Pre-encode terminal zero codes used only as DAC right context.

    Codec token 0 is not necessarily silence.  Encoding zeros through the same
    DAC gives the decoder genuine future context at the end of speech.  The
    context itself is withheld; the caller may emit only its initial natural
    DAC decay (configured separately, default 20 ms).
    """
    global _s2_tail_silence_codes, _s2_tail_right_context_codes
    if not _S2_CODEC_TAIL_SILENCE_ENABLED:
        _s2_tail_right_context_codes = 0
        return None
    if _s2_tail_silence_codes is not None:
        return _s2_tail_silence_codes
    if _s2_codec is None:
        raise RuntimeError("DAC codec is not initialized")

    codec_device = next(_s2_codec.parameters()).device
    codec_dtype = next(_s2_codec.parameters()).dtype
    codec_hop = int(getattr(_s2_codec, "hop_length", 2048))
    def _encode_zero_codes(num_samples: int):
        silence_wave = torch.zeros(
            (1, 1, num_samples), device=codec_device, dtype=codec_dtype
        )
        silence_lengths = torch.tensor(
            [num_samples], device=codec_device, dtype=torch.long
        )
        indices, lengths = _s2_codec.encode(silence_wave, silence_lengths)
        return indices[0, :, : int(lengths[0].item())]

    requested_right_context = _S2_CODEC_TAIL_RIGHT_CONTEXT_CODES
    _s2_tail_right_context_codes = 0
    if requested_right_context <= 0:
        return None

    # Some DAC builds return fewer codes at exact hop multiples because of
    # encoder boundary trimming (4 requested previously became 1).  Grow the
    # encoded zero waveform until it actually yields the requested count.
    context_codes = None
    num_samples = max(1, (requested_right_context + 2) * codec_hop)
    for attempt in range(5):
        candidate_codes = _encode_zero_codes(num_samples)
        available = candidate_codes.size(1)
        if available >= requested_right_context:
            context_codes = candidate_codes[:, :requested_right_context]
            break
        context_codes = candidate_codes
        print(
            f"  ⚠ DAC terminal context attempt {attempt + 1}: requested "
            f"{requested_right_context} codes, available {available}; expanding input"
        )
        num_samples *= 2

    available_right_context = min(requested_right_context, context_codes.size(1))
    if available_right_context < requested_right_context:
        print(
            f"  ⚠ DAC terminal context: requested {requested_right_context} codes, "
            f"available {available_right_context}; using safe reduced context"
        )
    _s2_tail_right_context_codes = available_right_context
    _s2_tail_silence_codes = context_codes[:, :available_right_context].detach().clone()
    count = _s2_tail_silence_codes.size(1)
    print(
        f"  ✓ codec 句尾右上下文已预编码: {count} codes "
        f"(right-context={_s2_tail_right_context_codes} codes, "
        f"natural-tail={_S2_CODEC_TAIL_POST_CONTEXT_SEC * 1000:.0f}ms)"
    )
    return _s2_tail_silence_codes


@torch.inference_mode()
def _save_s2_tail_diagnostic(speech_codes, streamed_chunks, sample_rate: int = 44100):
    """Save one same-codec-code tail A/B/C diagnostic without touching playback."""
    global _s2_diag_counter
    if not _S2_DIAGNOSTIC_MODE or _s2_diag_counter >= _S2_DIAGNOSTIC_LIMIT:
        return
    if speech_codes is None or speech_codes.size(1) == 0:
        return
    _s2_diag_counter += 1

    try:
        from scipy.io import wavfile

        diag_dir = os.path.join(
            _VCF_ROOT,
            "web_files",
            "response",
            "audios",
            "codec_tail_diagnostics",
            time.strftime("%Y%m%d%H%M%S") + f"_{_s2_diag_counter:02d}",
        )
        os.makedirs(diag_dir, exist_ok=True)

        speech_codes = speech_codes.detach()
        streamed_audio = (
            np.concatenate(streamed_chunks).astype(np.float32, copy=False)
            if streamed_chunks else np.empty(0, dtype=np.float32)
        )
        full_audio = _s2_codes_to_audio(speech_codes).astype(np.float32, copy=False)

        # Do not use code index 0 as "silence".  Encode real zero-amplitude
        # audio with the same DAC so the test uses an actual silence code path.
        silence_seconds = float(os.environ.get("FISH_S2_TAIL_DIAG_SILENCE_SEC", "0.300"))
        silence_samples = max(1, int(round(sample_rate * silence_seconds)))
        codec_device = next(_s2_codec.parameters()).device
        codec_dtype = next(_s2_codec.parameters()).dtype
        silence_wave = torch.zeros(
            (1, 1, silence_samples), device=codec_device, dtype=codec_dtype
        )
        silence_lengths = torch.tensor(
            [silence_samples], device=codec_device, dtype=torch.long
        )
        silence_indices, silence_lengths_out = _s2_codec.encode(
            silence_wave, silence_lengths
        )
        silence_codes = silence_indices[0, :, : int(silence_lengths_out[0])]
        silence_audio = _s2_codes_to_audio(silence_codes).astype(np.float32, copy=False)
        extended_codes = torch.cat((speech_codes, silence_codes.to(speech_codes.device)), dim=1)
        silence_tail_audio = _s2_codes_to_audio(extended_codes).astype(np.float32, copy=False)

        outputs = {
            "stream_window": streamed_audio,
            "full_decode": full_audio,
            "silence_only": silence_audio,
            "silence_tail": silence_tail_audio,
        }
        for name, audio in outputs.items():
            wavfile.write(os.path.join(diag_dir, f"{name}_44k.wav"), sample_rate, audio)
            wavfile.write(
                os.path.join(diag_dir, f"{name}_16k_whole.wav"),
                16000,
                resample_audio_16k(audio, sample_rate),
            )
        np.save(os.path.join(diag_dir, "speech_codes.npy"), speech_codes.detach().cpu().numpy())
        np.save(os.path.join(diag_dir, "silence_codes.npy"), silence_codes.detach().cpu().numpy())

        def _tail_metrics(audio, sr):
            x = np.asarray(audio, dtype=np.float32).reshape(-1)
            tail = x[-min(len(x), int(0.300 * sr)):]
            diff = np.diff(tail)
            return {
                "duration_sec": round(len(x) / sr, 6),
                "tail_rms": float(np.sqrt(np.mean(tail * tail))) if len(tail) else 0.0,
                "tail_peak": float(np.max(np.abs(tail))) if len(tail) else 0.0,
                "tail_max_sample_diff": float(np.max(np.abs(diff))) if len(diff) else 0.0,
                "last_sample": float(x[-1]) if len(x) else 0.0,
            }

        metrics = {
            "sample_rate": sample_rate,
            "speech_codes_shape": list(speech_codes.shape),
            "silence_codes_shape": list(silence_codes.shape),
            "stream_window": _tail_metrics(streamed_audio, sample_rate),
            "full_decode": _tail_metrics(full_audio, sample_rate),
            "silence_only": _tail_metrics(silence_audio, sample_rate),
            "silence_tail": _tail_metrics(silence_tail_audio, sample_rate),
        }
        with open(os.path.join(diag_dir, "metrics.json"), "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, ensure_ascii=False, indent=2)
        print(f"[codec-tail-diag] saved: {diag_dir}")
        print(f"[codec-tail-diag] metrics: {json.dumps(metrics, ensure_ascii=False)}")
    except Exception as exc:
        print(f"[codec-tail-diag] failed: {exc}")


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



@torch.inference_mode()
def _fish_s2_stream_tts(text: str, use_reference: bool = True):
    """
    Fish Speech S2 流式 TTS（test_fish2 优化版）。
    
    加速手段：
    - torch.compile(reduce-overhead) on _s2_decode_fn
    - TF32 + Flash Attention + cudnn.benchmark + expandable_segments
    - 自适应延迟解码：首包 1 chunk、后续 2 chunk 批量解码
    - stream_every=4 减少 Python yield 开销
    """
    global d_xtts_first_sentence_done, _s2_first_compile_done, _s2_tail_right_context_codes

    if not _tts_ready or _s2_model is None:
        raise RuntimeError("TTS 未预热")

    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"
    SAMPLE_RATE = 44100

    # 分句（直接整体送入，不做前3字拆分）
    sentences = [text]

    # Realtime profile: keep the first packet early and avoid large bursty codec
    # batches.  The 2026-08-04 isolated matrix and stability tests selected 1/2:
    # one chunk for the first packet and two chunks for steady-state decoding.
    STREAM_EVERY = int(os.environ.get("FISH_S2_STREAM_EVERY", "4"))
    DECODE_EVERY_N = int(os.environ.get("FISH_S2_DECODE_EVERY_N", "2"))
    # Four codec codes arrive per semantic streaming chunk.  One chunk produces
    # about 232 ms of first-packet audio; two steady chunks produce about 372 ms.
    # The measured chain's initial video preparation window exceeds the 12 ms
    # minimum buffer required by the 4/8-code stability run.
    FIRST_CHUNK_THRESHOLD = int(os.environ.get("FISH_S2_FIRST_CHUNK_THRESHOLD", "1"))
    CODEC_MODE = os.environ.get("FISH_S2_CODEC_MODE", "window").lower()
    CODEC_CONTEXT_CODES = _estimate_dac_decoder_left_context_codes(_s2_codec)
    CODEC_OVERLAP_CODES = int(
        os.environ.get("FISH_S2_CODEC_OVERLAP_CODES", str(CODEC_CONTEXT_CODES + 5))
    )
    CODEC_OVERLAP_CODES = max(CODEC_CONTEXT_CODES, CODEC_OVERLAP_CODES)
    CODEC_HOP_LENGTH = int(getattr(_s2_codec, "hop_length", 512))

    # 监控 CUDA Graph 重新编译（仅在首次编译完成后检测）
    compile_frames_before = 0
    if _dynamo_counters_available and _s2_first_compile_done:
        compile_frames_before = _dynamo_utils.counters["frames"]["total"]

    try:
        for idx, sentence in enumerate(sentences):
            from fish_speech.models.text2semantic.inference import generate_long_streaming

            if use_reference and _s2_prompt_tokens is not None:
                prompt_text = [REFERENCE_TEXT]
                prompt_tokens = [_s2_prompt_tokens]
            else:
                prompt_text = None
                prompt_tokens = None

            estimated = max(int(len(sentence) * 8), 32)
            max_tokens = min(estimated, 512)

            generator = generate_long_streaming(
                model=_s2_model,
                device=device,
                decode_one_token=_s2_decode_fn,
                text=sentence,
                num_samples=1,
                max_new_tokens=max_tokens,
                top_p=0.9,
                top_k=30,
                repetition_penalty=1.1,
                temperature=0.8,
                compile=False,
                iterative_prompt=True,
                chunk_length=512,
                prompt_text=prompt_text,
                prompt_tokens=prompt_tokens,
                stream_every=STREAM_EVERY,
            )

            accumulated_codes = None
            total_audio_samples = 0
            emitted_code_count = 0
            pending_code_chunks = []
            chunks_since_decode = 0
            is_first_decode = True
            # In delayed-final-batch diagnostic mode this is the end of the
            # latest complete batch.  It stays un-emitted until another batch
            # proves it is not terminal, or until `next` lets us decode it
            # together with real terminal silence context.
            deferred_batch_end_code = None
            terminal_silence_codes = _s2_tail_silence_codes
            diagnostic_speech_codes = None
            diagnostic_stream_chunks = (
                [] if _S2_DIAGNOSTIC_MODE and _s2_diag_counter < _S2_DIAGNOSTIC_LIMIT else None
            )

            def _flush_pending_codes():
                nonlocal pending_code_chunks, chunks_since_decode, emitted_code_count
                if not pending_code_chunks:
                    return None
                if len(pending_code_chunks) == 1:
                    decode_codes = pending_code_chunks[0]
                else:
                    decode_codes = torch.cat(pending_code_chunks, dim=1)
                pending_code_chunks = []
                chunks_since_decode = 0
                emitted_code_count += decode_codes.size(1)
                return _s2_codes_to_audio(decode_codes).astype(np.float32)

            def _flush_accumulated_codes():
                nonlocal total_audio_samples, chunks_since_decode, emitted_code_count
                if accumulated_codes is None:
                    return None
                full_audio = _s2_codes_to_audio(accumulated_codes)
                new_audio = full_audio[total_audio_samples:].astype(np.float32)
                total_audio_samples = len(full_audio)
                emitted_code_count = accumulated_codes.size(1)
                chunks_since_decode = 0
                return new_audio

            def _flush_window_codes(
                overlap_codes=None,
                right_context_codes=0,
                post_context_samples=0,
                holdback_codes=0,
                output_end_code_override=None,
            ):
                nonlocal chunks_since_decode, emitted_code_count, total_audio_samples
                if accumulated_codes is None:
                    return None

                total_codes = accumulated_codes.size(1)
                # Decode through terminal right-context tokens, but withhold
                # them from ordinary output.  Normal flushes retain only the
                # configured one-code terminal holdback.
                terminal_output_end = total_codes - max(0, right_context_codes)
                if output_end_code_override is not None:
                    # A following semantic batch is already present.  Decode
                    # through it for continuity, but publish only the older
                    # completed batch.  This branch is used exclusively by
                    # FISH_S2_CODEC_DELAY_FINAL_BATCH.
                    output_end_code = min(
                        max(emitted_code_count, int(output_end_code_override)),
                        terminal_output_end,
                    )
                elif right_context_codes > 0:
                    # The final flush sees genuine future context.  Release
                    # the held final speech code, but never release the zero
                    # context codes themselves as ordinary audio.
                    output_end_code = max(emitted_code_count, terminal_output_end)
                else:
                    # Normal streaming: leave a tiny code tail un-emitted so
                    # it can later be decoded with terminal right context.
                    output_end_code = max(
                        emitted_code_count,
                        total_codes - max(0, holdback_codes),
                    )
                new_code_count = output_end_code - emitted_code_count
                if new_code_count <= 0:
                    chunks_since_decode = 0
                    return None

                # Sliding-window DAC decode:
                #   decode only the left context required by the causal DAC
                #   decoder plus newly generated codes, then discard the context
                #   audio.  This preserves boundary quality without repeatedly
                #   re-decoding the full sentence as it grows.
                decode_overlap_codes = (
                    CODEC_OVERLAP_CODES if overlap_codes is None else overlap_codes
                )
                window_start_code = max(0, emitted_code_count - decode_overlap_codes)
                decode_codes = accumulated_codes[:, window_start_code:]
                window_audio = _s2_codes_to_audio(decode_codes).astype(np.float32)

                overlap_codes = max(0, emitted_code_count - window_start_code)
                if overlap_codes <= 0:
                    start_sample = 0
                else:
                    # Use the DAC's real prefix length instead of assuming
                    # overlap_codes * hop_length.  The modded DAC has causal
                    # transpose-conv boundary trimming, so the simple linear
                    # estimate can leave overlap audio in the suffix and cause
                    # audible repetition on long text.
                    prefix_codes = accumulated_codes[:, window_start_code:emitted_code_count]
                    prefix_audio = _s2_codes_to_audio(prefix_codes)
                    start_sample = len(prefix_audio)
                    start_sample = max(0, min(start_sample, len(window_audio)))

                if output_end_code == total_codes:
                    end_sample = len(window_audio)
                else:
                    output_codes = accumulated_codes[:, window_start_code:output_end_code]
                    end_sample = len(_s2_codes_to_audio(output_codes))
                    end_sample = max(start_sample, min(end_sample, len(window_audio)))

                # On the terminal flush preserve only the measured natural DAC
                # decay immediately after the true speech-code boundary.  The
                # remaining zero-context audio stays withheld.
                if post_context_samples > 0 and right_context_codes > 0:
                    end_sample = min(len(window_audio), end_sample + post_context_samples)
                new_audio = window_audio[start_sample:end_sample]
                emitted_code_count = output_end_code
                total_audio_samples += len(new_audio)
                chunks_since_decode = 0
                return new_audio

            def _flush_codec(
                right_context_codes=0,
                post_context_samples=0,
                output_end_code_override=None,
            ):
                if CODEC_MODE == "incremental":
                    return _flush_pending_codes()
                if CODEC_MODE == "cumulative":
                    return _flush_accumulated_codes()
                return _flush_window_codes(
                    CODEC_OVERLAP_CODES,
                    right_context_codes,
                    post_context_samples,
                    # When a whole final batch is deferred, no per-code
                    # holdback is needed: the entire batch remains unseen
                    # until terminal context is available.
                    0 if _S2_CODEC_DELAY_FINAL_BATCH else _S2_CODEC_STREAM_HOLDBACK_CODES,
                    output_end_code_override,
                )

            for response in generator:
                if response.action == "sample":
                    codes = response.codes
                    if codes.size(1) == 0:
                        continue

                    if accumulated_codes is None:
                        accumulated_codes = codes
                    else:
                        accumulated_codes = torch.cat([accumulated_codes, codes], dim=1)
                    if CODEC_MODE == "incremental":
                        pending_code_chunks.append(codes)
                    chunks_since_decode += 1

                    threshold = FIRST_CHUNK_THRESHOLD if is_first_decode else DECODE_EVERY_N
                    if chunks_since_decode >= threshold:
                        if _S2_CODEC_DELAY_FINAL_BATCH:
                            # The very first completed batch has no successor
                            # yet, so hold it.  On every later completed batch
                            # we can safely publish the preceding one.
                            if deferred_batch_end_code is not None:
                                new_audio = _flush_codec(
                                    output_end_code_override=deferred_batch_end_code
                                )
                                if new_audio is not None and len(new_audio) > 0:
                                    if diagnostic_stream_chunks is not None:
                                        diagnostic_stream_chunks.append(new_audio.copy())
                                    yield SAMPLE_RATE, new_audio
                            deferred_batch_end_code = accumulated_codes.size(1)
                            chunks_since_decode = 0
                            is_first_decode = False
                        else:
                            # Window mode keeps overlap context for the DAC while
                            # avoiding a full sentence re-decode on every packet.
                            new_audio = _flush_codec()
                            is_first_decode = False
                            if new_audio is not None and len(new_audio) > 0:
                                if diagnostic_stream_chunks is not None:
                                    diagnostic_stream_chunks.append(new_audio.copy())
                                yield SAMPLE_RATE, new_audio

                elif response.action == "next":
                    # `next` is the generator's explicit end-of-text signal.
                    # It arrives without waiting for another semantic chunk, so
                    # appending cached silence here adds no look-ahead latency.
                    # It only lets the causal DAC flush its own natural tail.
                    terminal_tail_appended = False
                    if terminal_silence_codes is not None and accumulated_codes is not None:
                        # Preserve the exact generated speech codes for the
                        # offline terminal-window sweep.  `accumulated_codes`
                        # below receives right-context zeros, which must not
                        # be mistaken for generated speech in diagnostics.
                        if diagnostic_stream_chunks is not None:
                            diagnostic_speech_codes = accumulated_codes.detach().clone()
                        tail_codes = terminal_silence_codes.to(
                            device=accumulated_codes.device,
                            dtype=accumulated_codes.dtype,
                        )
                        accumulated_codes = torch.cat((accumulated_codes, tail_codes), dim=1)
                        if CODEC_MODE == "incremental":
                            pending_code_chunks.append(tail_codes)
                        terminal_tail_appended = True
                        print(
                            f"  [TTS] codec terminal tail: {tail_codes.size(1)} silence codes appended"
                        )

                    # Flush even when the prior speech batch was already sent:
                    # in that case the only new material is the codec tail.
                    if (
                        chunks_since_decode > 0
                        or terminal_tail_appended
                        or deferred_batch_end_code is not None
                    ):
                        terminal_context_codes = (
                            _s2_tail_right_context_codes
                            if terminal_tail_appended
                            else 0
                        )
                        new_audio = _flush_codec(
                            terminal_context_codes,
                            int(round(_S2_CODEC_TAIL_POST_CONTEXT_SEC * SAMPLE_RATE))
                            if terminal_context_codes > 0
                            else 0,
                        )
                        if new_audio is not None and len(new_audio) > 0:
                            if diagnostic_stream_chunks is not None:
                                diagnostic_stream_chunks.append(new_audio.copy())
                            yield SAMPLE_RATE, new_audio

            if diagnostic_stream_chunks is not None:
                _save_s2_tail_diagnostic(
                    diagnostic_speech_codes
                    if diagnostic_speech_codes is not None
                    else accumulated_codes,
                    diagnostic_stream_chunks,
                    SAMPLE_RATE,
                )

    except Exception as e:
        print(f"❌ Fish-S2 生成错误: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        # 检测 CUDA Graph 是否发生了重新编译
        if _dynamo_counters_available and _s2_first_compile_done:
            compile_frames_after = _dynamo_utils.counters["frames"]["total"]
            if compile_frames_after > compile_frames_before:
                print(f"  [TTS] ⚠ CUDA Graph 需要重新编译 (新增 {compile_frames_after - compile_frames_before} 次编译, "
                      f"文本长度: {len(text)} 字)")

        # 标记首次编译已完成（预热后再检测）
        if not _s2_first_compile_done:
            _s2_first_compile_done = True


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


def _fish_s2_stream_tts_zeroshot(text: str):
    """Zero-shot 模式：直接委托给 _fish_s2_stream_tts(use_reference=False)"""
    yield from _fish_s2_stream_tts(text, use_reference=False)


# ============================================================
# 独立推理预热函数（所有预热位置统一调用，内部防重复）
# ============================================================

# 预热文本列表：覆盖不同文本长度，确保 CUDA Graph 针对各 prompt 长度完成编译
_WARMUP_TEXTS = [
    "你好。",  # 极短应答：2~5 字
    "我明白你的意思。",  # 短句：8~15 字
    "这个问题需要分两步来看。",  # 常见一句话：20~30 字
    "如果我们希望实时性更稳定，就要让音频链路始终保持领先。",  # 较长语义段：40~60 字
    "吾乃东坡先生，平生最爱江上清风与山间明月。今日与诸位闲谈诗文，不求字字惊人，只愿把胸中一点旷达之意慢慢说尽。",  # 长段兜底：80~120 字
]


def warmup_tts_inference():
    """
    TTS 推理预热：用多种文本长度完整跑通流式 TTS pipeline，
    触发 torch.compile(reduce-overhead) 的 CUDA Graph 编译，
    确保后续首次真实请求不会被编译延迟阻塞。
    
    关键：不同文本 → 不同 prompt 长度 → 不同 prefill tensor shape
    → torch.compile(dynamic=False) 需要为每种 shape 单独编译 CUDA Graph。
    预热用多种长度覆盖典型输入范围，避免生产环境遇到首包 14s 编译尖刺。
    """
    global _tts_inference_warmed, _tts_ready, _s2_first_compile_done
    
    if _tts_inference_warmed:
        return
    
    if _s2_model is None:
        print("  [预热] TTS 模型未加载，跳过推理预热")
        return
    
    print("  [预热] 完整 TTS 推理流程（多文本长度覆盖）...")
    t0 = time.time()
    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"
    
    # 临时确保 _tts_ready = True（可能在 _init_fish_s2 中被调用时还不为 True）
    was_ready = _tts_ready
    _tts_ready = True
    
    # 记录编译计数器初始值
    compile_before = 0
    if _dynamo_counters_available:
        compile_before = _dynamo_utils.counters["frames"]["total"]
    
    try:
        # ── 1. 预热文本编码（不同长度覆盖不同 tensor shape） ──
        print("    [预热/1] 文本编码...")
        for text in _WARMUP_TEXTS:
            _s2_encode_user_text(text)
        
        # ── 2. 预热 codec 解码（用实际的 codebook 维度） ──
        print("    [预热/2] Codec 解码...")
        try:
            num_cb = 1 + _s2_codec.quantizer.quantizer.n_codebooks  # 语义+声学
        except Exception:
            num_cb = 10  # fallback
        dummy_codes = torch.randint(0, 1024, (num_cb, 100), device=device)
        _s2_codes_to_audio(dummy_codes)
        # 再加一组不同长度的
        dummy_codes2 = torch.randint(0, 1024, (num_cb, 200), device=device)
        _s2_codes_to_audio(dummy_codes2)
        if "cuda" in device:
            torch.cuda.synchronize()
        
        # ── 3. 用多种长度文本完整跑流式 TTS ──
        #     每次完整消费整个 streaming generator，不只取首包
        #     这样会触发 prefill + incremental decode 两个阶段的 CUDA Graph 编译
        print("    [预热/3] 流式 TTS（多文本长度）...")
        total_chunks = 0
        total_audio_ms = 0
        for idx, text in enumerate(_WARMUP_TEXTS):
            t_text = time.time()
            chunk_count = 0
            for sr, audio_chunk in _fish_s2_stream_tts(text):
                chunk_count += 1
                total_audio_ms += len(audio_chunk) / sr * 1000
                # 首包只同步 GPU 确保 prefill 编译完成
                if chunk_count == 1 and "cuda" in device:
                    torch.cuda.synchronize()
                # 不 break，完整消费所有 chunk 以预热 incremental decode
            total_chunks += chunk_count
            if "cuda" in device:
                torch.cuda.synchronize()
            # 用 len(text) 估算 tokens（中文每字约 10.5 tokens）
            est_tokens = int(len(text) * 10.5)
            print(f"      [{idx+1}/{len(_WARMUP_TEXTS)}] \"{text}\" "
                  f"→ {chunk_count} chunks, ~{est_tokens} tokens, "
                  f"{time.time() - t_text:.1f}s")
        
        # ── 4. 检查编译活动 ──
        if _dynamo_counters_available:
            compile_after = _dynamo_utils.counters["frames"]["total"]
            compile_new = compile_after - compile_before
            if compile_new > 0:
                print(f"    [预热/info] torch.compile 捕获了 {compile_new} 个新 frame "
                      f"(CUDA Graph 编译完成)")
        
        # 标记首次编译已完成，生产路径不再监控
        _s2_first_compile_done = True
        
        if "cuda" in device:
            torch.cuda.synchronize()
        
        total_time = time.time() - t0
        print(f"    ✓ 推理预热完成: {len(_WARMUP_TEXTS)} 种文本长度, "
              f"{total_chunks} chunks, ~{total_audio_ms:.0f}ms 音频, "
              f"耗时 {total_time:.1f}s")
        
        _tts_inference_warmed = True
    except Exception as e:
        print(f"    ⚠ 推理预热失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        _tts_ready = was_ready  # 恢复原状态


# ============================================================
# 预热接口（保持与原有接口兼容）
# ============================================================

def _voice_cache_key(ref_audio: str, ref_text: str) -> tuple[str, str]:
    return (os.path.realpath(ref_audio), ref_text.strip())


def select_tts_voice(ref_audio: str, ref_text: str, voice_id: str = "default") -> None:
    """Activate one cached Fish-S2 reference voice without reloading models.

    The worker is single-threaded, so changing the active prompt immediately
    before a sentence is safe.  Audio codes and the encoded system prefix are
    cached per role, avoiding reference-DAC work on every sentence.
    """
    global REFERENCE_AUDIO_PATH, REFERENCE_TEXT, _s2_prompt_tokens
    global _s2_cached_system_prompt, _s2_cached_system_len, _s2_active_voice_key

    if not ref_audio or not os.path.isfile(ref_audio):
        raise FileNotFoundError(f"TTS reference audio missing for {voice_id}: {ref_audio}")
    if not ref_text or not ref_text.strip():
        raise ValueError(f"TTS reference transcript missing for {voice_id}")
    if _s2_model is None or _s2_codec is None:
        raise RuntimeError("Fish-S2 is not initialized")

    key = _voice_cache_key(ref_audio, ref_text)
    cache = _s2_voice_caches.get(key)
    if cache is None:
        from fish_speech.models.text2semantic.inference import encode_audio
        started = time.time()
        codec_device = next(_s2_codec.parameters()).device
        cache = {
            "tokens": encode_audio(ref_audio, _s2_codec, codec_device).cpu(),
            "system": None,
            "system_len": 0,
        }
        _s2_voice_caches[key] = cache
        print(
            f"[tts_voice_cached] role={voice_id} tokens={tuple(cache['tokens'].shape)} "
            f"encode_ms={(time.time() - started) * 1000:.1f}",
            flush=True,
        )

    if _s2_active_voice_key == key:
        return

    REFERENCE_AUDIO_PATH = ref_audio
    REFERENCE_TEXT = ref_text.strip()
    _s2_prompt_tokens = cache["tokens"]
    if cache["system"] is None:
        _s2_cached_system_prompt = None
        _s2_cached_system_len = 0
        _build_system_prompt_cache(TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu")
        cache["system"] = _s2_cached_system_prompt
        cache["system_len"] = _s2_cached_system_len
    else:
        _s2_cached_system_prompt = cache["system"]
        _s2_cached_system_len = cache["system_len"]
    _s2_active_voice_key = key
    print(f"[tts_voice_selected] role={voice_id}", flush=True)


def warmup_tts_for_serve(
    ref_audio: str | None = None,
    ref_text: str | None = None,
    voice_id: str = "default",
) -> None:
    """TTS 预热入口（在子进程中调用）"""
    global REFERENCE_AUDIO_PATH, REFERENCE_TEXT, _tts_ready, _s2_model, _s2_codec, _s2_prompt_tokens, _s2_tail_silence_codes, _s2_tail_right_context_codes
    global _s2_cached_system_prompt, _s2_cached_system_len
    global _s2_active_voice_key

    if _tts_ready:
        if ref_audio:
            select_tts_voice(ref_audio, ref_text or REFERENCE_TEXT, voice_id)
        else:
            print("TTS 已预热，跳过重复预热")
        return

    _tts_ready = False
    _s2_model = None
    _s2_codec = None
    _s2_prompt_tokens = None
    _s2_tail_silence_codes = None
    _s2_tail_right_context_codes = 0
    _s2_cached_system_prompt = None
    _s2_cached_system_len = 0

    if ref_audio:
        REFERENCE_AUDIO_PATH = ref_audio
    if ref_text:
        REFERENCE_TEXT = ref_text.strip()

    print("=" * 60)
    print("TTS 预热（引擎: Fish Speech S2 Pro）")
    print("=" * 60)

    t0 = time.perf_counter()
    _init_fish_s2()
    if _s2_prompt_tokens is not None:
        key = _voice_cache_key(REFERENCE_AUDIO_PATH, REFERENCE_TEXT)
        _s2_voice_caches[key] = {
            "tokens": _s2_prompt_tokens,
            "system": _s2_cached_system_prompt,
            "system_len": _s2_cached_system_len,
        }
        _s2_active_voice_key = key
        print(f"[tts_voice_cached] role={voice_id} startup=true", flush=True)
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


def _asr_result_text(res) -> str:
    """Extract clean user text from FunASR's version-dependent result shape."""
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


def asr(
    audio_path: str,
    context_text: str = "",
    return_context_decision: bool = False,
):
    """Recognize speech and optionally apply CTC-backed context biasing.

    The default return value remains a string.  Callers requesting decision
    metadata receive ``(text, CTCContextDecision)``.
    """
    if _asr_model is None:
        _init_asr()

    captures = []
    capture_enabled = bool(context_text) and ASR_CTC_CONTEXT_ENABLED
    core_ctc = getattr(getattr(_asr_model, "model", None), "ctc", None)
    original_log_softmax = getattr(core_ctc, "log_softmax", None)

    with _asr_inference_lock:
        if capture_enabled and callable(original_log_softmax):
            def capture_log_softmax(values):
                log_probs = original_log_softmax(values)
                captures.append(log_probs.detach())
                return log_probs

            core_ctc.log_softmax = capture_log_softmax
        try:
            res = _asr_model.generate(
                input=audio_path,
                cache={},
                language="auto",
                use_itn=True,
                batch_size_s=60,
                merge_vad=True,
                merge_length_s=15,
            )
        finally:
            if capture_enabled and callable(original_log_softmax):
                core_ctc.log_softmax = original_log_softmax

    raw_text = _asr_result_text(res)
    if not return_context_decision and not context_text:
        return raw_text

    if context_text and not ASR_CTC_CONTEXT_ENABLED:
        decision = unavailable_decision(raw_text, "ctc_context_disabled")
    elif not context_text:
        decision = unavailable_decision(raw_text, "no_recent_assistant_context")
    elif not callable(original_log_softmax):
        decision = unavailable_decision(raw_text, "ctc_capture_unsupported")
    elif len(captures) != 1:
        decision = unavailable_decision(raw_text, f"ctc_capture_count:{len(captures)}")
    else:
        # SenseVoice reserves the first four CTC positions for language,
        # emotion, event and text-normalisation tags.  They are not speech.
        speech_log_probs = captures[0][0, 4:, :]
        tokenizer = _asr_model.kwargs.get("tokenizer")
        if tokenizer is None or speech_log_probs.shape[0] == 0:
            decision = unavailable_decision(raw_text, "ctc_metadata_unavailable")
        else:
            decision = rerank_with_ctc_context(
                raw_text,
                context_text,
                speech_log_probs,
                tokenizer,
                normal_max_loss_per_token=ASR_CTC_NORMAL_MAX_LOSS,
                repeated_max_loss_per_token=ASR_CTC_REPEAT_MAX_LOSS,
            )

    if return_context_decision:
        return decision.text, decision
    return decision.text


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
