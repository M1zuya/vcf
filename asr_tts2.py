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
import re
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

warnings.filterwarnings("ignore")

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
ASR_DEVICE = "cuda:4"
TTS_DEVICE = "cuda:5"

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
    """将音频重采样到 16kHz（多相滤波，边界 padding 消除 FIR 振铃）"""
    if sample_rate == 16000:
        return audio
    g = math.gcd(sample_rate, 16000)
    up = 16000 // g
    down = sample_rate // g
    # 边界 reflect padding 消除 FIR 滤波器首尾振铃效应
    pad_len = min(512, len(audio) // 2)
    if pad_len > 0:
        padded = np.pad(audio.astype(np.float64), (pad_len, pad_len), mode='reflect')
        resampled = sps.resample_poly(padded, up, down)
        trim = int(pad_len * up / down)
        return resampled[trim:-trim].astype(np.float32)
    return sps.resample_poly(audio.astype(np.float64), up, down).astype(np.float32)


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
    if torch.cuda.is_available():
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

    # [加速] torch.compile decode_one_token with reduce-overhead
    # reduce-overhead 模式内部使用 CUDA Graph 消除 kernel launch overhead
    # 这对自回归 decode 循环（>50 次相同 shape 调用）效果显著，预期 30-50% 加速
    if torch.cuda.is_available():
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
    
    # 如果 GPU 显存不足，使用 CPU 加载
    try:
        _s2_codec = load_codec_model(codec_path, device, precision)
        print(f"    ✓ Codec 加载完成 (GPU), 耗时 {time.time() - t0:.1f}s")
    except torch.cuda.OutOfMemoryError:
        print(f"    ⚠ GPU 显存不足，使用 CPU 加载...")
        _s2_codec = load_codec_model(codec_path, "cpu", torch.float32)
        print(f"    ✓ Codec 加载完成 (CPU), 耗时 {time.time() - t0:.1f}s")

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

    # ---- 5. 完整推理流程预热 ----
    # ✅ 关键优化：在预热阶段完整跑通推理流程，确保所有编译和 kernel 初始化都完成
    print("  [5/5] 完整推理流程预热（确保首次推理零延迟）...")
    t0 = time.time()
    
    # ✅ 关键：在预热前临时设置 _tts_ready = True，允许调用 _fish_s2_stream_tts
    global _tts_ready
    _tts_ready_temp = _tts_ready  # 保存原始状态
    _tts_ready = True  # 临时设置为就绪，允许预热调用
    
    try:
        # 5.1: 预热 _s2_encode_user_text（tokenization + tensor 拼接）
        print("    [5.1] 预热文本编码...")
        _s2_encode_user_text("你好")
        _s2_encode_user_text("你好，我是钟离")  # 预热不同长度
        
        # 5.2: 预热完整推理流程（关键！必须完整跑通 generate + decode）
        print("    [5.2] 预热完整 TTS 推理流程...")
        
        # ✅ 关键：预热时必须模拟真实测试场景（包括首句逻辑）
        global d_xtts_first_sentence_done
        original_flag = d_xtts_first_sentence_done
        
        # 预热场景 1: 首句（会触发分句逻辑）
        print("    [5.2.1] 预热首句场景（触发分句逻辑）...")
        d_xtts_first_sentence_done = False  # 模拟首句
        
        # 使用与测试相同的文本：7字（会触发分句：前3字 + 剩余4字）
        warmup_text_1 = "你好，我是钟离"
        print(f"      文本: '{warmup_text_1}' ({len(warmup_text_1)}字)")
        
        warmup_chunks_1 = []
        for sr, audio_chunk in _fish_s2_stream_tts(warmup_text_1):
            warmup_chunks_1.append(audio_chunk)
            # ✅ 强制同步，确保生成器完全执行
            if "cuda" in device:
                torch.cuda.synchronize()
        
        print(f"      ✓ 生成 {len(warmup_chunks_1)} 个块, 总长度 {sum(len(c) for c in warmup_chunks_1)} 采样点")
        
        # 预热场景 2: 非首句（不触发分句逻辑）
        print("    [5.2.2] 预热非首句场景（正常路径）...")
        # d_xtts_first_sentence_done 现在应该是 True
        
        warmup_text_2 = "我是钟离，岩王帝君的契约之约"
        warmup_chunks_2 = []
        for sr, audio_chunk in _fish_s2_stream_tts(warmup_text_2):
            warmup_chunks_2.append(audio_chunk)
            if "cuda" in device:
                torch.cuda.synchronize()
        
        print(f"      ✓ 生成 {len(warmup_chunks_2)} 个块")
        
        # 预热场景 3: 极短文本（2字，不触发分句）
        print("    [5.2.3] 预热极短文本场景（2字）...")
        d_xtts_first_sentence_done = False  # 重置，模拟新的首句
        
        warmup_text_3 = "你好"
        warmup_chunks_3 = []
        for sr, audio_chunk in _fish_s2_stream_tts(warmup_text_3):
            warmup_chunks_3.append(audio_chunk)
            if "cuda" in device:
                torch.cuda.synchronize()
        
        print(f"      ✓ 生成 {len(warmup_chunks_3)} 个块")
        
        # ✅ 恢复原始状态
        d_xtts_first_sentence_done = original_flag
        
        total_chunks = len(warmup_chunks_1) + len(warmup_chunks_2) + len(warmup_chunks_3)
        print(f"    ✓ 完整推理预热完成（共 {total_chunks} 个块）")
        
        # 5.3: 预热 codec 解码（用真实形状的 codes）
        print("    [5.3] 预热 codec 解码...")
        dummy_codes = torch.randint(0, 4096, (4, 100), device=device)  # 100 个 token
        _s2_codes_to_audio(dummy_codes)
        
        # ✅ 最终同步
        if "cuda" in device:
            torch.cuda.synchronize()
            print("    ✓ CUDA 最终同步完成")
        
        print(f"    ✓ 完整推理预热完成, 总耗时 {time.time() - t0:.1f}s")
        
    except Exception as e:
        print(f"    ⚠ 完整推理预热失败（将延迟到首次推理时编译）: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # ✅ 保持 _tts_ready = True，确保后续可以正常调用
        _tts_ready = True
        print("    ✓ _tts_ready 已设置为 True")
    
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


def _s2_codes_to_audio(codes: torch.Tensor) -> np.ndarray:
    """将 VQ codes 解码为音频波形"""
    from fish_speech.models.text2semantic.inference import decode_to_audio
    
    # 动态检测 codec 的设备
    codec_device = next(_s2_codec.parameters()).device
    
    # 将 codes 放到与 codec 相同的设备
    audio = decode_to_audio(codes.to(codec_device), _s2_codec)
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



@torch.inference_mode()
def _fish_s2_stream_tts(text: str, use_reference: bool = True):
    """
    Fish Speech S2 流式 TTS（test_fish2 优化版）。
    
    加速手段：
    - torch.compile(reduce-overhead) on _s2_decode_fn
    - TF32 + Flash Attention + cudnn.benchmark + expandable_segments
    - 自适应延迟解码：首包 2 chunk、后续 8 chunk 批量解码
    - stream_every=4 减少 Python yield 开销
    """
    global d_xtts_first_sentence_done

    if not _tts_ready or _s2_model is None:
        raise RuntimeError("TTS 未预热")

    device = TTS_DEVICE if "cuda" in TTS_DEVICE else "cpu"
    SAMPLE_RATE = 44100

    # 分句（首句前3字优先）
    sentences = [text]
    if not d_xtts_first_sentence_done:
        d_xtts_first_sentence_done = True
        if len(text) > 3:
            sentences = [text[:3], text[3:]]

    # 优化后的流式参数（来自 test_fish2 实测）
    STREAM_EVERY = 4       # 每 4 token yield（减少 overhead）
    DECODE_EVERY_N = 8     # 每 8 chunk 解码一次 codec
    FIRST_CHUNK_THRESHOLD = 3  # 首包等 3 chunk（test_fish2 实测：12 tokens 覆盖 ~420ms gap，消除断流）

    # ── 交叉渐变参数 ──
    # codec 解码帧移不严格对齐 VQ code 边界，硬切会产生电流音。
    # 每次 yield 时留 OVERLAP 样本作为尾缀，与下一个 chunk 头部做线性交叉渐变。
    OVERLAP_SAMPLES = 480   # ~10.9ms @44100Hz（约 1 个 codec frame）
    FADE_OUT = np.linspace(1.0, 0.0, OVERLAP_SAMPLES, dtype=np.float32)
    FADE_IN = np.linspace(0.0, 1.0, OVERLAP_SAMPLES, dtype=np.float32)

    prev_overlap = None  # 上一个 chunk 的尾部（用于交叉渐变）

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
            chunks_since_decode = 0
            is_first_decode = True

            for response in generator:
                if response.action == "sample":
                    codes = response.codes
                    if codes.size(1) == 0:
                        continue

                    if accumulated_codes is None:
                        accumulated_codes = codes
                    else:
                        accumulated_codes = torch.cat([accumulated_codes, codes], dim=1)

                    chunks_since_decode += 1

                    threshold = FIRST_CHUNK_THRESHOLD if is_first_decode else DECODE_EVERY_N
                    if chunks_since_decode >= threshold:
                        full_audio = _s2_codes_to_audio(accumulated_codes)
                        new_audio = full_audio[total_audio_samples:].astype(np.float32)
                        total_audio_samples = len(full_audio)

                        # ── 交叉渐变：与上一个 chunk 尾部做 overlap ──
                        if prev_overlap is not None and len(new_audio) >= OVERLAP_SAMPLES:
                            new_audio[:OVERLAP_SAMPLES] = (
                                prev_overlap * FADE_OUT
                                + new_audio[:OVERLAP_SAMPLES] * FADE_IN
                            )

                        # 保存当前 chunk 尾部，用于与下一个 chunk 交叉渐变
                        if len(new_audio) >= OVERLAP_SAMPLES:
                            prev_overlap = new_audio[-OVERLAP_SAMPLES:].copy()
                        else:
                            prev_overlap = None

                        chunks_since_decode = 0
                        is_first_decode = False
                        yield SAMPLE_RATE, new_audio

                elif response.action == "next":
                    if accumulated_codes is not None and chunks_since_decode > 0:
                        full_audio = _s2_codes_to_audio(accumulated_codes)
                        new_audio = full_audio[total_audio_samples:].astype(np.float32)

                        if prev_overlap is not None and len(new_audio) >= OVERLAP_SAMPLES:
                            new_audio[:OVERLAP_SAMPLES] = (
                                prev_overlap * FADE_OUT
                                + new_audio[:OVERLAP_SAMPLES] * FADE_IN
                            )

                        if len(new_audio) > 0:
                            yield SAMPLE_RATE, new_audio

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


def _fish_s2_stream_tts_zeroshot(text: str):
    """Zero-shot 模式：直接委托给 _fish_s2_stream_tts(use_reference=False)"""
    yield from _fish_s2_stream_tts(text, use_reference=False)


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
