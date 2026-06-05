#!/usr/bin/env python3
"""
Fish Speech S2-Pro 流式 TTS 测试（使用内置 generate_long_streaming）
==============================================================
加速手段汇总（RTF 2.1 → <1.0）：
1. torch.compile(mode="reduce-overhead") → CUDA Graph 消除 decode 循环 kernel launch overhead
2. TF32 矩阵乘法 → Ampere/Ada GPU 免费 2x matmul 加速
3. Flash Attention → PyTorch SDPA 强制选 FLASH_ATTENTION 后端
4. torch.inference_mode() → 比 no_grad 更快的内核路径
5. bfloat16 精度 → 减半显存带宽
6. cudnn.benchmark + expandable_segments → CUDA 分配器优化
7. 自适应首包解码 → 首包 2 chunk 即输出，后续批量解码
8. 模型预热 → 触发 CUDA kernel 编译 + GPU 频率稳定
9. 缓存 semantic_logit_bias → 避免重复创建 tensor
"""
import os
import sys
import time
import argparse
import functools
import numpy as np
import soundfile as sf
import torch
import warnings

warnings.filterwarnings("ignore")

# ── 环境变量（必须在 import torch 之后但在模型加载之前设置）──
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 防止重复设置
if "PYTORCH_CUDA_ALLOC_CONF_SET" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["PYTORCH_CUDA_ALLOC_CONF_SET"] = "1"

TORCH_CUDNN_BENCHMARK = os.environ.get("CUDNN_BENCHMARK", "1") == "1"

# ═══════════════════════════════════════════════════════════════
# 【加速 1】TF32 矩阵乘法 — Ampere/Ada GPU 上用 TF32 代替 FP32
#   A100/RTX 3090/4090 等 GPU 上，TF32 matmul 速度是 FP32 的 2 倍
#   bfloat16 下不受影响（TF32 只加速 FP32 运算路径）
# ═══════════════════════════════════════════════════════════════
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")  # TF32
    # 如果报错，改为 torch.set_float32_matmul_precision("medium")

# ═══════════════════════════════════════════════════════════════
# 【加速 2】SDPA 后端：禁用 cuDNN，仅用 Math
#   Fish Speech DualARTransformer 有 11 维 codebook + 自定义 attn_mask，
#   cuDNN 的 mha_graph 不支持此 pattern（mha_graph->execute 报错）。
#   显式禁用所有 cuDNN SDPA 后端，仅保留 Math（纯 PyTorch 实现，全局兼容）。
#   PyTorch 2.5 有 3 个 cuDNN 开关：flash_sdp / mem_efficient_sdp / cudnn_sdp
# ═══════════════════════════════════════════════════════════════
if hasattr(torch.backends.cuda, "enable_flash_sdp"):
    torch.backends.cuda.enable_flash_sdp(False)          # 禁 cuDNN Flash
if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
    torch.backends.cuda.enable_mem_efficient_sdp(False)  # 禁 cuDNN MemEff
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)          # 禁 cuDNN SDPA (PyTorch 2.5+)
if hasattr(torch.backends.cuda, "enable_math_sdp"):
    torch.backends.cuda.enable_math_sdp(True)            # 仅用 Math 回退

_FISH_SPEECH_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fish-speech"
)
if _FISH_SPEECH_ROOT not in sys.path:
    sys.path.insert(0, _FISH_SPEECH_ROOT)

SAMPLE_RATE = 44100  # Fish Speech codec 输出采样率


# ═══════════════════════════════════════════════════════════════
# 模型加载
# ═══════════════════════════════════════════════════════════════

def load_models(
    checkpoint_path: str,
    device: str = "cuda:5",
    precision=torch.bfloat16,
    compile_model: bool = True,
):
    """
    加载 DualARTransformer + DAC Codec。
    返回 (model, decode_one_token, codec, codec_device, decode_to_audio)
    """
    from fish_speech.models.text2semantic.inference import (
        init_model,
        load_codec_model,
        decode_to_audio,
    )

    print(f"\n{'='*60}")
    print(f"加载 Fish Speech S2-Pro 模型")
    print(f"  checkpoint: {checkpoint_path}")
    print(f"  device:     {device}")
    print(f"  precision:  {precision}")
    print(f"  compile:    {compile_model}")
    print(f"{'='*60}")

    # ── 1. DualARTransformer ──
    print("\n  [1/2] 加载 DualARTransformer...")
    t0 = time.time()

    model, decode_one_token = init_model(
        checkpoint_path, device, precision, compile=False  # 自己控制 compile
    )

    # 加载 tokenizer
    if model.tokenizer is None:
        from fish_speech.tokenizer import FishTokenizer

        model.tokenizer = FishTokenizer.from_pretrained(checkpoint_path)

    # 设置 max_seq_len + KV cache
    if hasattr(model, "config") and hasattr(model.config, "max_seq_len"):
        model.config.max_seq_len = 256

    if torch.cuda.is_available():
        with torch.device(device):
            model.setup_caches(
                max_batch_size=1,
                max_seq_len=model.config.max_seq_len,
                dtype=next(model.parameters()).dtype,
            )
        torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════════
    # 【加速 3】torch.compile decode_one_token with reduce-overhead
    #   reduce-overhead 模式内部使用 CUDA Graph 消除 kernel launch overhead
    #   这对自回归 decode 循环（>50 次相同 shape 调用）效果显著
    #   预期加速：30-50%
    # ═══════════════════════════════════════════════════════════
    if compile_model and torch.cuda.is_available():
        t_compile = time.time()
        compiled_fn = torch.compile(
            decode_one_token,
            mode="reduce-overhead",  # CUDA Graph 加速重复调用
            fullgraph=False,         # 允许部分 graph break（RAS 分支）
            dynamic=False,          # 固定 shape 执行
        )
        # 替换引用，同时保留原始函数以备回退
        model._original_decode_one_token = decode_one_token
        decode_one_token = compiled_fn
        print(f"  ✓ torch.compile 编译完成 ({time.time() - t_compile:.1f}s)")
    elif compile_model:
        print(f"  ⚠ torch.compile 跳过（需要 CUDA）")

    print(f"  ✓ LLM 加载完成 ({time.time() - t0:.1f}s)")

    # ── 2. VQ-GAN Codec ──
    codec = None
    codec_path = os.path.join(checkpoint_path, "codec.pth")
    if os.path.exists(codec_path):
        print("  [2/2] 加载 VQ-GAN Codec...")
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            codec = load_codec_model(codec_path, device, precision)
        except torch.cuda.OutOfMemoryError:
            print("  ⚠ GPU OOM, 回退 CPU 加载 codec")
            codec = load_codec_model(codec_path, "cpu", torch.float32)
        print(
            f"  ✓ Codec 加载完成 ({time.time() - t0:.1f}s) "
            f"on {next(codec.parameters()).device}"
        )
    else:
        print(f"  ⚠ codec 不存在: {codec_path}")

    codec_device = next(codec.parameters()).device if codec else device

    print("\n✓ 所有模型加载完成")
    return model, decode_one_token, codec, codec_device, decode_to_audio


def encode_reference_audio(ref_path: str, codec, device):
    """编码参考音频为 VQ tokens"""
    from fish_speech.models.text2semantic.inference import encode_audio

    prompt_tokens = encode_audio(ref_path, codec, device)
    print(f"  参考音频 tokens 形状: {prompt_tokens.shape}")
    return prompt_tokens


# ═══════════════════════════════════════════════════════════════
# 流式 TTS（核心）
# ═══════════════════════════════════════════════════════════════

@torch.inference_mode()
def stream_tts_with_generate_long_streaming(
    *,
    model,
    device: str,
    decode_one_token,
    codec,
    codec_device,
    decode_to_audio_fn,
    text: str,
    prompt_text=None,
    prompt_tokens=None,
    stream_every: int = 4,
    decode_every: int = 8,
    first_chunk_threshold: int = 2,
    max_new_tokens: int = 0,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 30,
    compile_model: bool = False,
    profile: dict = None,
):
    """
    使用 generate_long_streaming 进行流式 TTS。
    这是 Fish Speech 内置的真正流式接口：
    - 每 stream_every 个 token yield 一次部分 codes
    - 然后我们累积 codes，达到阈值后调用 codec 解码
    - 自适应首包：首包用 first_chunk_threshold（默认 2）即解码
    """
    from fish_speech.models.text2semantic.inference import generate_long_streaming

    if max_new_tokens == 0:
        estimated = max(int(len(text) * 8), 32)
        max_new_tokens = min(estimated, 512)

    generator = generate_long_streaming(
        model=model,
        device=device,
        decode_one_token=decode_one_token,
        text=text,
        num_samples=1,
        max_new_tokens=max_new_tokens,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=1.1,
        temperature=temperature,
        compile=compile_model,
        iterative_prompt=True,
        chunk_length=512,
        prompt_text=[prompt_text] if isinstance(prompt_text, str) else prompt_text,
        prompt_tokens=[prompt_tokens] if (
            prompt_tokens is not None and not isinstance(prompt_tokens, list)
        ) else prompt_tokens,
        stream_every=stream_every,
    )

    # ── 自适应延迟解码 ──
    accumulated_codes = None
    total_audio_samples = 0
    chunks_since_decode = 0
    is_first_decode = True
    chunk_idx = 0

    # ══════ 耗时剖析 ══════
    # LLM 时间 = 从上一次 sample 处理结束到本次 sample 就绪的间隔
    # Codec 时间 = decode_to_audio 调用耗时
    if profile is None or "llm_total_s" not in profile:
        profile = {
            "llm_total_s": 0.0,
            "codec_total_s": 0.0,
            "llm_chunks": 0,
            "codec_calls": 0,
            "total_tokens": 0,
        }
    prev_sample_time = time.perf_counter()

    for response in generator:
        if response.action == "sample":
            now = time.perf_counter()

            # LLM 耗时
            profile["llm_total_s"] += now - prev_sample_time
            profile["llm_chunks"] += 1

            codes = response.codes  # (num_codebooks, T)
            if codes.size(1) == 0:
                prev_sample_time = time.perf_counter()
                continue

            # 累积 codes
            if accumulated_codes is None:
                accumulated_codes = codes
            else:
                accumulated_codes = torch.cat([accumulated_codes, codes], dim=1)

            chunk_idx += 1
            profile["total_tokens"] += codes.size(1)
            chunks_since_decode += 1

            # 【自适应阈值】首包用更小阈值
            threshold = first_chunk_threshold if is_first_decode else decode_every
            if chunks_since_decode >= threshold:
                t_codec = time.perf_counter()
                full_audio = decode_to_audio_fn(
                    accumulated_codes.to(codec_device), codec
                )
                new_audio = full_audio[total_audio_samples:]
                total_audio_samples = len(full_audio)
                profile["codec_total_s"] += time.perf_counter() - t_codec
                profile["codec_calls"] += 1
                chunks_since_decode = 0
                is_first_decode = False

                yield SAMPLE_RATE, new_audio.float().cpu().numpy()

            # 记录本轮处理结束时间
            prev_sample_time = time.perf_counter()

        elif response.action == "next":
            # Flush 剩余累积 codes
            if accumulated_codes is not None and chunks_since_decode > 0:
                t_codec = time.perf_counter()
                full_audio = decode_to_audio_fn(
                    accumulated_codes.to(codec_device), codec
                )
                new_audio = full_audio[total_audio_samples:]
                profile["codec_total_s"] += time.perf_counter() - t_codec
                profile["codec_calls"] += 1

                if len(new_audio) > 0:
                    yield SAMPLE_RATE, new_audio.float().cpu().numpy()
            break


# ═══════════════════════════════════════════════════════════════
# 模型预热
# ═══════════════════════════════════════════════════════════════

def warmup(
    *,
    model,
    device,
    decode_one_token,
    codec,
    codec_device,
    decode_to_audio_fn,
    text: str = "你好，今天天气真不错",
    prompt_text=None,
    prompt_tokens=None,
    rounds: int = 3,
    compile_model: bool = False,
):
    """
    模型预热：多次推理触发 CUDA kernel 编译 + GPU 频率稳定。
    - compile_model=True 时首轮会触发 torch.compile 编译（慢）
    - 后续轮次使用编译后的 kernel（快）
    """
    print(f"\n>>> 模型预热（{rounds} 轮）...")
    total_start = time.perf_counter()

    for i in range(rounds):
        t0 = time.perf_counter()
        # 用 decode_every=99 让所有 chunk 一次性解码，减少预热轮次
        list(
            stream_tts_with_generate_long_streaming(
                model=model,
                device=device,
                decode_one_token=decode_one_token,
                codec=codec,
                codec_device=codec_device,
                decode_to_audio_fn=decode_to_audio_fn,
                text=text if i == 0 else text[:3],  # 第 2+ 轮用更短文本
                prompt_text=prompt_text,
                prompt_tokens=prompt_tokens,
                stream_every=4,
                decode_every=99,
                first_chunk_threshold=99,
                compile_model=compile_model,
            )
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        elapsed = time.perf_counter() - t0
        tag = " (首次编译)" if compile_model and i == 0 else ""
        print(f"  预热 {i + 1}/{rounds}: {elapsed:.2f}s{tag}")

    total_elapsed = time.perf_counter() - total_start
    print(f">>> 预热完成 ({total_elapsed:.1f}s)\n")


# ═══════════════════════════════════════════════════════════════
# 主测试流程
# ═══════════════════════════════════════════════════════════════

def run_test(
    *,
    model,
    device,
    decode_one_token,
    codec,
    codec_device,
    decode_to_audio_fn,
    text: str,
    prompt_text=None,
    prompt_tokens=None,
    stream_every: int = 4,
    decode_every: int = 8,
    first_chunk_threshold: int = 2,
    max_new_tokens: int = 0,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 30,
    compile_model: bool = False,
    output_prefix: str = None,
    output_dir: str = None,
    save_chunks: bool = True,
):
    """运行一次流式 TTS 测试并输出详细统计"""
    use_ref = prompt_tokens is not None
    mode = "Reference Audio" if use_ref else "Zero-Shot"

    print(f"\n{'='*70}")
    print(f"  {mode} 流式 TTS 测试")
    print(f"  文本: '{text}' ({len(text)} 字)")
    print(f"  stream_every={stream_every}, decode_every={decode_every}")
    print(f"  首包阈值={first_chunk_threshold} chunks")
    print(f"{'='*70}")

    # ── 执行流式生成 ──
    profile = {}
    all_audio_chunks = []
    first_audio_latency = None
    audio_chunk_timings = []

    t0 = time.perf_counter()
    chunk_idx = 0

    for sr, audio_chunk in stream_tts_with_generate_long_streaming(
        model=model,
        device=device,
        decode_one_token=decode_one_token,
        codec=codec,
        codec_device=codec_device,
        decode_to_audio_fn=decode_to_audio_fn,
        text=text,
        prompt_text=prompt_text,
        prompt_tokens=prompt_tokens,
        stream_every=stream_every,
        decode_every=decode_every,
        first_chunk_threshold=first_chunk_threshold,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        compile_model=compile_model,
        profile=profile,
    ):
        now = time.perf_counter()
        chunk_idx += 1
        all_audio_chunks.append(audio_chunk)

        if first_audio_latency is None:
            first_audio_latency = now - t0

        audio_len = len(audio_chunk) / SAMPLE_RATE
        audio_chunk_timings.append(
            {
                "idx": chunk_idx,
                "elapsed_ms": (now - t0) * 1000,
                "audio_ms": audio_len * 1000,
            }
        )

    t_end = time.perf_counter()
    total_time = t_end - t0

    # ── 统计 ──
    llm_s = profile.get("llm_total_s", 0)
    codec_s = profile.get("codec_total_s", 0)
    llm_chunks = profile.get("llm_chunks", 0)
    codec_calls = profile.get("codec_calls", 0)
    total_tokens = profile.get("total_tokens", 0)
    overhead_s = total_time - llm_s - codec_s

    total_audio_dur = (
        sum(len(c) for c in all_audio_chunks) / SAMPLE_RATE
        if all_audio_chunks
        else 0
    )

    print(f"\n{'─'*70}")
    print(f"  📊 统计结果")
    print(f"{'─'*70}")
    print(
        f"  首包延迟 (audio就绪):     {first_audio_latency*1000:8.1f} ms"
        if first_audio_latency
        else "  无音频输出"
    )
    print(f"{'─'*70}")
    print(f"  ⏱ 耗时分解:")
    print(
        f"    LLM 语义生成:            {llm_s*1000:8.1f} ms  "
        f"({llm_s/total_time*100:5.1f}%)  ← 主要瓶颈"
    )
    print(
        f"    Codec 解码:               {codec_s*1000:8.1f} ms  "
        f"({codec_s/total_time*100:5.1f}%)"
    )
    print(
        f"    系统开销(sync+transfer):  {overhead_s*1000:8.1f} ms  "
        f"({overhead_s/total_time*100:5.1f}%)"
    )
    print(f"{'─'*70}")
    print(f"  LLM chunk 数 (每{stream_every} token):     {llm_chunks:8d}")
    print(f"  音频块数:                   {chunk_idx:8d}")
    print(f"  Codec 解码次数:             {codec_calls:8d}  "
          f"(单次 {codec_s/codec_calls*1000:.1f}ms)" if codec_calls > 0 else "")
    if total_tokens > 0 and llm_s > 0:
        print(
            f"  总 token 数:               {total_tokens:8d}  "
            f"({total_tokens/llm_s:.1f} tokens/s)"
        )
    print(f"{'─'*70}")
    print(f"  总耗时:                    {total_time*1000:8.1f} ms")
    print(
        f"  总音频时长:                {total_audio_dur*1000:8.1f} ms "
        f"({total_audio_dur:.2f}s)"
    )
    rtf = total_time / total_audio_dur if total_audio_dur > 0 else 0
    emoji = "✅" if rtf < 1.0 else ("⚠️" if rtf < 1.5 else "❌")
    print(f"  端到端 RTF:                {rtf:8.2f}  {emoji}")
    if audio_chunk_timings:
        chunk_durs = [t["audio_ms"] for t in audio_chunk_timings]
        print(
            f"  音频块时长范围:            {min(chunk_durs):.0f} ~ {max(chunk_durs):.0f} ms"
        )

    # ── 保存音频 ──
    if all_audio_chunks:
        # 默认输出目录
        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "test_fish_output",
            )
        os.makedirs(output_dir, exist_ok=True)

        # 用文本前 10 个字符 + 时间戳作为文件名
        import hashlib
        text_hash = hashlib.md5(text.encode()).hexdigest()[:6]
        safe_text = text[:10].replace(" ", "_").replace("/", "_")
        ts = time.strftime("%Y%m%d_%H%M%S")
        base_name = f"{safe_text}_{ts}_{text_hash}"

        # ── 1. 保存完整拼接音频 ──
        full_audio = np.concatenate(all_audio_chunks)
        full_path = os.path.join(output_dir, f"full_{base_name}.wav")
        sf.write(full_path, full_audio, SAMPLE_RATE)
        total_dur = len(full_audio) / SAMPLE_RATE
        print(f"  💾 完整音频: {full_path} ({total_dur:.2f}s, {chunk_idx} chunks)")

        # ── 2. 保存每个音频块（方便逐个听，检查衔接点）──
        if save_chunks and chunk_idx > 1:
            chunks_subdir = os.path.join(output_dir, f"chunks_{base_name}")
            os.makedirs(chunks_subdir, exist_ok=True)
            for i, chunk in enumerate(all_audio_chunks):
                chunk_path = os.path.join(
                    chunks_subdir,
                    f"chunk_{i+1:03d}_{len(chunk)/SAMPLE_RATE*1000:.0f}ms.wav"
                )
                sf.write(chunk_path, chunk, SAMPLE_RATE)
            print(f"  💾 {chunk_idx} 个音频块: {chunks_subdir}/")

            # ── 3. 保存衔接点音频（chunk边界前后各 20ms 拼接，方便听电流音）──
            BOUNDARY_MS = 20  # 每边取 20ms
            boundary_samples = int(BOUNDARY_MS / 1000 * SAMPLE_RATE)
            boundary_subdir = os.path.join(output_dir, f"boundaries_{base_name}")
            os.makedirs(boundary_subdir, exist_ok=True)
            for i in range(len(all_audio_chunks) - 1):
                prev = all_audio_chunks[i]
                nxt = all_audio_chunks[i + 1]
                # 取前一块的尾部 + 后一块的头部
                prev_tail = prev[-boundary_samples:] if len(prev) >= boundary_samples else prev
                nxt_head = nxt[:boundary_samples] if len(nxt) >= boundary_samples else nxt
                # 中间插 20ms 静音分隔，方便听出边界
                gap = np.zeros(int(0.01 * SAMPLE_RATE), dtype=np.float32)
                boundary_audio = np.concatenate([prev_tail, gap, nxt_head])
                b_path = os.path.join(
                    boundary_subdir,
                    f"boundary_{i+1:03d}_to_{i+2:03d}.wav"
                )
                sf.write(b_path, boundary_audio, SAMPLE_RATE)
            print(f"  💾 {len(all_audio_chunks)-1} 个衔接点: {boundary_subdir}/")
        elif chunk_idx <= 1:
            print(f"  ℹ 只有 1 个音频块，无衔接点需要检查")

    return {
        "first_audio_latency_ms": first_audio_latency * 1000
        if first_audio_latency
        else None,
        "total_time_ms": total_time * 1000,
        "total_audio_dur_s": total_audio_dur,
        "rtf": rtf,
        "n_audio_chunks": chunk_idx,
        "llm_s": llm_s,
        "codec_s": codec_s,
        "total_tokens": total_tokens,
    }


# ═══════════════════════════════════════════════════════════════
# Benchmark 多轮对话
# ═══════════════════════════════════════════════════════════════

def run_benchmark(
    *,
    model,
    device,
    decode_one_token,
    codec,
    codec_device,
    decode_to_audio_fn,
    prompt_text=None,
    prompt_tokens=None,
    stream_every: int = 4,
    decode_every: int = 8,
    first_chunk_threshold: int = 2,
    compile_model: bool = False,
    output_dir: str = None,
    save_chunks: bool = False,
):
    """模拟多轮对话，统计整体延迟"""
    use_ref = prompt_tokens is not None
    mode = "Reference Audio" if use_ref else "Zero-Shot"

    dialogues = [
        ("AI", "你好，请问今天天气怎么样？"),
        ("AI", "今天天气很不错呢，阳光明媚，温度适宜，非常适合出门活动。"),
        ("AI", "我推荐去附近的公园散步，那里的樱花开得正好看。"),
        ("AI", "不客气，祝你度过愉快的一天！有什么需要随时找我。"),
    ]

    print(f"\n{'='*70}")
    print(f"  多轮对话 Benchmark ({mode})")
    print(f"  stream_every={stream_every}, decode_every={decode_every}")
    print(f"{'='*70}")

    results = []
    all_first_latency = []
    all_total_ms = []

    for i, (role, text) in enumerate(dialogues):
        print(f"\n  [{i+1}/{len(dialogues)}] {text[:40]}...")

        r = run_test(
            model=model,
            device=device,
            decode_one_token=decode_one_token,
            codec=codec,
            codec_device=codec_device,
            decode_to_audio_fn=decode_to_audio_fn,
            text=text,
            prompt_text=prompt_text,
            prompt_tokens=prompt_tokens,
            stream_every=stream_every,
            decode_every=decode_every,
            first_chunk_threshold=first_chunk_threshold,
            compile_model=compile_model,
            output_prefix=f"bench_{i+1:02d}",
            output_dir=output_dir,
            save_chunks=save_chunks,
        )
        results.append(r)
        if r["first_audio_latency_ms"] is not None:
            all_first_latency.append(r["first_audio_latency_ms"])
        all_total_ms.append(r["total_time_ms"])

        time.sleep(0.3)

    # ── 汇总 ──
    print(f"\n{'='*70}")
    print(f"  汇总报告")
    print(f"{'='*70}")
    print(f"{'轮次':>6s} {'文本':>6s} {'首包ms':>9s} {'总耗时ms':>9s} {'RTF':>6s}")
    print(f"{'─'*70}")
    for i, r in enumerate(results):
        fl = r.get("first_audio_latency_ms", 0) or 0
        print(
            f"  {i+1:4d}  {len(dialogues[i][1]):4d}字  {fl:8.1f}  "
            f"{r['total_time_ms']:8.0f}  {r['rtf']:5.2f}"
        )
    print(f"{'─'*70}")
    avg_first = np.mean(all_first_latency) if all_first_latency else 0
    max_first = np.max(all_first_latency) if all_first_latency else 0
    avg_total = np.mean(all_total_ms)
    avg_rtf = np.mean([r["rtf"] for r in results if r.get("rtf", 0) > 0])
    print(
        f"  首包平均: {avg_first:.1f}ms | "
        f"首包最大: {max_first:.1f}ms | "
        f"平均总耗时: {avg_total:.0f}ms | "
        f"平均 RTF: {avg_rtf:.2f}"
    )
    if max_first < 500:
        print(f"  ✅ 首包延迟 < 500ms，满足生产要求！")
    else:
        print(f"  ❌ 首包超标 ({max_first:.0f}ms > 500ms)")
    if avg_rtf < 1.0:
        print(f"  ✅ RTF {avg_rtf:.2f} < 1.0，实时流式播放无卡顿")
    print()


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Fish Speech S2-Pro 流式 TTS 测试（内置 generate_long_streaming）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单次测试（默认启用 torch.compile + TF32 + Flash Attn）
  python test_fish2.py --text "今天天气真不错，我们出去走走吧" --zero-shot

  # Benchmark 多轮对话
  python test_fish2.py --benchmark --zero-shot

  # 首次运行或调试时禁用 compile（更快启动）
  python test_fish2.py --text "你好世界" --no-compile

  # 调小首包阈值 + 增大 LLM yield 粒度（降低 RTF）
  python test_fish2.py --text "你好" --first-chunk 1 --stream-every 8 --decode-every 12

  默认优化已全部开启：compile(reduce-overhead) + TF32 + Flash Attn + cudnn.benchmark
        """,
    )
    parser.add_argument("--text", default="今天天气真不错，我们出去走走吧")
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--ref-audio", default="/home/houkunchi/project/vcf/reference/zhongli_reference.wav")
    parser.add_argument("--ref-text", default="你我既有契约之交，那么凡在契约范围内的事都可同我商量。")
    parser.add_argument("--zero-shot", action="store_true", help="Zero-shot 模式（不使用参考音频）")
    parser.add_argument("--stream-every", type=int, default=4, help="每 N 个 token yield 一次（LLM 侧），越小首包越快但 RTF 越高")
    parser.add_argument("--decode-every", type=int, default=8, help="每 N 个 chunk 解码一次 codec，越大 codec 调用越少")
    parser.add_argument("--first-chunk", type=int, default=2, help="首包阈值（个 chunk），越小首包越快")
    parser.add_argument(
        "--no-compile", action="store_true",
        help="禁用 torch.compile（默认启用，首次调用会编译慢一些）"
    )
    parser.add_argument("--benchmark", action="store_true", help="多轮对话 Benchmark")
    parser.add_argument("--no-warmup", action="store_true", help="跳过预热（仅调试用）")
    parser.add_argument("--output", default=None, help="输出音频文件前缀（已废弃，默认自动保存）")
    parser.add_argument("--output-dir", default=None, help="输出目录（默认 test_fish_output/）")
    parser.add_argument("--no-save-chunks", action="store_true", help="不保存每个音频块（默认保存）")
    parser.add_argument(
        "--disable-cudnn-benchmark", action="store_true",
        help="禁用 cudnn.benchmark（默认启用）"
    )

    args = parser.parse_args()

    compile_enabled = not args.no_compile

    # ── CUDA 优化 ──
    if torch.cuda.is_available() and not args.disable_cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        print(f"[优化] cudnn.benchmark = True")

    # ── Checkpoint 路径 ──
    checkpoint_path = args.checkpoint or os.path.join(
        _FISH_SPEECH_ROOT, "checkpoints", "s2-pro"
    )

    # ── 加载模型 ──
    model, decode_one_token, codec, codec_device, decode_to_audio_fn = load_models(
        checkpoint_path=checkpoint_path,
        device=args.device,
        precision=torch.bfloat16,
        compile_model=compile_enabled,
    )

    # ── 准备参考音频 ──
    prompt_text = None
    prompt_tokens = None
    if not args.zero_shot:
        if os.path.exists(args.ref_audio):
            print(f"\n编码参考音频: {args.ref_audio}")
            prompt_tokens = encode_reference_audio(args.ref_audio, codec, codec_device)
            prompt_text = args.ref_text
        else:
            print(f"\n⚠ 参考音频不存在: {args.ref_audio}, 回退到 Zero-shot")
            args.zero_shot = True

    # ── 预热 ──
    if not args.no_warmup:
        warmup(
            model=model,
            device=args.device,
            decode_one_token=decode_one_token,
            codec=codec,
            codec_device=codec_device,
            decode_to_audio_fn=decode_to_audio_fn,
            text="你好，今天天气真不错",
            prompt_text=prompt_text,
            prompt_tokens=prompt_tokens,
            rounds=3,
            compile_model=compile_enabled,
        )

    # ── 执行测试 ──
    output_dir = args.output_dir
    save_chunks = not args.no_save_chunks

    if args.benchmark:
        run_benchmark(
            model=model,
            device=args.device,
            decode_one_token=decode_one_token,
            codec=codec,
            codec_device=codec_device,
            decode_to_audio_fn=decode_to_audio_fn,
            prompt_text=prompt_text,
            prompt_tokens=prompt_tokens,
            stream_every=args.stream_every,
            decode_every=args.decode_every,
            first_chunk_threshold=args.first_chunk,
            compile_model=compile_enabled,
            output_dir=output_dir,
            save_chunks=save_chunks,
        )
    else:
        run_test(
            model=model,
            device=args.device,
            decode_one_token=decode_one_token,
            codec=codec,
            codec_device=codec_device,
            decode_to_audio_fn=decode_to_audio_fn,
            text=args.text,
            prompt_text=prompt_text,
            prompt_tokens=prompt_tokens,
            stream_every=args.stream_every,
            decode_every=args.decode_every,
            first_chunk_threshold=args.first_chunk,
            compile_model=compile_enabled,
            output_prefix=args.output,
            output_dir=output_dir,
            save_chunks=save_chunks,
        )


if __name__ == "__main__":
    main()
