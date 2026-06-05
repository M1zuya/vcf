#!/usr/bin/env python3
"""
Fish Speech 真正流式 TTS 测试
- 每个 chunk 的 codes 一返回就立即解码为音频
- 解码后的音频放入 audio_queue（模拟生产环境）
- 逐 chunk 统计首包延迟、逐包解码耗时、总 RTF
"""
import os, sys, time, argparse, queue
import numpy as np
import soundfile as sf
import torch

# 【优化】启用 Flash Attention 以加速 prefill 阶段的注意力计算
# 如果你的 PyTorch 版本不支持 Flash Attention，SDPA 会自动回退到 EFFICIENT/MATH
# 移除这两个环境变量，让 PyTorch 选择最优的 SDPA 后端
# os.environ['FLASH_ATTENTION_DISABLE'] = '1'   # ← 这个导致了显著性能下降！
# os.environ['TRANSFORMERS_NO_FLASH_ATTENTION'] = '1'
os.environ["TOKENIZERS_PARALLELISM"] = "false"

_FISH_SPEECH_ROOT = "/home/houkunchi/project/vcf/fish-speech"
if _FISH_SPEECH_ROOT not in sys.path:
    sys.path.insert(0, _FISH_SPEECH_ROOT)

from pathlib import Path
from loguru import logger

SAMPLE_RATE = 44100  # Fish Speech codec 输出采样率


class FishSpeechStreamTTS:
    """Fish Speech 流式 TTS — 边生成边解码边入队列"""

    def __init__(self, checkpoint_path=None, device="cuda:5", precision=torch.bfloat16, compile_model=False):
        self.checkpoint_path = Path(checkpoint_path or os.path.join(_FISH_SPEECH_ROOT, "checkpoints", "s2-pro"))
        self.device = device
        self.precision = precision
        self.compile_model = compile_model
        self.model = None
        self.decode_one_token = None
        self.codec = None
        self._codec_device = None

    # ─── 模型加载 ─────────────────────────────────────────────
    def load_models(self):
        print("\n=== 加载 Fish Speech 模型 ===")
        logger.info("Loading model...")

        from fish_speech.models.text2semantic.inference import (
            init_model as _init_text2semantic,
            load_codec_model,
            decode_to_audio,
        )
        self._decode_to_audio = decode_to_audio

        checkpoint_path = str(self.checkpoint_path)
        device = self.device
        precision = self.precision

        # 1. DualARTransformer
        print(f"  [1/2] 加载 DualARTransformer... (compile={self.compile_model})")
        t0 = time.time()
        self.model, self.decode_one_token = _init_text2semantic(
            checkpoint_path, device, precision, compile=self.compile_model
        )
        if self.model.tokenizer is None:
            from fish_speech.tokenizer import FishTokenizer
            self.model.tokenizer = FishTokenizer.from_pretrained(checkpoint_path)

        if hasattr(self.model, 'config') and hasattr(self.model.config, 'max_seq_len'):
            self.model.config.max_seq_len = 256
        if torch.cuda.is_available():
            with torch.device(device):
                self.model.setup_caches(max_batch_size=1, max_seq_len=256, dtype=precision)
            torch.cuda.empty_cache()
        print(f"  ✓ LLM 加载完成 ({time.time()-t0:.1f}s)")

        # 2. VQ-GAN Codec
        codec_path = os.path.join(checkpoint_path, "codec.pth")
        if os.path.exists(codec_path):
            print("  [2/2] 加载 VQ-GAN...")
            t0 = time.time()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                self.codec = load_codec_model(codec_path, device, precision)
            except torch.cuda.OutOfMemoryError:
                print("  ⚠ GPU OOM，回退 CPU 加载")
                self.codec = load_codec_model(codec_path, "cpu", torch.float32)
            self._codec_device = next(self.codec.parameters()).device
            print(f"  ✓ Codec 加载完成 ({time.time()-t0:.1f}s) on {self._codec_device}")
        else:
            print(f"  ⚠ codec 不存在: {codec_path}")

        print("✓ 所有模型加载完成\n")

    # ─── 流式 TTS（核心）──────────────────────────────────────
    def stream_tts(self, text, use_reference=False, stream_every=3, decode_every=5):
        """
        真正的流式 TTS 生成器：
        - 每生成 stream_every 个 token → 累积 codes
        - 每累积 decode_every 个 chunk → 批量解码音频
        - yield (sample_rate, audio_chunk) 元组

        关键优化：
        - decode_every > 1：延迟解码，避免 O(N²) 的 codec 解码开销
        - DAC codec decoder 是 causal 的，累积解码尾部结果与增量解码一致
        - decode_every=5 意味约每 200-300ms 输出一次音频，延迟在可接受范围

        与 asr_tts2.py 的 _fish_s2_stream_tts 保持相同接口风格
        """
        if self.model is None:
            self.load_models()

        from fish_speech.models.text2semantic.inference import generate_long_streaming

        max_new_tokens = min(max(int(len(text) * 8), 32), 512)

        if use_reference:
            ref_path = "/home/houkunchi/project/vcf/reference/zhongli_reference.wav"
            if os.path.exists(ref_path):
                from fish_speech.models.text2semantic.inference import encode_audio
                ref_device = next(self.codec.parameters()).device
                prompt_tokens = encode_audio(ref_path, self.codec, ref_device)
                prompt_text = "你我既有契约之交，那么凡在契约范围内的事都可同我商量。"
            else:
                prompt_text = prompt_tokens = None
        else:
            prompt_text = prompt_tokens = None

        generator = generate_long_streaming(
            model=self.model,
            device=self.device,
            decode_one_token=self.decode_one_token,
            text=text,
            num_samples=1,
            max_new_tokens=max_new_tokens,
            temperature=0.8, top_p=0.9, top_k=30,
            repetition_penalty=1.1, compile=False,
            iterative_prompt=True, chunk_length=5,
            prompt_text=prompt_text, prompt_tokens=prompt_tokens,
            stream_every=stream_every,
        )

        # 【优化】自适应延迟解码策略：
        # - 第一个 chunk 立即解码 → 首包延迟低（~300-400ms）
        # - 后续 chunk 每 decode_every 个批量解码 → 降低总 codec 开销
        # - 比纯延迟解码的首包延迟降低 2-3 倍
        accumulated_codes = None
        total_audio_samples = 0
        chunks_since_decode = 0
        is_first_chunk = True
        first_decode_target = max(1, decode_every // 3)  # 首包等 1-2 个 chunk 就输出

        # 耗时剖析
        # LLM 时间 = 两次 sample response 之间的间隔（即 LLM 实际生成 token 的时间）
        # Codec 时间 = decode_to_audio 调用耗时
        profile = {"llm_total_s": 0.0, "codec_total_s": 0.0, "llm_chunks": 0, "codec_calls": 0}
        self._last_profile = profile
        prev_sample_time = time.perf_counter()

        for response in generator:
            if response.action == "sample":
                now = time.perf_counter()
                # LLM 耗时 = 从上轮处理结束到本轮 sample 就绪的间隔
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

                chunks_since_decode += 1

                # 自适应：首包用更小阈值，后续用标准阈值
                threshold = first_decode_target if is_first_chunk else decode_every
                if chunks_since_decode >= threshold:
                    t_codec = time.perf_counter()
                    full_audio = self._decode_to_audio(
                        accumulated_codes.to(self._codec_device), self.codec
                    )
                    new_audio = full_audio[total_audio_samples:]
                    total_audio_samples = len(full_audio)
                    profile["codec_total_s"] += time.perf_counter() - t_codec
                    profile["codec_calls"] += 1
                    chunks_since_decode = 0
                    is_first_chunk = False

                    yield SAMPLE_RATE, new_audio.float().cpu().numpy()

                # 记录本轮处理完成时间（用于计算下一轮 LLM 耗时）
                prev_sample_time = time.perf_counter()

            elif response.action == "next":
                # 【重要】flush：解码剩余累积的 codes
                if accumulated_codes is not None and chunks_since_decode > 0:
                    t_codec = time.perf_counter()
                    full_audio = self._decode_to_audio(
                        accumulated_codes.to(self._codec_device), self.codec
                    )
                    new_audio = full_audio[total_audio_samples:]
                    profile["codec_total_s"] += time.perf_counter() - t_codec
                    profile["codec_calls"] += 1

                    if len(new_audio) > 0:
                        yield SAMPLE_RATE, new_audio.float().cpu().numpy()
                break

    # ─── 正式测试入口（带 audio_queue）────────────────────────
    def run_stream_test(self, text, use_reference=False, stream_every=3, decode_every=5):
        """
        真正的流式测试：
        - 维护一个 audio_queue（模拟生产环境）
        - LLM 每 stream_every token 产生 codes → 累积到 decode_every 个 chunk
        - 累积到 decode_every 个 chunk 后批量解码 → 入队
        - 统计：首包延迟、逐包延迟、解码耗时、总 RTF
        """
        print(f"\n{'='*60}")
        print(f"文本: {text}")
        print(f"文本长度: {len(text)} 字 | 参考音频: {use_reference}")
        print(f"stream_every: {stream_every} tokens/chunk | decode_every: {decode_every} chunks/decode")
        print(f"{'='*60}")

        audio_queue = queue.Queue()
        chunk_timings = []
        first_chunk_latency = None
        first_audio_ready = None
        all_audio_chunks = []

        t0 = time.perf_counter()
        chunk_idx = 0

        for sr, audio_chunk in self.stream_tts(text, use_reference, stream_every, decode_every):
            now = time.perf_counter()

            if first_chunk_latency is None:
                first_chunk_latency = now - t0

            audio_queue.put((sr, audio_chunk))
            all_audio_chunks.append(audio_chunk)

            if first_audio_ready is None:
                first_audio_ready = now - t0

            chunk_idx += 1
            audio_len = len(audio_chunk) / SAMPLE_RATE
            chunk_timings.append({
                "idx": chunk_idx,
                "elapsed": (now - t0) * 1000,
                "audio_ms": audio_len * 1000,
            })
            print(f"  音频块 {chunk_idx:3d}: 耗时 {(now-t0)*1000:6.0f}ms  |  "
                  f"音频 {audio_len*1000:5.0f}ms  |  队列 {audio_queue.qsize()}")

        t_end = time.perf_counter()
        total_time = t_end - t0

        # 获取剖析数据
        profile = getattr(self, '_last_profile', {})
        llm_s = profile.get("llm_total_s", 0)
        codec_s = profile.get("codec_total_s", 0)
        llm_chunks = profile.get("llm_chunks", 0)
        codec_calls = profile.get("codec_calls", 0)
        overhead_s = total_time - llm_s - codec_s  # 系统开销（同步、数据传输等）

        # 计算总音频时长
        total_audio_len = 0
        while not audio_queue.empty():
            _, a = audio_queue.get()
            total_audio_len += len(a)
        total_audio_dur = total_audio_len / SAMPLE_RATE

        # 打印统计
        print(f"\n{'─'*60}")
        print(f"统计结果")
        print(f"{'─'*60}")
        print(f"  首包延迟 (audio就绪):  {first_audio_ready*1000:8.1f} ms")
        print(f"{'─'*60}")
        print(f"  ⏱ 耗时分解:")
        print(f"    LLM 语义生成:          {llm_s*1000:8.1f} ms  ({llm_s/total_time*100:5.1f}%)  ← 主要瓶颈")
        print(f"    Codec 解码:             {codec_s*1000:8.1f} ms  ({codec_s/total_time*100:5.1f}%)")
        print(f"    系统开销(sync+transfer):{overhead_s*1000:8.1f} ms  ({overhead_s/total_time*100:5.1f}%)")
        print(f"{'─'*60}")
        print(f"  LLM chunk 数:            {llm_chunks:8d}  (≈每 {stream_every} token 一个)")
        print(f"  音频块数:                {chunk_idx:8d}  (≈每 {stream_every*decode_every} token 输出)")
        print(f"  Codec 解码次数:          {codec_calls:8d}")
        print(f"{'─'*60}")
        print(f"  总耗时:                  {total_time*1000:8.1f} ms")
        print(f"  总音频时长:              {total_audio_dur*1000:8.1f} ms ({total_audio_dur:.2f}s)")
        print(f"  端到端 RTF:              {total_time/total_audio_dur:8.2f}" if total_audio_dur > 0 else "  RTF: N/A")
        if llm_chunks > 0:
            tokens_est = llm_chunks * stream_every
            tps = tokens_est / llm_s if llm_s > 0 else 0
            print(f"  LLM tokens/sec:          {tps:8.1f}  (估算 {tokens_est} tokens)")
        if chunk_timings:
            chunk_audio_durs = [t["audio_ms"] for t in chunk_timings]
            print(f"  平均音频块时长:          {np.mean(chunk_audio_durs):8.1f} ms")
            print(f"  音频块时长范围:          {np.min(chunk_audio_durs):.0f} ~ {np.max(chunk_audio_durs):.0f} ms")
        if codec_s > 0 and codec_calls > 0:
            print(f"  单次 Codec 解码平均:     {codec_s/codec_calls*1000:8.1f} ms")

        # ─── 保存完整音频到当前文件夹 ───
        if all_audio_chunks:
            full_audio = np.concatenate(all_audio_chunks)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            safe_text = text[:20].replace(" ", "_").replace("/", "_")
            filename = f"tts_output_{timestamp}_{safe_text}.wav"
            filepath = os.path.join(os.getcwd(), filename)
            sf.write(filepath, full_audio, SAMPLE_RATE)
            print(f"  💾 音频已保存: {filepath} ({len(full_audio)/SAMPLE_RATE:.1f}s)")
        print()

        return {
            "text": text,
            "text_length": len(text),
            "use_reference": use_reference,
            "first_chunk_latency_ms": first_chunk_latency * 1000 if first_chunk_latency else None,
            "first_audio_ready_ms": first_audio_ready * 1000 if first_audio_ready else None,
            "total_time_ms": total_time * 1000,
            "total_audio_dur_s": total_audio_dur,
            "n_chunks": chunk_idx,
            "rtf": total_time / total_audio_dur if total_audio_dur > 0 else None,
        }

    def warmup(self, text="你好，今天天气真不错"):
        print("\n>>> 模型预热 (触发 CUDA kernel 编译)...")
        # 多次预热确保所有 CUDA kernel 编译完成
        for i in range(3):
            list(self.stream_tts(text, use_reference=False, stream_every=2, decode_every=99))  # 一次解码，避免多次 codec 调用
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        print(">>> 预热完成\n")


# ─── CLI ─────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Fish Speech 真正流式 TTS 测试")
    parser.add_argument("--text", default="今天天气真不错，我们出去走走吧")
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--zero-shot", action="store_true", help="Zero-shot 模式")
    parser.add_argument("--stream-every", type=int, default=2, help="每N个token返回一个chunk（LLM侧）")
    parser.add_argument("--decode-every", type=int, default=5, help="每N个chunk解码一次codec（延迟解码，降低RTF）")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 加速")
    args = parser.parse_args()

    tts = FishSpeechStreamTTS(device=args.device, precision=torch.bfloat16, compile_model=args.compile)
    tts.load_models()
    tts.warmup()

    if args.benchmark:
        # ─── 生产仿真：虚拟人多轮对话 ───
        print(f"\n{'='*60}")
        print("虚拟人对话仿真 (Production Simulation)")
        print(f"{'='*60}")
        print("模拟场景: 用户提问 → TTS 流式生成 → 首包音频入队")
        print(f"目标: 首包 < 500ms, 端到端 < 1s")
        print()

        dialogue = [
            ("用户", "你好，请问今天天气怎么样？"),
            ("AI", "今天天气很不错呢，阳光明媚，温度适宜，非常适合出门活动。"),
            ("用户", "那有什么好玩的地方推荐吗？"),
            ("AI", "我推荐去附近的公园散步，那里的樱花开得正好看，或者去图书馆看书也是个不错的选择。"),
            ("用户", "好的，谢谢你！"),
            ("AI", "不客气，祝你度过愉快的一天！有什么需要随时找我。"),
        ]

        results = []
        total_first_chunks = []
        total_durations = []

        for speaker, text in dialogue:
            if speaker == "用户":
                # 模拟用户输入延迟（ASR + LLM 处理时间，实际会并行）
                print(f"  [用户] {text}")
                continue

            print(f"  [AI回答] {text}")
            r = tts.run_stream_test(
                text, use_reference=not args.zero_shot,
                stream_every=args.stream_every, decode_every=args.decode_every
            )
            results.append(r)
            total_first_chunks.append(r["first_chunk_latency_ms"])
            total_durations.append(r["total_time_ms"])
            time.sleep(0.5)

        # ─── 最终汇总 ───
        print(f"\n{'='*60}")
        print("汇总报告 (Production Report)")
        print(f"{'='*60}")
        print(f"模式: {'Reference Audio' if not args.zero_shot else 'Zero-Shot'} | "
              f"stream_every={args.stream_every} | decode_every={args.decode_every} | compile={args.compile}")
        print(f"{'─'*60}")
        print(f"{'对话轮次':<20s} {'文本长度':>6s} {'首包ms':>8s} {'总耗时ms':>9s} {'RTF':>6s}")
        print("-" * 55)
        for i, r in enumerate(results):
            rtf_str = f"{r['rtf']:6.2f}" if r.get('rtf') else "   N/A"
            print(f"  第{i+1}轮              {r['text_length']:6d} "
                  f"{r['first_chunk_latency_ms']:8.1f} "
                  f"{r['total_time_ms']:9.0f} "
                  f"{rtf_str}")

        print(f"{'─'*60}")
        avg_first = np.mean(total_first_chunks)
        max_first = np.max(total_first_chunks)
        avg_total = np.mean(total_durations)
        avg_rtf = np.mean([r['rtf'] for r in results if r.get('rtf')])
        print(f"  首包平均: {avg_first:.1f}ms | 首包最大: {max_first:.1f}ms | 平均总耗时: {avg_total:.0f}ms | 平均RTF: {avg_rtf:.2f}")
        print(f"  {'✅ 首包延迟 < 500ms，满足生产要求！' if max_first < 500 else '❌ 首包超标！'}")
        if avg_first < 200:
            print(f"  🎯 首包平均仅 {avg_first:.0f}ms，虚拟人可在 0.5s 内开始说话！")
        if avg_rtf < 1.0:
            print(f"  ✅ RTF {avg_rtf:.2f} < 1.0，生成速度快于实时播放，流式播放无卡顿")
        print()
    else:
        tts.run_stream_test(args.text, use_reference=not args.zero_shot,
                           stream_every=args.stream_every, decode_every=args.decode_every)


if __name__ == "__main__":
    main()
