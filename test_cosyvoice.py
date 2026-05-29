"""
CosyVoice 音色克隆 + 流式 TTS 测试脚本
- 预热阶段：加载模型、提取参考音频声纹并注册
- 推理阶段：流式 TTS 使用克隆音色
用法: python test_cosyvoice.py
"""
import sys
import os
import time
import traceback

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
COSYVOICE_DIR = os.path.join(PROJECT_DIR, 'CosyVoice')
sys.path.insert(0, os.path.join(COSYVOICE_DIR, 'third_party', 'Matcha-TTS'))
sys.path.insert(0, COSYVOICE_DIR)

MODEL_DIR = os.path.join(COSYVOICE_DIR, 'pretrained_models', 'CosyVoice-300M-SFT')
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'test_audio')
os.makedirs(OUTPUT_DIR, exist_ok=True)

REF_AUDIO = os.path.join(PROJECT_DIR, 'reference', 'zhongli_reference.wav')
REF_TEXT = "你我既有契约之交，那么凡在契约范围内的事都可同我商量。"
CLONE_SPK_ID = "zhongli_clone"

cosyvoice = None
warmup_done = False
warmup_time = 0.0


def warmup():
    """预热：加载模型 + 提取并注册参考音频声纹（只执行一次）"""
    global cosyvoice, warmup_done, warmup_time

    if warmup_done:
        print("已预热，跳过")
        return

    print("=" * 60)
    print("预热阶段")
    print("=" * 60)

    t_total = time.perf_counter()

    # --- 1. 检查模型 ---
    print("\n[1] 检查模型文件...")
    required = ['llm.pt', 'flow.pt', 'hift.pt', 'campplus.onnx',
                'speech_tokenizer_v1.onnx', 'cosyvoice.yaml']
    for f in required:
        path = os.path.join(MODEL_DIR, f)
        if os.path.exists(path):
            print(f"  ✓ {f}")
        else:
            raise FileNotFoundError(f"缺失模型文件: {f}")

    # --- 2. 检查参考音频 ---
    print("\n[2] 检查参考音频...")
    if not os.path.exists(REF_AUDIO):
        raise FileNotFoundError(f"参考音频不存在: {REF_AUDIO}")
    print(f"  ✓ {REF_AUDIO}")
    print(f"  参考文本: \"{REF_TEXT}\"")

    # --- 3. 加载模型 ---
    print("\n[3] 加载 CosyVoice 模型...")
    from cosyvoice.cli.cosyvoice import AutoModel
    t0 = time.perf_counter()
    cosyvoice = AutoModel(model_dir=MODEL_DIR, fp16=True)
    t_load = time.perf_counter() - t0
    print(f"  ✓ 加载完成 ({t_load:.1f}s)")
    print(f"  采样率: {cosyvoice.sample_rate}Hz")
    print(f"  预置说话人: {cosyvoice.list_available_spks()}")

    # --- 3.5 调整流式分块参数（减小首块延迟） ---
    m = cosyvoice.model
    import numpy as np

    old_values = {
        'mel_cache_len': m.mel_cache_len,
        'source_cache_len': m.source_cache_len,
        'token_min_hop_len': m.token_min_hop_len,
        'token_max_hop_len': m.token_max_hop_len,
        'stream_scale_factor': m.stream_scale_factor,
    }

    # NOTE: token_overlap_len/mel_overlap_len 不可改，flow_matching.py 硬编码了 34
    m.mel_cache_len = 8
    m.source_cache_len = int(m.mel_cache_len * 256)
    m.speech_window = np.hamming(2 * m.source_cache_len)
    m.token_min_hop_len = 5
    m.token_max_hop_len = 30
    m.stream_scale_factor = 1.5

    print(f"\n  流式分块参数:")
    for k, old in old_values.items():
        new = getattr(m, k)
        print(f"    {k}: {old} → {new}")

    # --- 4. 注册音色（提取参考音频声纹） ---
    print(f"\n[4] 提取并注册参考音频声纹 (id={CLONE_SPK_ID})...")
    t0 = time.perf_counter()
    success = cosyvoice.add_zero_shot_spk(REF_TEXT, REF_AUDIO, CLONE_SPK_ID)
    t_spk = time.perf_counter() - t0
    if success:
        print(f"  ✓ 声纹注册成功 ({t_spk:.1f}s)")
    else:
        print(f"  ✗ 声纹注册失败")
        raise RuntimeError("声纹注册失败")

    # --- 5. 预热推理（触发 CUDA kernel 编译） ---
    print("\n[5] 预热推理（触发首次 CUDA 编译）...")
    t0 = time.perf_counter()
    list(cosyvoice.inference_zero_shot(
        "测试预热",
        REF_TEXT, REF_AUDIO, CLONE_SPK_ID, stream=False
    ))
    t_infer = time.perf_counter() - t0
    print(f"  ✓ 预热推理完成 ({t_infer:.1f}s)")

    warmup_time = time.perf_counter() - t_total
    warmup_done = True
    print(f"\n预热总耗时: {warmup_time:.1f}s")
    print("=" * 60)


def stream_tts(text: str):
    """流式 TTS + 音色克隆（每次返回一个音频块）"""
    import torch
    import torchaudio
    from datetime import datetime
    import cosyvoice.cli.model as _model_module

    if not warmup_done:
        raise RuntimeError("请先调用 warmup()")

    print(f"\n─ TTS: \"{text[:40]}...\" ─")

    _real_sleep = _model_module.time.sleep

    def _fast_poll(_s):
        return _real_sleep(_s * 0.2)

    t_start = time.perf_counter()
    chunks = []
    prev_t = None

    _model_module.time.sleep = _fast_poll
    try:
        gen = enumerate(cosyvoice.inference_zero_shot(
            text, REF_TEXT, REF_AUDIO, CLONE_SPK_ID, stream=True
        ))
        for i, result in gen:
            now = time.perf_counter()
            now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            elapsed = (now - t_start) * 1000
            gap = (now - prev_t) * 1000 if prev_t is not None else 0
            prev_t = now

            chunk = result['tts_speech']
            chunk_dur = chunk.shape[-1] / cosyvoice.sample_rate
            chunks.append(chunk)
            print(f"  [{now_str}] 块{i}: 音频{chunk_dur*1000:.0f}ms | 累计{elapsed:.0f}ms | 间隔{gap:.0f}ms")
    finally:
        _model_module.time.sleep = _real_sleep

    t_total = time.perf_counter() - t_start
    full = torch.cat(chunks, dim=1)
    duration = full.shape[-1] / cosyvoice.sample_rate
    print(f"  总计: {len(chunks)}块, {duration:.2f}s, {t_total:.1f}s, RTF={t_total/duration:.2f}x")
    return full


def main():
    print("=" * 60)
    print("CosyVoice 音色克隆 + 流式 TTS 测试")
    print("=" * 60)
    print(f"模型:  {MODEL_DIR}")
    print(f"参考:  {REF_AUDIO}")
    print(f"输出:  {OUTPUT_DIR}")

    try:
        # ─── 预热（只调用一次） ───
        warmup()

        # ─── 流式推理（可多次调用） ───
        import torchaudio

        test_lines = [
            "这位旅行者，欢迎来到璃月。我是钟离，岩王帝君的契约之约。",
            "契约既成，食言者当受食岩之罚。",
            "你我既有契约之交，那么凡在契约范围内的事都可同我商量。",
        ]

        for idx, line in enumerate(test_lines):
            audio = stream_tts(line)
            out_path = os.path.join(OUTPUT_DIR, f"cosyvoice_clone_{idx+1}.wav")
            torchaudio.save(out_path, audio, cosyvoice.sample_rate)
            print(f"  ✓ 保存: {out_path}")

        print("\n" + "=" * 60)
        print("测试完成!")
        print(f"生成音频: {OUTPUT_DIR}/")
        print(f"预热耗时: {warmup_time:.1f}s")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()