"""
MiniMind-O 真正的流式 TTS 测试
参考 web_demo.py 的 stream_pcm 实现
"""
import os
import sys
import time
import torch
import numpy as np
from scipy.io import wavfile
import soundfile as sf
import librosa

sys.path.insert(0, '/home/houkunchi/project/vcf/minimind-o/scripts')
sys.path.insert(0, '/home/houkunchi/project/vcf/minimind-o')

os.environ['CUDA_VISIBLE_DEVICES'] = '2'

from transformers import AutoTokenizer, MimiModel
from model.model_omni import MiniMindOmni, OmniConfig

minimind_path = '/home/houkunchi/project/vcf/minimind-o'
MODEL_PATH = os.path.join(minimind_path, "scripts", "minimind-3o")
CHECKPOINT_PATH = os.path.join(minimind_path, "out", "sft_omni_768.pth")
MIMI_PATH = os.path.join(minimind_path, "model", "mimi")

if torch.cuda.is_available():
    DEVICE = 'cuda'
    DTYPE = torch.float16
else:
    DEVICE = 'cpu'
    DTYPE = torch.float32
    print("[警告] GPU 不可用，使用 CPU 运行")

print("=" * 60)
print("MiniMind-O 真正的流式 TTS 测试")
print("=" * 60)

print("\n[1] 加载 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("[2] 加载模型...")
_model = MiniMindOmni(
    OmniConfig(hidden_size=768, num_hidden_layers=8, use_moe=False),
    audio_encoder_path=None, vision_model_path=None
)
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
_model.load_state_dict(checkpoint, strict=False)
_model = _model.to(DEVICE).to(DTYPE).eval()
print(f"[2] 模型已加载，参数: {sum(p.numel() for p in _model.parameters()) / 1e6:.2f}M")

print("[3] 加载 Mimi 音频解码器...")
mimi_model = MimiModel.from_pretrained(MIMI_PATH).eval()
mimi_model = mimi_model.to(DEVICE).to(DTYPE)
print("[3] Mimi 加载完成")

print("[4] 加载 SenseVoice...")
sensevoice_path = os.path.join(minimind_path, "model", "SenseVoiceSmall")
audio_encoder, audio_processor = MiniMindOmni.load_sensevoice(sensevoice_path)
if audio_encoder:
    audio_encoder = audio_encoder.to(DEVICE).eval()  # 保持 float32
object.__setattr__(_model, 'audio_encoder', audio_encoder)
object.__setattr__(_model, 'audio_processor', audio_processor)
print("[4] SenseVoice 加载完成")

# 加载 CAM++ 说话人模型
try:
    import torchaudio
    from modelscope.models.audio.sv.DTDNN import CAMPPlus
    campplus = CAMPPlus(feat_dim=80, embedding_size=192, growth_rate=32, bn_size=4,
                         init_channels=128, config_str='batchnorm-relu', memory_efficient=True)
    campplus_path = os.path.join(minimind_path, 'model', 'campplus', 'campplus_cn_common.pt')
    sd = torch.load(campplus_path, map_location='cpu')
    campplus.load_state_dict({k: v.float() for k, v in sd.items()})
    campplus = campplus.eval().to(DEVICE)
    mel_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=512, win_length=400, hop_length=160,
        n_mels=80, f_min=20, f_max=7600, norm='slaney', mel_scale='slaney'
    ).to(DEVICE)
    print("[5] CAM++ 说话人模型加载完成")
except Exception as e:
    print(f"[5] CAM++ 加载失败: {e}")
    campplus = None
    mel_fn = None

print("\n初始化完成！")
print("=" * 60)

# 加载音色文件
VOICES_PATH = os.path.join(minimind_path, 'model', 'speaker', 'voices.pt')
if os.path.exists(VOICES_PATH):
    VOICES = torch.load(VOICES_PATH, map_location='cpu')
    print(f"✓ 已加载音色: {list(VOICES.keys())}")
else:
    VOICES = {}
    print("⚠ 未找到音色文件")

# 构建自定义音色的函数
def build_clone_voice(audio_path):
    import librosa
    import math
    
    # 使用与官方相同的方式：读取音频并加速 1.5 倍
    # 这样可以让音色听起来更清晰自然
    try:
        from pydub import AudioSegment
        seg = AudioSegment.from_file(audio_path).set_channels(1).set_sample_width(2)
        if len(seg) < 1000:
            print(f"⚠ 录音太短（{len(seg)}ms），至少需要 1 秒")
        
        # 官方处理：加速 1.5 倍
        try:
            seg = seg.speedup(playback_speed=1.5, chunk_size=150, crossfade=25)
        except Exception:
            seg = seg.speedup(playback_speed=1.5)
        
        seg24 = seg.set_frame_rate(24000)
        seg16 = seg.set_frame_rate(16000)
        w24 = torch.tensor(np.frombuffer(seg24.raw_data, dtype=np.int16).astype(np.float32) / 32768.0)
        w16 = torch.tensor(np.frombuffer(seg16.raw_data, dtype=np.int16).astype(np.float32) / 32768.0)
    except Exception as e:
        # 如果失败，回退到简单的 librosa 加载方式
        print(f"⚠ 音频预处理失败，使用简单加载方式: {e}")
        wav, sr_orig = sf.read(audio_path)
        if len(wav.shape) > 1:
            wav = wav.mean(axis=1)
        if sr_orig != 24000:
            wav24 = librosa.resample(wav, orig_sr=sr_orig, target_sr=24000)
        else:
            wav24 = wav
        if sr_orig != 16000:
            wav16 = librosa.resample(wav, orig_sr=sr_orig, target_sr=16000)
        else:
            wav16 = wav
        w24 = torch.tensor(wav24, dtype=torch.float32)
        w16 = torch.tensor(wav16, dtype=torch.float32)
    
    mimi_dtype = torch.float16 if DEVICE != 'cpu' else torch.float32
    with torch.inference_mode():
        t = w24.unsqueeze(0).unsqueeze(0).to(device=DEVICE, dtype=mimi_dtype)
        codes = mimi_model.encode(t).audio_codes
        SAMPLES_PER_FRAME = 1920
        REF_FRAMES = 300
        nf = math.ceil(w24.shape[-1] / SAMPLES_PER_FRAME)
        ref_codes = codes[0, :8, :nf].cpu()[:, :min(nf, REF_FRAMES)]
    
    spk_emb = None
    if campplus is not None and mel_fn is not None:
        with torch.no_grad():
            mel = mel_fn(w16.unsqueeze(0).to(DEVICE))
            feat = mel.clamp(min=1e-10).log().transpose(1, 2)
            feat = feat - feat.mean(dim=1, keepdim=True)
            spk_emb = campplus(feat).squeeze(0).cpu()
    
    return {'ref_codes': ref_codes, 'spk_emb': spk_emb}

AUDIO_CHUNK_FRAMES = 4
AUDIO_OVERLAP = 2
SAMPLES_PER_FRAME = 1920

def mimi_decode(frames):
    codes = [f for f in frames if f and len(f) == 8]
    if not codes:
        return None
    mc = torch.tensor(codes, dtype=torch.long, device=DEVICE).T.unsqueeze(0)
    mc = torch.where(mc >= 2049, torch.zeros_like(mc), mc)
    with torch.no_grad():
        au = mimi_model.decode(mc).audio_values.squeeze().cpu().numpy()
    return au, mc.shape[-1]

def stream_pcm(frames, flush=False):
    n = len(frames)
    if not flush and n >= AUDIO_CHUNK_FRAMES and n % AUDIO_CHUNK_FRAMES == 0:
        ov = min(AUDIO_OVERLAP, n - AUDIO_CHUNK_FRAMES)
        result = mimi_decode(frames[-(AUDIO_CHUNK_FRAMES + ov):])
        if result:
            au, T = result
            if ov > 0:
                au = au[int(ov * len(au) / T):]
            yield au
    elif flush:
        rem = n % AUDIO_CHUNK_FRAMES
        if rem:
            ov = min(AUDIO_OVERLAP, n - rem)
            result = mimi_decode(frames[-(rem + ov):])
            if result:
                au, T = result
                if ov > 0:
                    au = au[int(ov * len(au) / T):]
                yield au


def true_stream_tts(text, voice_name=None, voice_data=None):
    messages = [{"role": "user", "content": text}]
    inputs_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    x = torch.tensor(
        tokenizer(inputs_text).data['input_ids'],
        dtype=torch.long, device=DEVICE
    )[None, ...]

    # 获取音色参数
    voice_args = {}
    target_dtype = DTYPE  # 使用模型相同的 dtype
    
    if voice_data is not None:
        # 使用自定义音色数据
        rc = voice_data['ref_codes'].unsqueeze(0).to(DEVICE)
        se = voice_data['spk_emb'].to(dtype=target_dtype).unsqueeze(0).to(DEVICE) if voice_data['spk_emb'] is not None else None
        voice_args = {'ref_codes': rc, 'spk_emb': se}
        print(f"✓ 使用自定义音色 (dtype={target_dtype})")
    elif voice_name and voice_name in VOICES:
        # 使用官方音色
        v = VOICES[voice_name]
        rc = v['ref_codes'].unsqueeze(0).to(DEVICE)
        se = v['spk_emb'].to(dtype=target_dtype).unsqueeze(0).to(DEVICE) if 'spk_emb' in v else None
        voice_args = {'ref_codes': rc, 'spk_emb': se}
        print(f"✓ 使用音色: {voice_name} (dtype={target_dtype})")
    else:
        print("⚠ 使用默认音色")

    text_len = len(text)
    max_new_tokens = max(512, int(text_len * 1.0 * 50 * 2.0))
    print(f"[生成参数] max_new_tokens={max_new_tokens}, chunk_frames={AUDIO_CHUNK_FRAMES}, overlap={AUDIO_OVERLAP}")

    frames = []
    sr = 24000
    decoded_count = 0

    print(f"[生成开始] 文本长度: {text_len} 字")

    with torch.no_grad():
        res = _model.generate(
            x, tokenizer.eos_token_id,
            max_new_tokens=max_new_tokens,
            temperature=0.9, top_p=0.95,
            stream=True, return_audio_codes=True,
            **voice_args)

        for y, audio_frame in res:
            if audio_frame and len(audio_frame) == 8:
                frames.append(audio_frame)
                for pcm in stream_pcm(frames):
                    decoded_count += 1
                    yield sr, pcm

        for pcm in stream_pcm(frames, flush=True):
            decoded_count += 1
            yield sr, pcm

    print(f"[生成完成] 共 {len(frames)} 帧, 解码 {decoded_count} 次")


if __name__ == '__main__':
    text = "床前明月光，疑是地上霜，举头望明月，低头思故乡。这首诗是李白写的静夜思，非常经典"

    print(f"\n测试文本: {text}")
    print(f"文本长度: {len(text)} 字")
    print("-" * 60)

    # 构建自定义音色
    custom_voice_data = None
    zhongli_wav_path = '/home/houkunchi/project/vcf/reference/zhongli_reference.wav'
    if os.path.exists(zhongli_wav_path):
        try:
            print(f"正在构建自定义音色: {zhongli_wav_path}")
            custom_voice_data = build_clone_voice(zhongli_wav_path)
            print(f"✓ 自定义音色构建成功")
        except Exception as e:
            print(f"⚠ 构建自定义音色失败: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"⚠ 未找到 zhongli.wav: {zhongli_wav_path}")

    start = time.time()
    all_chunks = []
    chunk_count = 0

    # 使用自定义音色，如果没有则使用官方音色
    if custom_voice_data is not None:
        print("使用自定义音色 (zhongli)")
        for sr, audio_chunk in true_stream_tts(text, voice_data=custom_voice_data):
            chunk_count += 1
            all_chunks.append(audio_chunk)
            elapsed = time.time() - start
            print(f"片段 {chunk_count}: {len(audio_chunk)} samples, 累计时长: {sum(len(c) for c in all_chunks)/sr:.2f}秒, 已耗时: {elapsed:.2f}秒")
    else:
        print("使用官方音色 (serena)")
        for sr, audio_chunk in true_stream_tts(text, voice_name='serena'):
            chunk_count += 1
            all_chunks.append(audio_chunk)
            elapsed = time.time() - start
            print(f"片段 {chunk_count}: {len(audio_chunk)} samples, 累计时长: {sum(len(c) for c in all_chunks)/sr:.2f}秒, 已耗时: {elapsed:.2f}秒")

    total_time = time.time() - start
    full_audio = np.concatenate(all_chunks)
    audio_duration = len(full_audio) / sr

    print()
    print("=" * 60)
    print("测试结果")
    print("=" * 60)
    print(f"总耗时: {total_time:.2f}秒")
    print(f"音频时长: {audio_duration:.2f}秒")
    if total_time > 0:
        print(f"实时率: {audio_duration/total_time:.2f}倍")
    print(f"片段数: {chunk_count}")

    output_path = '/home/houkunchi/project/vcf/tts_output_true_stream.wav'
    audio_int16 = (full_audio * 32767).astype(np.int16)
    wavfile.write(output_path, sr, audio_int16)
    print(f"已保存: {output_path}")