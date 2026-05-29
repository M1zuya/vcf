import os
import sys

# 添加 minimind-o 路径
minimind_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minimind-o")
if minimind_path not in sys.path:
    sys.path.insert(0, minimind_path)

import torch
import numpy as np
import soundfile as sf
import warnings
warnings.filterwarnings('ignore')


# ==================== MiniMind-O 配置 ====================
MODEL_PATH = os.path.join(minimind_path, "scripts", "minimind-3o")  # tokenizer 路径
SENSEVOICE_PATH = os.path.join(minimind_path, "model", "SenseVoiceSmall")
MIMI_PATH = os.path.join(minimind_path, "model", "mimi")
CHECKPOINT_PATH = os.path.join(minimind_path, "out", "sft_omni_768.pth")  # 原生权重文件
VOICES_PATH = os.path.join(minimind_path, "model", "speaker", "voices.pt")  # 音色文件路径
CAMPPLUS_PATH = os.path.join(minimind_path, "model", "campplus", "campplus_cn_common.pt")  # CAM++ 路径
REFERENCE_AUDIO_PATH = "/home/houkunchi/project/vcf/reference/zhongli_reference.wav"  # 自定义参考音频

# 默认音色
DEFAULT_VOICE_NAME = "serena"

# 检测 CUDA 可用性
CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = "cuda:2" if CUDA_AVAILABLE else "cpu"

# 全局模型实例
_model = None
_tokenizer = None
_mimi_model = None
_campplus = None
_mel_fn = None

# 音色缓存
_voices = {}
_current_voice_args = {}  # 当前使用的音色参数 (ref_codes, spk_emb)


def _load_campplus():
    """加载 CAM++ 说话人识别模型"""
    global _campplus, _mel_fn
    
    try:
        import torchaudio
        from modelscope.models.audio.sv.DTDNN import CAMPPlus
        
        _campplus = CAMPPlus(feat_dim=80, embedding_size=192, growth_rate=32, bn_size=4,
                             init_channels=128, config_str='batchnorm-relu', memory_efficient=True)
        sd = torch.load(CAMPPLUS_PATH, map_location='cpu')
        _campplus.load_state_dict({k: v.float() for k, v in sd.items()})
        _campplus = _campplus.eval().to(DEVICE)
        
        _mel_fn = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=512, win_length=400, hop_length=160,
            n_mels=80, f_min=20, f_max=7600, norm='slaney', mel_scale='slaney'
        ).to(DEVICE)
        
        print("✓ CAM++ 说话人模型加载成功")
        return True
    except Exception as e:
        print(f"⚠ CAM++ 加载失败: {e}")
        return False


def _build_clone_voice(audio_path):
    """
    从音频文件构建音色克隆数据（使用与官方相同的预处理）
    
    Args:
        audio_path: 音频文件路径
        
    Returns:
        dict: {'ref_codes': ..., 'spk_emb': ...}
    """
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
        
        # 重采样到 24kHz (用于 Mimi 编码) 和 16kHz (用于 CAM++)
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
    
    # 用 Mimi 编码得到 ref_codes
    mimi_dtype = torch.float16 if CUDA_AVAILABLE else torch.float32
    with torch.inference_mode():
        t = w24.unsqueeze(0).unsqueeze(0).to(device=DEVICE, dtype=mimi_dtype)
        codes = _mimi_model.encode(t).audio_codes
        SAMPLES_PER_FRAME = 1920
        REF_FRAMES = 300
        nf = math.ceil(w24.shape[-1] / SAMPLES_PER_FRAME)
        ref_codes = codes[0, :8, :nf].cpu()[:, :min(nf, REF_FRAMES)]
    
    # 用 CAM++ 提取说话人嵌入
    spk_emb = None
    if _campplus is not None and _mel_fn is not None:
        with torch.no_grad():
            mel = _mel_fn(w16.unsqueeze(0).to(DEVICE))
            feat = mel.clamp(min=1e-10).log().transpose(1, 2)
            feat = feat - feat.mean(dim=1, keepdim=True)
            spk_emb = _campplus(feat).squeeze(0).cpu()
    
    return {'ref_codes': ref_codes, 'spk_emb': spk_emb}


def _get_model_dtype():
    """获取模型的 dtype"""
    if _model is not None:
        return next(_model.parameters()).dtype
    return torch.float32


def _load_voices():
    """加载官方音色文件"""
    global _voices
    
    if not os.path.exists(VOICES_PATH):
        print(f"⚠ 音色文件不存在: {VOICES_PATH}")
        return False
    
    try:
        _voices = torch.load(VOICES_PATH, map_location='cpu')
        print(f"✓ 已加载音色: {list(_voices.keys())}")
        return True
    except Exception as e:
        print(f"⚠ 加载音色失败: {e}")
        return False


def _set_voice(voice_name):
    """设置当前使用的音色"""
    global _current_voice_args
    
    if voice_name not in _voices:
        print(f"⚠ 音色不存在: {voice_name}")
        return False
    
    try:
        v = _voices[voice_name]
        target_dtype = _get_model_dtype()
        rc = v['ref_codes'].unsqueeze(0).to(DEVICE)
        se = v['spk_emb'].to(dtype=target_dtype).unsqueeze(0).to(DEVICE) if 'spk_emb' in v else None
        _current_voice_args = {'ref_codes': rc, 'spk_emb': se}
        print(f"✓ 切换到音色: {voice_name}")
        return True
    except Exception as e:
        print(f"⚠ 切换音色失败: {e}")
        return False


def _load_custom_reference_voice():
    """加载自定义参考音频作为音色"""
    global _current_voice_args
    
    if not os.path.exists(REFERENCE_AUDIO_PATH):
        print(f"⚠ 参考音频文件不存在: {REFERENCE_AUDIO_PATH}")
        return False
    
    try:
        voice_data = _build_clone_voice(REFERENCE_AUDIO_PATH)
        
        # 转换为模型可用的格式
        target_dtype = _get_model_dtype()
        rc = voice_data['ref_codes'].unsqueeze(0).to(DEVICE)
        se = voice_data['spk_emb'].to(dtype=target_dtype).unsqueeze(0).to(DEVICE) if voice_data['spk_emb'] is not None else None
        _current_voice_args = {'ref_codes': rc, 'spk_emb': se}
        
        print(f"✓ 自定义音色加载成功: {REFERENCE_AUDIO_PATH}")
        return True
    except Exception as e:
        print(f"⚠ 加载自定义音色失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def _init_minimind():
    """初始化 MiniMind-O 模型（使用原生 .pth 权重文件）"""
    global _model, _tokenizer, _mimi_model

    print(f"=== 初始化 MiniMind-O ===")
    print(f"模型路径: {MODEL_PATH}")
    print(f"权重文件: {CHECKPOINT_PATH}")
    print(f"使用设备: {DEVICE}")

    try:
        from transformers import AutoTokenizer, MimiModel
        from model.model_omni import MiniMindOmni, OmniConfig

        # 加载 tokenizer
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        
        # 创建 MiniMindOmni 模型实例（不加载 SenseVoice）
        _model = MiniMindOmni(
            OmniConfig(
                hidden_size=768, 
                num_hidden_layers=8, 
                use_moe=False
            ),
            audio_encoder_path=None,  # 不在这里加载 SenseVoice
            vision_model_path=None  # 不使用视觉模型
        )
        
        # 加载原生 .pth 权重
        _model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE), strict=False)
        
        # 加载音频编解码器
        _mimi_model = MimiModel.from_pretrained(MIMI_PATH).eval()
        
        # 移动到设备
        # 先保存 audio_encoder（避免被转成 float16）
        temp_audio_encoder = _model.audio_encoder
        temp_audio_processor = _model.audio_processor
        _model.audio_encoder = None
        _model.audio_processor = None
        
        if CUDA_AVAILABLE:
            dtype = torch.float16
            print("✓ 使用 GPU 加速配置 (float16)")
        else:
            dtype = torch.float32
            print("⚠ GPU 不可用，使用 CPU 配置 (float32)")
        
        _model = _model.to(dtype).eval().to(DEVICE)
        _mimi_model = _mimi_model.to(dtype).eval().to(DEVICE)
        
        # 恢复 audio_encoder（保持 float32）
        _model.audio_encoder = temp_audio_encoder
        _model.audio_processor = temp_audio_processor
        if _model.audio_encoder is not None:
            _model.audio_encoder.to(DEVICE)

        # 加载音色文件
        _load_voices()
        
        # 加载 CAM++ 说话人模型
        _load_campplus()
        
        # 尝试加载自定义参考音频音色
        _load_custom_reference_voice()
        
        print("✓ MiniMind-O 初始化成功")
        return True
    except Exception as e:
        print(f"✗ MiniMind-O 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        _model = None
        _tokenizer = None
        _mimi_model = None
        return False


# 在模块加载时立即初始化（预热阶段完成）
_MINIMIND_INITIALIZED = _init_minimind()


def _stream_audio(sr, audio_data):
    """将完整音频切成小块流式返回"""
    chunk_size = int(sr * 0.5)
    for i in range(0, len(audio_data), chunk_size):
        chunk = audio_data[i:i+chunk_size]
        if len(chunk) > 0:
            yield sr, chunk


def stream_tts(text, voice_name=None, use_reference=None):
    """
    流式 TTS 语音合成（基于 MiniMind-O）- 真正流式实现

    特点：参考官方 web_demo.py，每 4 帧（约 320ms）立即解码，边生成边返回

    Args:
        text: 要转换的文本
        voice_name: 音色名称 (可选，如 'serena', 'dylan', 'eric', 'uncle_fu', 'vivian')
        use_reference: 旧版参数，保留向后兼容性 (可选)

    Yields:
        (sample_rate, audio_chunk): 采样率和音频片段
    """
    if _model is None or _tokenizer is None or _mimi_model is None:
        raise Exception("MiniMind-O 模型未初始化，请检查错误日志")

    messages = [{"role": "user", "content": text}]
    inputs_text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    x = torch.tensor(
        _tokenizer(inputs_text).data['input_ids'],
        dtype=torch.long, device=DEVICE
    )[None, ...]

    # 获取音色参数
    voice_args = {}
    target_dtype = _get_model_dtype()
    if voice_name and voice_name in _voices:
        v = _voices[voice_name]
        rc = v['ref_codes'].unsqueeze(0).to(DEVICE)
        se = v['spk_emb'].to(dtype=target_dtype).unsqueeze(0).to(DEVICE) if 'spk_emb' in v else None
        voice_args = {'ref_codes': rc, 'spk_emb': se}
    else:
        voice_args = _current_voice_args

    text_len = len(text)
    estimated_audio_seconds = text_len * 0.6
    max_new_tokens = max(128, int(estimated_audio_seconds * 50 * 1.5))

    sr = 24000
    frames = []

    AUDIO_CHUNK_FRAMES = 4
    AUDIO_OVERLAP = 3

    def mimi_decode(frames):
        codes = [f for f in frames if f and len(f) == 8]
        if not codes:
            return None
        mc = torch.tensor(codes, dtype=torch.long, device=DEVICE).T.unsqueeze(0)
        mc = torch.where(mc >= 2049, torch.zeros_like(mc), mc)
        with torch.no_grad():
            au = _mimi_model.decode(mc).audio_values.squeeze().cpu().numpy()
        return au, mc.shape[-1]

    def stream_pcm(frames, flush=False):
        n = len(frames)
        if not flush and n >= AUDIO_CHUNK_FRAMES and n % AUDIO_CHUNK_FRAMES == 0:
            ov = min(AUDIO_OVERLAP, n - AUDIO_CHUNK_FRAMES)
            result = mimi_decode(frames[-(AUDIO_CHUNK_FRAMES + ov):])
            if result:
                au, T = result
                if ov > 0:
                    fade_len = int(ov * len(au) / T)
                    fade_in = np.linspace(0, 1, fade_len)
                    fade_out = np.linspace(1, 0, fade_len)
                    au[:fade_len] *= fade_in
                    au[-fade_len:] *= fade_out
                    au = au[fade_len:]
                yield au
        elif flush:
            rem = n % AUDIO_CHUNK_FRAMES
            if rem:
                ov = min(AUDIO_OVERLAP, n - rem)
                result = mimi_decode(frames[-(rem + ov):])
                if result:
                    au, T = result
                    if ov > 0:
                        fade_len = int(ov * len(au) / T)
                        fade_in = np.linspace(0, 1, fade_len)
                        fade_out = np.linspace(1, 0, fade_len)
                        au[:fade_len] *= fade_in
                        au[-fade_len:] *= fade_out
                        au = au[fade_len:]
                    yield au

    with torch.no_grad():
        res_y = _model.generate(
            x,
            _tokenizer.eos_token_id,
            max_new_tokens=max_new_tokens,
            temperature=0.9,
            top_p=0.95,
            stream=True,
            return_audio_codes=True,
            use_cache=True,
            **voice_args
        )

        for y, audio_frame in res_y:
            if audio_frame and len(audio_frame) == 8:
                frames.append(audio_frame)
                for pcm in stream_pcm(frames):
                    yield sr, pcm

        for pcm in stream_pcm(frames, flush=True):
            yield sr, pcm


def tts(text, voice_name=None, use_reference=None):
    """
    TTS 语音合成（基于 MiniMind-O）

    Args:
        text: 要转换的文本
        voice_name: 音色名称 (可选，如 'serena', 'dylan', 'eric', 'uncle_fu', 'vivian')
        use_reference: 旧版参数，保留向后兼容性 (可选)

    Returns:
        (sample_rate, audio_data): 采样率和音频数据
    """
    if _model is None or _tokenizer is None or _mimi_model is None:
        raise Exception("MiniMind-O 模型未初始化，请检查错误日志")

    # 构建对话模板
    messages = [{"role": "user", "content": text}]
    inputs_text = _tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    x = torch.tensor(
        _tokenizer(inputs_text).data['input_ids'], 
        dtype=torch.long, 
        device=DEVICE
    )[None, ...]

    # 获取音色参数
    voice_args = {}
    target_dtype = _get_model_dtype()
    if voice_name and voice_name in _voices:
        v = _voices[voice_name]
        rc = v['ref_codes'].unsqueeze(0).to(DEVICE)
        se = v['spk_emb'].to(dtype=target_dtype).unsqueeze(0).to(DEVICE) if 'spk_emb' in v else None
        voice_args = {'ref_codes': rc, 'spk_emb': se}
    else:
        voice_args = _current_voice_args

    # 动态计算 max_new_tokens
    # MiniMind-O audio codec: 50fps (40ms/frame)
    # 中文: 约 0.5-1 秒音频/字，英文: 约 3-4 字符/秒音频
    # 安全系数 1.5，额外 buffer 用于 prompt 和生成
    text_len = len(text)
    estimated_audio_seconds = text_len * 0.6  # 中文约 0.6 秒/字
    max_new_tokens = max(128, int(estimated_audio_seconds * 50 * 1.5))  # 50fps * 1.5 buffer

    audio_frames = []
    with torch.no_grad():
        res_y = _model.generate(
            x, 
            _tokenizer.eos_token_id, 
            max_new_tokens=max_new_tokens,
            temperature=0.7, 
            top_p=0.85, 
            stream=True,
            return_audio_codes=True,
            use_cache=True,
            **voice_args
        )
        
        for y, audio_frame in res_y:
            if audio_frame:
                audio_frames.append(audio_frame)

    if not audio_frames:
        raise Exception("生成的音频 codes 为空")

    # 解码音频 - 修复帧长度检查
    codes = []
    for f in audio_frames:
        if f and len(f) >= 1:
            frame_list = list(f)
            if len(frame_list) < 8:
                frame_list.extend([0] * (8 - len(frame_list)))
            codes.append(frame_list)
    if not codes:
        raise Exception("有效的音频 codes 为空")
    
    mimi_codes = torch.tensor(codes, dtype=torch.long).T.unsqueeze(0).to(DEVICE)
    filtered = torch.where(mimi_codes >= 2049, torch.zeros_like(mimi_codes), mimi_codes)
    audio = _mimi_model.decode(filtered).audio_values
    
    sr = 24000
    audio_data = audio.squeeze().float().cpu().detach().numpy()

    return sr, audio_data


def set_voice(voice_name):
    """
    设置默认音色

    Args:
        voice_name: 音色名称 ('serena', 'dylan', 'eric', 'uncle_fu', 'vivian')
    """
    _set_voice(voice_name)


def get_available_voices():
    """
    获取可用的音色列表

    Returns:
        list: 音色名称列表
    """
    return list(_voices.keys())


def load_custom_voice(audio_path):
    """
    从音频文件加载自定义音色

    Args:
        audio_path: 音频文件路径

    Returns:
        bool: 是否成功加载
    """
    try:
        voice_data = _build_clone_voice(audio_path)
        target_dtype = _get_model_dtype()
        rc = voice_data['ref_codes'].unsqueeze(0).to(DEVICE)
        se = voice_data['spk_emb'].to(dtype=target_dtype).unsqueeze(0).to(DEVICE) if voice_data['spk_emb'] is not None else None
        global _current_voice_args
        _current_voice_args = {'ref_codes': rc, 'spk_emb': se}
        print(f"✓ 自定义音色加载成功: {audio_path}")
        return True
    except Exception as e:
        print(f"✗ 加载自定义音色失败: {e}")
        import traceback
        traceback.print_exc()
        return False


# ==================== ASR 配置 ====================
_asr_model = None


def _init_asr():
    """初始化 ASR 模型（使用 SenseVoice）"""
    global _asr_model

    print(f"\n=== 初始化 ASR ===")
    print(f"使用设备: {DEVICE}")

    try:
        from funasr import AutoModel
        
        _asr_model = AutoModel(
            model="iic/SenseVoiceSmall",
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device=DEVICE,
            disable_update=True,
        )
        print("✓ ASR 初始化成功")
        return True
    except Exception as e:
        print(f"✗ ASR 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        _asr_model = None
        return False


_init_asr()


def asr(audio_path):
    """ASR 语音识别"""
    if _asr_model is None:
        raise Exception("ASR 模型未初始化，请检查错误日志")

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

    import re
    text = re.sub(r'<\|.*?\|>', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.strip()
    return text


if __name__ == "__main__":
    print("\n=== 测试 MiniMind-O TTS (使用 Zhongli 参考音频) ===")
    try:
        sr, audio = tts("你我既有契约之交，那么凡在契约范围内的事都可同我商量。", use_reference=True)
        print(f"✓ 成功!")
        print(f"  采样率: {sr}")
        print(f"  音频长度: {len(audio)/sr:.2f}秒")
        sf.write("/home/houkunchi/project/vcf/test_minimind.wav", audio, sr)
        print("  测试音频已保存")
    except Exception as e:
        print(f"✗ 失败: {e}")