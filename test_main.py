import sys
import os

# Bound native worker pools before importing SciPy/NumPy/Torch.  The application
# already uses dedicated processes and threads; unconstrained native pools add
# hundreds of mostly idle threads and make tail latency unpredictable.
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '4')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '4')
import io
import traceback
#import logging
from datetime import datetime
import json
import random
import struct
import uuid
#import re
import threading
import time
import glob
import subprocess
from collections import deque
from scipy.fft import rfft, rfftfreq

# 设置 TTS 引擎（如果未设置环境变量）
if 'TTS_ENGINE' not in os.environ:
    os.environ['TTS_ENGINE'] = 'fish-s2'  # 默认使用 Fish Speech S2 Pro
if 'TTS_DEVICE' not in os.environ:
    os.environ['TTS_DEVICE'] = 'cuda:4'
if 'ASR_DEVICE' not in os.environ:
    os.environ['ASR_DEVICE'] = 'cuda:5'

# 先设置环境变量，再导入依赖模块
from fastapi import FastAPI, HTTPException, WebSocket
import uvicorn
from torch.multiprocessing import Process, Queue, Value, Lock, set_start_method
from scipy.io import wavfile
import numpy as np
import signal
import base64
from starlette.websockets import WebSocketDisconnect, WebSocketState
from websockets.exceptions import ConnectionClosedError
from fastapi.middleware.cors import CORSMiddleware
from torch.multiprocessing import Value, Array
from pydantic import BaseModel
from character_registry import CharacterProfile, CharacterRegistry
from asr_context_correction import correct_asr_with_recent_reply
import queue
import asyncio
import cv2

# 在导入 asr_tts2 之前确保环境变量已设置
from asr_tts2 import asr, unified_stream_tts, warmup_tts_for_serve, select_tts_voice, prepare_tts_worker, resample_audio_16k, TTS_ENGINE, reset_xtts_first_sentence_flag, warmup_tts_inference
import ssllm2  # 单独导入，避免 asyncio 导入问题
import rag_client  # 真实链路中的检索与会话记忆桥接
from inference_invoker import inference  # 导入推理函数

ENABLE_TTS_DE_ESS = os.environ.get('ENABLE_TTS_DE_ESS', '0').lower() in {'1', 'true', 'yes', 'on'}
TTS_SPEED = float(os.environ.get('VCF_TTS_SPEED', '1.0'))
_tts_speed_warned = False
if abs(TTS_SPEED - 1.0) > 1e-3:
    print(f"TTS speed stretch enabled: {TTS_SPEED:.2f}x")

# 验证 TTS_ENGINE 值
print(f"TTS_ENGINE 设置为: {TTS_ENGINE}")

# 全局变量初始化
timestamp_lock = threading.Lock()
current_timestamp = 0
audio_flag = Value('i', 1)
audio_generation = Value('i', 0)
# The parent ASR process and the child media process share this queue.  Speech
# audio is deliberately delivered to the browser from here, not from a
# Wav2Lip first-frame response.
playback_audio_queue = None


def drain_queue(q):
    if q is None:
        return 0
    drained = 0
    while True:
        try:
            q.get_nowait()
            drained += 1
        except Exception:
            break
    return drained


def reset_character_media_boundary(token, previous_character_id, character_id):
    """Invalidate and drain every server-side media stage for a role switch.

    Normal reply interruption preserves generated body-motion frames. A role
    change cannot do that: those frames belong to different source material
    and must never cross into the next connection.
    """
    global current_timestamp

    with audio_generation.get_lock():
        audio_generation.value += 1
        reset_generation = audio_generation.value
    audio_flag.value = 0

    current_tts_id = globals().get("tts_id")
    if current_tts_id is not None:
        with current_tts_id.get_lock():
            current_tts_id.value += 1
    current_streaming_id = globals().get("tts_streaming_id")
    if current_streaming_id is not None:
        current_streaming_id.value = -1

    with timestamp_lock:
        current_timestamp += 1
        reset_timestamp = current_timestamp
        shared_timestamp = globals().get("global_timestamp")
        if shared_timestamp is not None:
            shared_timestamp.value = reset_timestamp

    drained = {}
    for queue_name in (
        "audio_queue",
        "data_queue",
        "result_queue",
        "text_queue",
        "playback_audio_queue",
    ):
        drained[queue_name] = drain_queue(globals().get(queue_name))

    frame_lock = globals().get("idle_frame_lock")
    reserved_frames = globals().get("idle_reserved_frames")
    sent_frames = globals().get("idle_sent_unreported_frames")
    if frame_lock is not None:
        with frame_lock:
            if reserved_frames is not None:
                reserved_frames.value = 0
            if sent_frames is not None:
                sent_frames.value = 0
    lengths = globals().get("token_lengths")
    if lengths is not None:
        lengths[0] = 0
        lengths[1] = 0

    print(
        f"[character_media_reset] token={token} "
        f"from={previous_character_id} to={character_id} "
        f"generation={reset_generation} timestamp={reset_timestamp} "
        f"drained={drained}",
        flush=True,
    )
    return reset_generation, drained


def discard_unstarted_video_requests(
        data_queue, idle_reserved_frames, idle_frame_lock, reason,
        preserve_idle=False):
    """Cancel only requests that Wav2Lip has not yet consumed.

    Generated/result/RTC-pending frames are immutable FIFO output and are
    never cleared here. Removing a request still waiting in data_queue is safe
    because it has not acquired source frames yet.
    """
    discarded = 0
    released_idle = 0
    preserved = []
    while True:
        try:
            item = data_queue.get_nowait()
        except Exception:
            break
        if (preserve_idle and isinstance(item, dict) and
                item.get("is_idle", False)):
            # A barge-in retires speech, not the continuous body-motion
            # timeline.  This request has not acquired source frames yet, but
            # keeping it is useful: it becomes the ordered silent bridge while
            # the next recording is in ASR/LLM/TTS.
            preserved.append(item)
            continue
        discarded += 1
        if isinstance(item, dict) and item.get("is_idle", False):
            samples = item.get("duration_samples")
            if samples is None:
                audio_origin = item.get("audio_origin")
                samples = len(audio_origin) if audio_origin is not None else 0
            sample_rate = max(1, int(item.get("sample_rate", 16000)))
            released_idle += max(1, int(round(int(samples) * 25.0 / sample_rate)))
    for item in preserved:
        data_queue.put(item)
    if released_idle:
        with idle_frame_lock:
            idle_reserved_frames.value = max(
                0, idle_reserved_frames.value - released_idle
            )
    if discarded:
        print(
            f"[video_request_cancel] reason={reason} unstarted={discarded} "
            f"released_idle={released_idle} preserved_idle={len(preserved)}",
            flush=True,
        )


def pack_media_packet(message_type: int, meta: dict, payload: bytes) -> bytes:
    header = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return bytes([message_type]) + struct.pack(">I", len(header)) + header + payload


def _probe_idle_video_timing(video_path: str):
    """Return decoded frame timestamps, stream duration and average fps.

    Some reference videos report r_frame_rate/CAP_PROP_FPS as 60fps while their
    actual PTS timeline is ~24fps.  Use frame timestamps to preserve real speed.
    """
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=duration,avg_frame_rate,nb_frames:format=duration:frame=best_effort_timestamp_time",
        "-of", "json", video_path,
    ]
    try:
        probe = json.loads(subprocess.check_output(command, text=True))
        stream = (probe.get("streams") or [{}])[0]
        fmt = probe.get("format") or {}
        timestamps = []
        for item in probe.get("frames") or []:
            value = item.get("best_effort_timestamp_time")
            if value not in (None, "N/A"):
                timestamps.append(float(value))
        if timestamps:
            origin = timestamps[0]
            timestamps = [max(0.0, value - origin) for value in timestamps]
        duration_value = stream.get("duration") or fmt.get("duration")
        duration = float(duration_value) if duration_value not in (None, "N/A") else 0.0
        rate_text = stream.get("avg_frame_rate", "0/1")
        numerator, denominator = rate_text.split("/")
        average_fps = float(numerator) / float(denominator) if float(denominator) else 0.0
        return timestamps, duration, average_fps
    except Exception as exc:
        print(f"idle ffprobe timing fallback for {video_path}: {exc}")
        return [], 0.0, 0.0


def load_idle_video_frames(video_path: str, target_fps: int = 30, jpeg_quality: int = 88, pingpong: bool = True):
    """Load idle-video frames at preserved source speed.

    The reference MP4 metadata can declare 60fps even when the real PTS timeline
    is about 24fps.  We resample by timestamps/duration to the browser playback
    clock, then optionally append the reverse sequence for a seamless old-style
    forward/backward idle loop.
    """
    encoded_frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"idle video not available: {video_path}")
            return encoded_frames

        declared_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        timestamps, stream_duration, average_fps = _probe_idle_video_timing(video_path)

        raw_frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw_frames.append(frame)
        cap.release()

        source_frame_count = len(raw_frames)
        if source_frame_count == 0:
            print(f"idle video has no decoded frames: {video_path}")
            return encoded_frames

        if len(timestamps) != source_frame_count:
            fallback_fps = average_fps or declared_fps or target_fps
            timestamps = [index / fallback_fps for index in range(source_frame_count)]
        if stream_duration <= 0:
            fallback_fps = average_fps or declared_fps or target_fps
            stream_duration = timestamps[-1] + 1.0 / fallback_fps

        target_count = max(1, int(round(stream_duration * target_fps)))
        target_times = np.arange(target_count, dtype=np.float64) / float(target_fps)
        source_indices = np.searchsorted(
            np.asarray(timestamps, dtype=np.float64), target_times, side="right"
        ) - 1
        source_indices = np.clip(source_indices, 0, source_frame_count - 1)
        sampled_frames = [raw_frames[int(index)] for index in source_indices]

        if pingpong and len(sampled_frames) > 1:
            sampled_frames = sampled_frames + sampled_frames[-2:0:-1]

        for frame in sampled_frames:
            ok_enc, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            if ok_enc:
                encoded_frames.append(base64.b64encode(encoded.tobytes()).decode("ascii"))

        print(
            f"idle video frames loaded: {len(encoded_frames)} from {video_path}, "
            f"source_frames={source_frame_count}, declared_fps={declared_fps:.3f}, "
            f"avg_fps={average_fps:.3f}, duration={stream_duration:.3f}s, "
            f"target_fps={target_fps}, forward_frames={target_count}, pingpong={pingpong}"
        )
    except Exception as exc:
        print(f"idle video load failed: {exc}")
    return encoded_frames

def drop_idle_frames(q):
    kept = []
    dropped = 0
    while not q.empty():
        try:
            item = q.get_nowait()
        except Exception:
            break
        segment_id = item.get("segment_id") if isinstance(item, dict) else None
        is_idle = (
            isinstance(item, dict) and
            (item.get("is_idle") is True or (isinstance(segment_id, str) and segment_id.startswith("idle:")))
        )
        if is_idle:
            dropped += 1
        else:
            kept.append(item)
    for item in kept:
        q.put(item)
    return dropped

def randName(n=5):
    return "".join(random.sample("zyxwvutsrqponmlkjihgfedcba", n))

def soft_de_ess_audio(audio, sr=16000):
    """Lightly reduce Fish-S2 sibilance without changing timing or normal speech."""
    if not ENABLE_TTS_DE_ESS:
        return audio
    if audio is None or sr <= 0:
        return audio

    original_shape = getattr(audio, "shape", None)
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.reshape(-1)
    if len(x) < int(0.08 * sr):
        return audio

    frame = min(512, max(256, int(0.032 * sr)))
    hop = frame // 4
    if len(x) <= frame:
        return audio

    window = np.hanning(frame).astype(np.float32)
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    sibilant_band = (freqs >= 6200.0) & (freqs <= min(7800.0, sr * 0.49))
    speech_band = (freqs >= 120.0) & (freqs <= min(7800.0, sr * 0.49))
    if not np.any(sibilant_band):
        return audio

    out = np.zeros(len(x) + frame, dtype=np.float32)
    weight = np.zeros(len(x) + frame, dtype=np.float32)
    changed = False

    for start in range(0, len(x) - frame + 1, hop):
        segment = x[start:start + frame]
        rms = float(np.sqrt(np.mean(segment * segment)) + 1e-12)
        spectrum = np.fft.rfft(segment * window)
        power = np.abs(spectrum) ** 2
        speech_energy = float(np.sum(power[speech_band]) + 1e-12)
        sibilant_ratio = float(np.sum(power[sibilant_band]) / speech_energy)

        if rms > 0.018 and sibilant_ratio > 0.16:
            # 0.16 is already a strong narrow high-band concentration for 16 kHz
            # TTS.  Keep the reduction bounded so consonants remain intelligible.
            reduction = min(0.55, 0.22 + (sibilant_ratio - 0.16) * 0.9)
            spectrum[sibilant_band] *= (1.0 - reduction)
            frame_out = np.fft.irfft(spectrum, n=frame).astype(np.float32)
            changed = True
        else:
            frame_out = segment * window

        out[start:start + frame] += frame_out
        weight[start:start + frame] += window

    if not changed:
        return audio

    valid = weight[:len(x)] > 1e-8
    y = x.copy()
    y[valid] = out[:len(x)][valid] / weight[:len(x)][valid]
    y = np.clip(y, -0.98, 0.98).astype(np.float32)
    if original_shape and len(original_shape) > 1:
        y = y.reshape(original_shape)
    return y


def apply_tts_speed(audio, speed=TTS_SPEED):
    """Time-stretch TTS audio without changing pitch.

    speed=0.8 means the voice plays at 80% speed and duration becomes ~1.25x.
    Keep this after resampling/de-essing and before the old fade shaping so chunk
    edges remain smoothed.
    """
    global _tts_speed_warned
    if audio is None or abs(float(speed) - 1.0) <= 1e-3:
        return audio

    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x) < 512:
        return x

    safe_speed = min(1.5, max(0.6, float(speed)))
    try:
        import torch
        import torchaudio

        n_fft = 512
        hop = 128
        target_len = max(1, int(round(len(x) / safe_speed)))
        with torch.inference_mode():
            wave = torch.from_numpy(x).unsqueeze(0)
            window = torch.hann_window(n_fft)
            spec = torch.stft(
                wave,
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=window,
                return_complex=True,
            )
            stretcher = torchaudio.transforms.TimeStretch(
                hop_length=hop,
                n_freq=spec.shape[-2],
                fixed_rate=safe_speed,
            )
            stretched_spec = stretcher(spec)
            y = torch.istft(
                stretched_spec,
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=window,
                length=target_len,
            ).squeeze(0)
        return np.clip(y.cpu().numpy(), -0.98, 0.98).astype(np.float32)
    except Exception as exc:
        if not _tts_speed_warned:
            print(f"TTS speed stretch disabled after failure: {exc}")
            _tts_speed_warned = True
        return x

base_dir = os.path.dirname(os.path.abspath(__file__))
save_path = os.path.join(base_dir, "web_files")

# 确保目录存在
os.makedirs(os.path.join(save_path, "audio"), exist_ok=True)
os.makedirs(os.path.join(save_path, "response", "audios"), exist_ok=True)

class LengthData(BaseModel):
    token: str
    length: int
    # Decoded idle frames are reported separately from the total FIFO.  They
    # are the browser-owned part of the idle lead budget.
    # None means an older browser bundle that only reports total length.
    idle_length: int | None = None
    decode_slow_events: int = 0
    display_gap_events: int = 0
    speech_underrun_events: int = 0


class CharacterSelectData(BaseModel):
    token: str
    character_id: str

set_start_method("spawn", force=True)

port = 14001  # 修改端口，避免与 14001 冲突
app = FastAPI()
character_registry = CharacterRegistry(os.path.join(os.path.dirname(__file__), "characters"))


def get_character_voice_config(character_id: str) -> tuple[str, str]:
    """Return the role's verified Fish-S2 reference pair.

    Su Shi keeps the existing production reference as the compatibility
    fallback because its older manifest intentionally has no asset section.
    """
    profile = character_registry.get(character_id)
    audio_path = profile.asset_path(profile.voice_reference)
    text_path = profile.asset_path(profile.voice_reference_text)
    if audio_path and text_path and audio_path.is_file() and text_path.is_file():
        reference_text = text_path.read_text(encoding="utf-8").strip()
        if reference_text:
            return str(audio_path), reference_text
    return (
        os.path.join(base_dir, "reference", "zhongli_reference.wav"),
        os.environ.get("TTS_REF_TEXT", "").strip()
        or "你我既有契约之交，那么凡在契约范围内的事都可同我商量。",
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]  # 新增这一行
)


@app.get("/characters")
async def list_characters():
    """Public role cards.  No private asset paths are exposed to the browser."""
    return {"default_id": character_registry.default_id, "characters": character_registry.list_public()}


@app.post("/characters/select")
async def select_character(data: CharacterSelectData):
    previous = character_registry.for_token(data.token)
    try:
        profile = character_registry.select(data.token, data.character_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="character not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    media_reset = previous.character_id != profile.character_id
    reset_generation = audio_generation.value
    if media_reset:
        reset_generation, _ = reset_character_media_boundary(
            data.token, previous.character_id, profile.character_id
        )
    return {
        "character": profile.public(),
        "media_reset": media_reset,
        "media_generation": reset_generation,
    }


# 流式调用大模型得到结果
async def ask_llm_by_stream(query, history_messages, max_message_turns, _tts_id, text_queue, response_audios_path, req_timestamp, rag_user_id, rag_session_id, character: CharacterProfile, request_started_monotonic=None):
    """
    LLM 流式返回后，每遇到标点符号就构成一个小段落，立即送入 TTS 生成音频
    """
    split_list = ["。", "，", "？", ",", "?", ":", ";", "!", "！", "\n"]
    collected_messages = []
    full_response_parts = []
    sentence_id = 1

    # This is the production branch: retrieve first, then pass the evidence to
    # the same local vLLM stream the service already uses for TTS.
    role_scope = rag_session_id if character.legacy_runtime else f"{character.character_id}:{rag_session_id}"
    rag_context, _rag_result = await rag_client.retrieve_context(
        query, rag_user_id, role_scope, character.character_id
    )
    if request_started_monotonic is not None:
        print(
            f"[turn_latency] turn={_tts_id} stage=rag_done "
            f"elapsed_ms={(time.monotonic() - request_started_monotonic) * 1000.0:.1f}",
            flush=True,
        )
    # Keep the exact recent turns alongside the RAG summary. The summary is
    # useful for topic continuity, but it cannot show the model the wording,
    # core judgment or action it must avoid repeating verbatim.
    first_llm_chunk = True
    async for chunk in ssllm2.chat_with_stream(
        query,
        history_messages,
        max_message_turns,
        rag_context=rag_context,
        system_prompt=character.system_prompt(),
        opening_message="" if character.legacy_runtime else character.greeting,
        style_examples=character.style_examples(),
    ):
        if first_llm_chunk:
            first_llm_chunk = False
            if request_started_monotonic is not None:
                print(
                    f"[turn_latency] turn={_tts_id} stage=llm_first_content "
                    f"elapsed_ms={(time.monotonic() - request_started_monotonic) * 1000.0:.1f}",
                    flush=True,
                )
        collected_messages.append(chunk)
        full_response_parts.append(chunk)
        
        # 每遇到标点符号，就构成一个小段落送入 TTS
        if chunk in split_list:
            sentence = "".join(collected_messages).strip()
            if len(sentence) <= 1:
                collected_messages.clear()
                continue
            # Tiny opening comma clauses such as “李白，” or “我是苏轼，”
            # make Fish finish an entire micro-sentence before it can expose a
            # packet (about 0.47-0.53 s).  Merge only that first short comma
            # clause with the next clause; terminal greetings still speak
            # immediately and no generated text is changed.
            if sentence_id == 1 and len(sentence) < 7 and chunk in {"，", ","}:
                continue
            collected_messages.clear()
            print(f'[段落] 送入TTS ({len(sentence)}字): {sentence[:50]}... @ {datetime.now().strftime("%H:%M:%S.%f")[:-3]}')
            data = {
                "kind": "text",
                "sentence": sentence,
                "tts_id": _tts_id,
                "response_audios_path": response_audios_path,
                "sentence_id": sentence_id,
                "timestamp": req_timestamp,
                "character_id": character.character_id,
                "request_started_monotonic": request_started_monotonic,
            }
            text_queue.put(data)
            if sentence_id == 1 and request_started_monotonic is not None:
                print(
                    f"[turn_latency] turn={_tts_id} stage=tts_text_enqueued "
                    f"elapsed_ms={(time.monotonic() - request_started_monotonic) * 1000.0:.1f}",
                    flush=True,
                )
            sentence_id += 1

    # LLM 流式结束：剩余文本作为最后一段送入 TTS
    remaining = "".join(collected_messages).strip()
    if remaining:
        print(f'[末段] 送入TTS ({len(remaining)}字): {remaining[:50]}... @ {datetime.now().strftime("%H:%M:%S.%f")[:-3]}')
        data = {
            "kind": "text",
            "sentence": remaining,
            "tts_id": _tts_id,
            "response_audios_path": response_audios_path,
            "sentence_id": sentence_id,
            "timestamp": req_timestamp,
            "character_id": character.character_id,
            "request_started_monotonic": request_started_monotonic,
        }
        text_queue.put(data)
        if sentence_id == 1 and request_started_monotonic is not None:
            print(
                f"[turn_latency] turn={_tts_id} stage=tts_text_enqueued "
                f"elapsed_ms={(time.monotonic() - request_started_monotonic) * 1000.0:.1f}",
                flush=True,
            )

    # This must be a separate marker, rather than inferred from a quiet
    # interval.  The TTS worker receives it after every paragraph belonging to
    # this response, so it can preserve the existing speech FIFO order.
    text_queue.put({
        "kind": "turn_end",
        "tts_id": _tts_id,
        "timestamp": req_timestamp,
        "character_id": character.character_id,
    })
    full_answer = "".join(full_response_parts).strip()
    memory_candidate = None
    if full_answer:
        # The durable RAG session state is written only after the actual vLLM
        # answer is complete, so its summary records what was really spoken.
        memory_candidate = await rag_client.record_turn(
            query, full_answer, rag_user_id, role_scope, character.character_id
        )
    print('大模型调用结束')
    return memory_candidate, full_answer

@app.post("/length")
async def update_length(data: LengthData):
    # 使用接收到的 JSON 数据
    # A report transfers already-sent idle JPEGs into the browser-owned part
    # of the idle budget. Keep this atomic with the sender so an in-flight
    # JPEG cannot disappear from the accounting during a report.
    with idle_frame_lock:
        token_lengths[0] = data.length
        token_lengths[1] = (
            max(0, data.length)
            if data.idle_length is None
            else max(0, min(data.length, data.idle_length))
        )
        idle_sent_unreported_frames.value = 0
        token_lengths[2] += 1
    if data.decode_slow_events or data.display_gap_events or data.speech_underrun_events:
        print(
            f"[playback-client] q={data.length} idle_q={token_lengths[1]} slow_decode={data.decode_slow_events} "
            f"display_gaps={data.display_gap_events} speech_underruns={data.speech_underrun_events}",
            flush=True,
        )
    # print(f"Updated queue length for token {data.token}: {data.length}")
    return {"status": "success"}

@app.websocket("/audio/{token}")
async def asr_process(websocket: WebSocket, token: str):
    await websocket.accept()
    character = character_registry.for_token(token)
    # `token` identifies the browser/client and is deliberately stable.  It
    # must not also identify the RAG dialogue, otherwise a new WebSocket
    # connection reuses the previous conversation summary.  Keep one RAG
    # session for this live audio socket only; a new connection starts fresh.
    rag_session_id = uuid.uuid4().hex
    print('---------- audio accept ----------')
    global audio_flag, audio_generation, current_timestamp
    # A late disconnect from an older browser socket must not mark a newer
    # session as disconnected. Keep a monotonic generation for that purpose.
    with audio_generation.get_lock():
        audio_generation.value += 1
        session_generation = audio_generation.value
    audio_flag.value = 1
    drain_queue(audio_queue)
    discard_unstarted_video_requests(
        data_queue, idle_reserved_frames, idle_frame_lock, "audio_socket_replaced"
    )
    drain_queue(text_queue)
    drain_queue(playback_audio_queue)
    # Reservations for generated and RTC-pending idle frames remain live until
    # those exact frames are presented.  Only unstarted requests were released
    # by discard_unstarted_video_requests above.
    with idle_frame_lock:
        idle_sent_unreported_frames.value = 0
    token_lengths[0] = 0
    token_lengths[1] = 0
    
    # 清空所有队列确保状态重置
    while not audio_queue.empty(): audio_queue.get()
    # print(token)
    await websocket.send_text(
        json.dumps({"sample_rate": 16000, "channel": 1, "character": character.public()})
    )

    # Preserve only the latest three complete user/assistant turns for this
    # live socket. A reconnect receives a new rag_session_id and a fresh list,
    # so exact dialogue cannot leak across browser sessions.
    history_messages = []
    # The immediately preceding spoken reply is a strong, bounded source for
    # correcting short near-homophone echoes without rewriting arbitrary user
    # speech or adding another model call to the latency-critical path.
    last_assistant_text = ""
    max_message_turns = 3

    def cancel_active_reply(reason: str):
        """Retire a reply before the next recording enters ASR.

        Keeping the same sockets alive is important: reconnecting them creates
        a second video-preroll gap.  The monotonic ids make every old TTS/video
        result harmless instead.
        """
        global current_timestamp
        with timestamp_lock:
            current_timestamp += 1
            request_timestamp = current_timestamp
            global_timestamp.value = current_timestamp
        with tts_id.get_lock():
            tts_id.value += 1
            cancelled_tts_id = tts_id.value
        drain_queue(audio_queue)
        discard_unstarted_video_requests(
            data_queue, idle_reserved_frames, idle_frame_lock, reason,
            preserve_idle=(reason in {"user_speech_started", "new_user_audio"}),
        )
        drain_queue(text_queue)
        drain_queue(playback_audio_queue)
        with idle_frame_lock:
            idle_sent_unreported_frames.value = 0
        token_lengths[0] = 0
        token_lengths[1] = 0
        print(f"[reply_cancel] reason={reason} tts_id={cancelled_tts_id} timestamp={request_timestamp}")
        return cancelled_tts_id, request_timestamp

    pending_barge_in = None
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))

            text_message = message.get("text")
            if text_message is not None:
                try:
                    control = json.loads(text_message)
                except (TypeError, ValueError):
                    control = {}
                if control.get("type") == "barge_in":
                    # VAD sends this at the first user-speech chunk, before the
                    # complete WAV exists.  Cancel audio immediately while the
                    # existing video FIFO and silent source timeline continue.
                    if pending_barge_in is None:
                        pending_barge_in = cancel_active_reply("user_speech_started")
                    await websocket.send_text(json.dumps({
                        "type": "barge_in_ack",
                        "tts_id": pending_barge_in[0],
                        "timestamp": pending_barge_in[1],
                    }))
                continue

            bytes_message = message.get("bytes")
            if bytes_message is None:
                continue
            # If VAD already retired the old turn, the completed recording must
            # reuse that transaction.  Incrementing tts_id again would make the
            # silent bridge and the new response belong to different turns.
            if pending_barge_in is not None:
                _tts_id, req_timestamp = pending_barge_in
                pending_barge_in = None
            else:
                _tts_id, req_timestamp = cancel_active_reply("new_user_audio")
            yystart = time.time()
            request_started_monotonic = time.monotonic()
            print(f"received: {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
            # 保存传过来的音频
            audio_name = (
                datetime.now().strftime("%Y%m%d%H%M%S") + 
                token + 
                randName() + 
                ".wav"
            )
            out_file_path = os.path.join(save_path, "audio", audio_name)
            os.makedirs(os.path.dirname(out_file_path), exist_ok=True)
            with open(out_file_path, "wb") as out_file:
                out_file.write(bytes_message)
            print(f'收到前端传来的音频在 {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
            # 写死用于测试
            # out_file_path = '/home/tianxuze/StyleSync_PyTorch/vh_platform/web_files/audio/20240419093256some_tokenhgcfo.wav'
            try:
                # ASR 音频转文字
                asr_res = asr(out_file_path)
                if asr_res.strip() == "":
                    continue

                # # PUNC 加标点
                # punc_res = punc_online.text2punctext(asr_res)
                # punc_res_origin = punc_res
                # print("PUNC 结果: ", punc_res)

                # # BART 文本纠错
                # bart_res = bart_online.bart_tecc(punc_res)
                # print("bart_tecc 结果: ", bart_res)
                bart_res = asr_res
            except Exception as e:
                print("出错：", e)
                continue
            
            yyend = time.time()
            print(f"处理结束: {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
            print(f"asr结果:{bart_res}")
            print(f"音频处理时间: {yyend - yystart}")

            asr_correction = correct_asr_with_recent_reply(
                bart_res,
                last_assistant_text,
            )
            print(
                "[asr_context_decision] "
                + json.dumps(
                    asr_correction.as_log_record(bart_res),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                flush=True,
            )
            if asr_correction.changed:
                bart_res = asr_correction.text

            # ------------------------------------------------------------
            # 使用 pycorrector 会出现段错误
            # pycorrect_res, _ = pycorrector.correct(bart_res)
            # print("pycorrector 结果: ", pycorrect_res)
            # ------------------------------------------------------------

            # 重置 TTS 首句标记，准备新一轮对话
            reset_xtts_first_sentence_flag()

            # 判断是否是停止指令
            normalized_command = ''.join(
                ch for ch in bart_res.strip().replace(' ', '')
                if ch not in '，。！？、,.!?；;：:'
            )
            stop_commands = {
                "停", "停下", "停下来", "暂停", "停止", "可以了",
                "别说了", "闭嘴",
            }
            is_stop = normalized_command in stop_commands
            if is_stop:
                print(f"[reply_cancelled_by_voice] command={normalized_command}")
                await websocket.send_text(json.dumps({"type": "reply_interrupted"}))
                continue

            # 苏轼大模型生成回答
            try:
                #print(f"llm开始生成:{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
                response_audios_path = os.path.join(save_path, "response", "audios", audio_name.split('.')[0])
                os.makedirs(response_audios_path, exist_ok=True)

                # 调用大模型生成回答（必须await等待完成）
                memory_candidate, full_answer = await ask_llm_by_stream(
                    bart_res, 
                    history_messages, 
                    max_message_turns, 
                    _tts_id, 
                    text_queue, 
                    response_audios_path, 
                    current_timestamp,
                    token,
                    rag_session_id,
                    character,
                    request_started_monotonic,
                )
                if full_answer:
                    last_assistant_text = full_answer
                    history_messages.extend([
                        {"role": "user", "content": bart_res},
                        {"role": "assistant", "content": full_answer},
                    ])
                    del history_messages[:max(
                        0, len(history_messages) - max_message_turns * 2
                    )]
                if memory_candidate:
                    await websocket.send_text(json.dumps({
                        "type": "memory_candidate",
                        "memory": memory_candidate,
                    }, ensure_ascii=False))
            except Exception as e:
                # 网络请求失败, 还没实现提示
                print("in moonai: ", e)
    except WebSocketDisconnect:
        # 客户端连接断开
        print('Audio:', 'Client disconnected')
    finally:
        # Only the currently active audio socket may stop the media session.
        if audio_generation.value == session_generation:
            audio_flag.value = 0


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)
        print(f"文件 {filename} 删除成功！")
    else:
        print(f"文件 {filename} 不存在。")



def second_uvicorn(port, audio_queue, data_queue, result_queue, text_queue, playback_audio_queue, tts_id, tts_streaming_id, audio_flag, audio_generation, token_lengths, global_timestamp, idle_reserved_frames, idle_sent_unreported_frames, idle_frame_lock):
    current_pid = os.getpid()
    print(f"second_uvicorn进程ID: {current_pid}")
    # This is the speaking-video working window, not an idle-frame limit.
    # A 27-frame Wav2Lip speaking segment must never be stopped halfway by an
    # 8-frame browser gate: the single inference worker would block on its
    # output queue and every following segment would starve.
    # The browser owns presentation through audio PTS.  The server may deliver
    # talking JPEGs ahead of that clock, but keeps a bounded virtual transport
    # lead so a fast Wav2Lip worker cannot grow browser memory without limit.
    frontend_video_high_water = max(
        16, int(os.environ.get("VCF_FRONTEND_VIDEO_HIGH_WATER_FRAMES", "30"))
    )
    video_frame_interval_sec = min(0.10, max(
        0.02, float(os.environ.get("VCF_VIDEO_PACE_FRAME_INTERVAL_SEC", "0.04"))
    ))
    video_prefill_frames = min(frontend_video_high_water, max(
        1, int(os.environ.get("VCF_VIDEO_PREFILL_FRAMES", "8"))
    ))
    video_low_water_frames = min(video_prefill_frames, max(
        0, int(os.environ.get("VCF_VIDEO_LOW_WATER_FRAMES", "4"))
    ))
    # A new browser needs a tiny display reserve before the normal cadence
    # begins.  This is only for the initial connection; it must not turn into
    # a recurring burst on later turns.
    video_send_prime_frames = max(
        0, int(os.environ.get("VCF_VIDEO_SEND_PRIME_FRAMES", "12"))
    )
    # Transport is a bounded confirmation window, not a per-JPEG timer.  The
    # browser acknowledges the final frame actually painted to its canvas;
    # this keeps only a small, real presentation lead across the network.
    video_transport_window_frames = max(
        4, int(os.environ.get("VCF_VIDEO_TRANSPORT_WINDOW_FRAMES", "12"))
    )
    video_transport_max_batch_frames = min(
        video_transport_window_frames,
        max(1, int(os.environ.get("VCF_VIDEO_TRANSPORT_MAX_BATCH_FRAMES", "3"))),
    )
    # A speaking request is admitted only when its entire output has a
    # reserved place in result_queue.  This is admission control at a segment
    # boundary, rather than accidental backpressure halfway through Wav2Lip.
    speech_result_capacity = max(
        48, int(os.environ.get("VCF_VIDEO_RESULT_QUEUE_FRAMES", "96"))
    )
    speech_segment_reserve_frames = max(
        8, int(os.environ.get("VCF_VIDEO_SEGMENT_RESERVE_FRAMES", "40"))
    )
    speech_result_safety_frames = max(
        2, int(os.environ.get("VCF_VIDEO_RESULT_SAFETY_FRAMES", "8"))
    )
    speech_data_prefetch = max(
        0, int(os.environ.get("VCF_VIDEO_DATA_PREFETCH", "1"))
    )
    
    # ═══════════════════════════════════════════════════════════════
    # 【重要】fork 后 CUDA 设备设置丢失，必须重新设置
    # 否则子进程中首次 CUDA 操作会在 cuda:0 上创建上下文
    # ═══════════════════════════════════════════════════════════════
    try:
        import torch
        _tts_dev = int(os.environ.get("TTS_DEVICE", "cuda:0").split(":")[1])
        torch.cuda.set_device(_tts_dev)
        print(f"  ✓ 子进程 CUDA 默认设备设置为 cuda:{_tts_dev}")
    except Exception:
        pass
    
    skip_backend_warmup = os.environ.get("SKIP_BACKEND_WARMUP", "0").lower() in {"1", "true", "yes", "on"}
    if skip_backend_warmup:
        print("SKIP_BACKEND_WARMUP=1: skipping ASR/LLM/TTS startup warmup before video server")
    else:
        # TTS 子进程：只预热 TTS（与 ASR 分设备，避免抢 GPU）
        # 在子进程里预热ASR模型
        # ==============================================
        print("=" * 60)
        print("子进程正在预热ASR模型...")
        print("=" * 60)
        try:
            warmup_audio_path = os.path.join(base_dir, "reference", "zhongli_reference.wav")
            print(f"预热音频文件: {warmup_audio_path}")
            start_time = time.time()
            text = asr(warmup_audio_path)
            warmup_time = time.time() - start_time
            print(f"ASR预热完成！耗时: {warmup_time:.2f}秒")
            print(f"识别结果: {text}")
        except Exception as e:
            print(f"ASR预热失败: {e}")
        print("=" * 60)
    
        # ==============================================
        # 预热 LLM 模型
        # ==============================================
        print("=" * 60)
        print("子进程正在预热 LLM 模型...")
        print("=" * 60)
        try:
            import requests as sync_requests
            llm_api_base = os.getenv("LLM_API_BASE", "http://127.0.0.1:18082/v1").rstrip("/")
            llm_model = os.getenv("LLM_MODEL", "qwen3-30b-a3b-instruct-2507-fp8")
            start_time = time.time()
            resp = sync_requests.post(
                f"{llm_api_base}/chat/completions",
                json={
                    "model": llm_model,
                    "messages": [{"role": "user", "content": "预热"}],
                    "stream": False,
                    "max_tokens": 32
                },
                timeout=30
            )
            if resp.status_code == 200:
                warmup_time = time.time() - start_time
                print(f"✓ LLM 模型预热完成！模型: {llm_model}, 耗时: {warmup_time:.2f}秒")
            else:
                print(f"⚠ LLM 预热返回状态码: {resp.status_code}")
        except Exception as e:
            print(f"LLM预热失败: {e}")
        print("=" * 60)
    
        # ==============================================
        # 在子进程里预热 TTS模型（Fish Speech S2 Pro 流式 + 音色克隆）
        # ==============================================
        print("=" * 60)
        print(f"子进程正在预热 {TTS_ENGINE.upper()} TTS模型（流式 + 音色克隆）...")
        print("=" * 60)
        try:
            custom_voice_path = os.path.join(base_dir, "reference", "zhongli_reference.wav")
            if os.path.exists(custom_voice_path):
                print(f"正在设置参考音频: {custom_voice_path}")
                warmup_tts_for_serve(custom_voice_path)
                print("✓ 参考音频设置成功！")
            else:
                warmup_tts_for_serve()
        
            if os.environ.get("SKIP_TTS_COMPILE_WARMUP", "0").lower() in {"1", "true", "yes", "on"}:
                # Keep torch.compile enabled for production inference.  This
                # only skips the expensive multi-text graph sweep so the video
                # WebSocket can become available after the model itself is ready.
                print("SKIP_TTS_COMPILE_WARMUP=1: deferring multi-text graph warmup")
            else:
                warmup_tts_inference()

            # Encode all role references and run one real short generation per
            # role. Selecting a cached prompt alone does not warm the semantic
            # prefill shape used by that role's first live sentence.
            role_generation_prewarm = os.environ.get(
                "VCF_TTS_ROLE_GENERATION_PREWARM", "1"
            ).strip().lower() in {"1", "true", "yes", "on"}
            for warm_role_id in ("su_shi", "li_bai", "li_qingzhao"):
                warm_voice_audio, warm_voice_text = get_character_voice_config(warm_role_id)
                select_tts_voice(
                    warm_voice_audio,
                    warm_voice_text,
                    warm_role_id,
                )
                if role_generation_prewarm:
                    warm_started = time.perf_counter()
                    try:
                        warm_chunks = 0
                        for _warm_sr, _warm_audio in unified_stream_tts("好。"):
                            warm_chunks += 1
                        print(
                            f"[tts_role_generation_prewarm] role={warm_role_id} "
                            f"status=ok chunks={warm_chunks} "
                            f"elapsed_ms={(time.perf_counter() - warm_started) * 1000.0:.1f}",
                            flush=True,
                        )
                    except Exception as warm_exc:
                        print(
                            f"[tts_role_generation_prewarm] role={warm_role_id} "
                            f"status=failed error={type(warm_exc).__name__}: {warm_exc}",
                            flush=True,
                        )
            # The default page opens Su Shi. Restore its already-warmed prompt
            # after covering every role-specific prompt shape.
            default_voice_audio, default_voice_text = get_character_voice_config("su_shi")
            select_tts_voice(default_voice_audio, default_voice_text, "su_shi")
            print("[tts_voice_prewarm] roles=su_shi,li_bai,li_qingzhao", flush=True)
        except Exception as e:
            print(f"{TTS_ENGINE.upper()} TTS预热失败: {e}")
            print("TTS将在首次请求时延迟加载...")
        print("=" * 60)
    
    # A browser reconnect must never start a second Fish-S2 model load while
    # the first one is still loading.  One model already occupies most of the
    # GPU; concurrent loads cause OOM and also starve the video WebSocket.
    tts_init_lock = threading.Lock()
    # RTC renegotiation and the WebSocket fallback can briefly coexist. They
    # must never synthesize sentences concurrently, otherwise turn_end can
    # overtake speech segments that are still being generated.
    tts_work_lock = threading.Lock()
    tts_timeline_state = {"turn_id": None, "next_samples": 0}
    # WebRTC and the legacy video WebSocket may overlap during reconnect.
    # Treat them as two transports for one ordered media producer: only one
    # worker may consume audio_queue or enqueue idle video at a time, and the
    # terminal marker must survive a handoff from one worker to the other.
    video_work_lock = threading.Lock()
    video_handoff_state = {"pending_turn_end": None}
    # This deque belongs to the media pipeline, not to a PeerConnection.  A
    # reconnect may replace the RTC track, but must not delete frames already
    # removed from result_queue after Wav2Lip advanced the source cursor.
    video_transport_pending = deque()
    last_media_character_by_token = {}

    def reset_media_process_for_character_switch(token, previous_id, character_id):
        """Clear child-process state that the 14001 selector cannot own."""
        pending_count = len(video_transport_pending)
        video_transport_pending.clear()
        drained = {
            "audio_queue": drain_queue(audio_queue),
            "data_queue": drain_queue(data_queue),
            "result_queue": drain_queue(result_queue),
            "text_queue": drain_queue(text_queue),
            "playback_audio_queue": drain_queue(playback_audio_queue),
        }
        with idle_frame_lock:
            idle_reserved_frames.value = 0
            idle_sent_unreported_frames.value = 0
        token_lengths[0] = 0
        token_lengths[1] = 0
        video_handoff_state["pending_turn_end"] = None
        tts_timeline_state["turn_id"] = None
        tts_timeline_state["next_samples"] = 0
        print(
            f"[media_process_role_reset] token={token} from={previous_id} "
            f"to={character_id} pending={pending_count} drained={drained}",
            flush=True,
        )

    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    idle_video_path = os.environ.get(
        "IDLE_VIDEO_PATH",
        os.path.join(base_dir, "wav2lip384x384", "reference videos", "4.mp4"),
    )
    idle_video_frames = load_idle_video_frames(idle_video_path, target_fps=30)

    # WebRTC is the primary media transport. The existing /video and
    # /media_audio WebSockets remain available as a rollback path while the
    # browser and network-specific details are tuned.
    from aiortc import RTCPeerConnection, RTCSessionDescription, RTCRtpSender
    from webrtc_transport import (
        AvatarAudioTrack,
        AvatarVideoTrack,
        WebRTCMediaState,
        prefer_h264,
    )

    class WebRTCOffer(BaseModel):
        sdp: str
        type: str

    webrtc_sessions = {}

    def rtc_owns_media(token):
        """Keep legacy WebSockets as standby, never a second queue consumer."""
        session = webrtc_sessions.get(token)
        return bool(
            session and
            not session.get("closing") and
            session["pc"].connectionState not in {"failed", "closed"}
        )

    async def close_webrtc_session(token, session, close_peer=True):
        if not session or session.get("closing"):
            return
        session["closing"] = True
        state = session["state"]
        state.closed = True
        session["stop_event"].set()
        for track_name in ("audio_track", "video_track"):
            try:
                session[track_name].stop()
            except Exception:
                pass
        for worker in session.get("workers", []):
            if worker.is_alive():
                await asyncio.to_thread(worker.join, 2.0)
        if close_peer and session["pc"].connectionState != "closed":
            await session["pc"].close()
        if webrtc_sessions.get(token) is session:
            webrtc_sessions.pop(token, None)
        print(f"[webrtc_closed] token={token}", flush=True)

    @app.get("/webrtc/config")
    async def webrtc_config():
        ice_servers = []
        raw_ice_servers = os.environ.get("VCF_WEBRTC_ICE_SERVERS_JSON", "").strip()
        if raw_ice_servers:
            try:
                parsed = json.loads(raw_ice_servers)
                if isinstance(parsed, list):
                    ice_servers = parsed
            except Exception as exc:
                print(f"[webrtc_ice_config_error] {exc}", flush=True)
        return {
            "enabled": True,
            "iceServers": ice_servers,
            "videoFps": 25,
            "audioJitterBufferTargetMs": int(
                os.environ.get("VCF_WEBRTC_AUDIO_JITTER_BUFFER_TARGET_MS", "40")
            ),
            "speechPrefillFrames": int(
                os.environ.get("VCF_WEBRTC_SPEECH_PREFILL_FRAMES", "8")
            ),
        }

    @app.post("/webrtc/offer/{token}")
    async def webrtc_offer(
        token: str,
        offer: WebRTCOffer,
        character_id: str = "su_shi",
    ):
        previous = webrtc_sessions.get(token)
        previous_character_id = (
            previous.get("character_id")
            if previous is not None
            else last_media_character_by_token.get(token)
        )
        if previous is not None:
            await close_webrtc_session(token, previous)

        requested_character = character_registry.get(character_id)
        session_character = (
            requested_character
            if requested_character.character_id == character_id and requested_character.ready
            else character_registry.get(character_registry.default_id)
        )
        if (previous_character_id is not None and
                previous_character_id != session_character.character_id):
            reset_media_process_for_character_switch(
                token, previous_character_id, session_character.character_id
            )
        last_media_character_by_token[token] = session_character.character_id

        video_generation = audio_generation.value
        if not audio_flag.value:
            raise HTTPException(status_code=409, detail="audio session is not ready")
        token_lengths[0] = 0
        token_lengths[1] = 0

        pc = RTCPeerConnection()
        state = WebRTCMediaState(
            video_generation,
            tts_id,
            prefill_frames=int(
                os.environ.get("VCF_WEBRTC_SPEECH_PREFILL_FRAMES", "12")
            ),
        )
        video_track = AvatarVideoTrack(
            result_queue,
            state,
            max_buffer_frames=int(
                os.environ.get("VCF_WEBRTC_VIDEO_BUFFER_FRAMES", "8")
            ),
            idle_reserved_frames=idle_reserved_frames,
            idle_frame_lock=idle_frame_lock,
            pending=video_transport_pending,
            character_id=session_character.character_id,
        )
        audio_track = AvatarAudioTrack(playback_audio_queue, state)
        stop_event = threading.Event()
        tts_streaming_event = threading.Event()

        session = {
            "pc": pc,
            "state": state,
            "video_track": video_track,
            "audio_track": audio_track,
            "stop_event": stop_event,
            "workers": [],
            "closing": False,
            "character_id": session_character.character_id,
        }
        webrtc_sessions[token] = session

        try:
            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=offer.sdp, type=offer.type)
            )
            pc.addTrack(audio_track)
            video_sender = pc.addTrack(video_track)
            for transceiver in pc.getTransceivers():
                if transceiver.sender is video_sender:
                    prefer_h264(transceiver, RTCRtpSender)
                    break

            put_worker = threading.Thread(
                target=put_data_thread,
                args=(
                    stop_event,
                    video_generation,
                    tts_streaming_event,
                    tts_streaming_id,
                    session_character.character_id,
                    video_work_lock,
                    video_handoff_state,
                ),
                name=f"webrtc-data-{token}",
            )
            tts_worker = threading.Thread(
                target=tts_thread,
                args=(
                    stop_event,
                    video_generation,
                    tts_streaming_event,
                    tts_streaming_id,
                    tts_init_lock,
                    tts_work_lock,
                    tts_timeline_state,
                ),
                name=f"webrtc-tts-{token}",
            )
            session["workers"] = [put_worker, tts_worker]
            put_worker.start()
            tts_worker.start()

            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)
        except Exception:
            await close_webrtc_session(token, session)
            raise

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            print(
                f"[webrtc_state] token={token} state={pc.connectionState}",
                flush=True,
            )
            if pc.connectionState in {"failed", "closed"}:
                await close_webrtc_session(
                    token, session, close_peer=pc.connectionState != "closed"
                )

        print(
            f"[webrtc_offer] token={token} generation={video_generation} "
            f"character={session_character.character_id}",
            flush=True,
        )
        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
        }

    @app.websocket("/media_audio/{token}")
    async def media_audio_process(websocket: WebSocket, token: str):
        """Dedicated TTS-audio transport.

        TTS WAV packets must never sit in front of JPEGs on the video socket.
        This endpoint keeps a small PTS-based audio runway, while Wav2Lip video
        owns its independent 25 FPS egress clock on /video.
        """
        await websocket.accept()
        print('---------- media audio accept ----------')
        media_generation = audio_generation.value
        audio_lead_sec = min(
            2.0, max(0.5, float(os.environ.get("VCF_AUDIO_TRANSPORT_LEAD_SEC", "1.2")))
        )
        pending_item = None
        active_turn = None
        active_turn_started_at = None
        rtc_standby_logged = False

        try:
            while True:
                if (not audio_flag.value or
                        audio_generation.value != media_generation or
                        websocket.client_state != WebSocketState.CONNECTED):
                    break

                # RTC is authoritative. Keep the legacy socket connected as a
                # hot standby, but never let it take packets from RTC's queue.
                if rtc_owns_media(token):
                    if not rtc_standby_logged:
                        print(f"[media_audio_standby] token={token} owner=rtc", flush=True)
                        rtc_standby_logged = True
                    await asyncio.sleep(0.05)
                    continue
                rtc_standby_logged = False

                if pending_item is None:
                    try:
                        pending_item = playback_audio_queue.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(0.002)
                        continue

                if (pending_item.get('generation') != media_generation or
                        pending_item.get('tts_id', -1) < tts_id.value):
                    pending_item = None
                    continue

                # WebAudio already plays the complete variable-length WAV. The
                # terminal marker exists for RTC's fixed 20 ms packetizer only.
                if pending_item.get('kind') == 'turn_end':
                    pending_item = None
                    continue

                meta = pending_item['meta']
                turn_id = meta.get('turn_id', pending_item.get('tts_id'))
                sample_rate = max(1, int(meta.get('sample_rate', 16000)))
                pts_samples = max(0, int(meta.get('audio_pts_samples', 0)))
                duration_samples = max(1, int(meta.get('duration_samples', 0)))

                # Each new answer has an independent audio PTS origin.  Send
                # its initial runway at once; afterwards never transport audio
                # more than audio_lead_sec ahead of real time.  This bounds
                # memory and bandwidth without making TTS wait for video.
                if turn_id != active_turn:
                    active_turn = turn_id
                    active_turn_started_at = time.monotonic()
                elapsed_sec = time.monotonic() - active_turn_started_at
                packet_end_sec = (pts_samples + duration_samples) / sample_rate
                if pts_samples > 0 and packet_end_sec > elapsed_sec + audio_lead_sec:
                    await asyncio.sleep(min(0.010, packet_end_sec - elapsed_sec - audio_lead_sec))
                    continue

                await websocket.send_bytes(
                    pack_media_packet(0x21, meta, pending_item['payload'])
                )
                print(
                    f"[media_audio_sent] segment={meta.get('segment_id')} "
                    f"turn={turn_id} pts={pts_samples} "
                    f"duration={duration_samples} samples lead={audio_lead_sec:.2f}s",
                    flush=True,
                )
                pending_item = None
        except (WebSocketDisconnect, ConnectionClosedError):
            print('Media audio: Client disconnected')
        except Exception as e:
            print('Media audio:', e)

    @app.websocket("/video/{token}")
    async def video_process(websocket: WebSocket, token: str, character_id: str = "su_shi"):
        await websocket.accept()
        print('---------- video accept ----------')
        video_generation = audio_generation.value

        # Do not clear global media queues on video reconnect. Audio session /
        # user utterance boundaries own queue reset; clearing here drops the
        # front of an in-flight answer when the browser reconnects video.
        token_lengths[0] = 0
        token_lengths[1] = 0
        stop_event = threading.Event()
        tts_streaming_event = threading.Event()
        requested_character = character_registry.get(character_id)
        session_character = (
            requested_character
            if requested_character.character_id == character_id and requested_character.ready
            else character_registry.get(character_registry.default_id)
        )
        previous_character_id = last_media_character_by_token.get(token)
        if (previous_character_id is not None and
                previous_character_id != session_character.character_id):
            reset_media_process_for_character_switch(
                token, previous_character_id, session_character.character_id
            )
        last_media_character_by_token[token] = session_character.character_id
        print(
            f"[video_character] token={token} requested={character_id} "
            f"active={session_character.character_id}",
            flush=True,
        )
        th = threading.Thread(
            target=put_data_thread,
            args=(
                stop_event, video_generation, tts_streaming_event,
                tts_streaming_id, session_character.character_id,
                video_work_lock, video_handoff_state,
            ),
        )
        th.start()
        th2 = threading.Thread(
            target=tts_thread,
            args=(
                stop_event,
                video_generation,
                tts_streaming_event,
                tts_streaming_id,
                tts_init_lock,
                tts_work_lock,
                tts_timeline_state,
            ),
        )
        th2.start()

        # Idle JPEGs remain on a 25fps media cadence.  Talking JPEGs are
        # delivered in bursts into a bounded ~1.2s virtual browser runway:
        # Wav2Lip can render them at about 50fps, while the browser later
        # presents them by audio PTS at exactly 25fps.  This moves the useful
        # jitter buffer from result_queue to the browser without unbounded
        # accumulation or changing source-frame order.
        last_sent_video_seq = -1
        prime_frames_remaining = min(
            video_transport_window_frames, video_send_prime_frames
        )
        frame_interval_sec = 1.0 / 25.0
        next_video_send_at = time.perf_counter()
        virtual_frontend_frames = 0
        virtual_frontend_last_drain_at = next_video_send_at
        last_burst_segment_id = None
        rtc_standby_logged = False

        def drain_virtual_frontend_lead(now):
            nonlocal virtual_frontend_frames, virtual_frontend_last_drain_at
            elapsed = now - virtual_frontend_last_drain_at
            retired = int(elapsed / frame_interval_sec)
            if retired > 0:
                virtual_frontend_frames = max(0, virtual_frontend_frames - retired)
                virtual_frontend_last_drain_at += retired * frame_interval_sec

        print(
            f"[video_transport_clock] idle_fps=25 prime_frames={prime_frames_remaining} "
            f"speech_burst_high={frontend_video_high_water}",
            flush=True,
        )

        try:
            # JPEGs have a dedicated WebSocket. TTS WAV packets are sent from
            # /media_audio, so a long audio response can never occupy this
            # video socket's send queue.
            while True:
                # Close stale video sockets as soon as a newer audio session
                # takes ownership. Do not explicitly close here: doing so while
                # a send is in flight caused the send-after-close ASGI race.
                if (not audio_flag.value or
                        audio_generation.value != video_generation or
                        websocket.client_state != WebSocketState.CONNECTED):
                    print("Audio session changed/disconnected, stopping video stream")
                    break
                # AvatarVideoTrack and this fallback socket must not consume
                # result_queue concurrently. Splitting a single frame timeline
                # across them appears as missing/closed-mouth frames in RTC.
                if rtc_owns_media(token):
                    if not rtc_standby_logged:
                        print(f"[video_standby] token={token} owner=rtc", flush=True)
                        rtc_standby_logged = True
                    await asyncio.sleep(0.05)
                    continue
                rtc_standby_logged = False
                if not video_transport_pending and result_queue.empty():
                    # Do not busy-spin inside the async websocket handler.
                    await asyncio.sleep(0.002)
                    continue
                else:
                    start = time.time()
                    # 逐帧返回的方法
                    data = (
                        video_transport_pending.popleft()
                        if video_transport_pending
                        else result_queue.get()
                    )
                    frame_character_id = data.get("character_id")
                    if (frame_character_id is not None and
                            frame_character_id != session_character.character_id):
                        if data.get("is_idle", False):
                            with idle_frame_lock:
                                idle_reserved_frames.value = max(
                                    0, idle_reserved_frames.value - 1
                                )
                        print(
                            f"[websocket_role_frame_drop] "
                            f"character={session_character.character_id} "
                            f"received={frame_character_id} "
                            f"source_seq={data.get('source_seq')}",
                            flush=True,
                        )
                        continue
                    #_tts_id = data['tts_id']
                    segment_id = data.get('segment_id')
                    is_idle_frame = (
                        data.get('is_idle') is True or
                        (isinstance(segment_id, str) and segment_id.startswith('idle:'))
                    )
                    # Static material is deliberately shown at source speed.
                    # Talking video, in contrast, must arrive early enough to
                    # absorb network/browser jitter before its audio PTS.
                    # The local virtual lead is only a memory safety cap; it
                    # never blocks Wav2Lip production or changes frame order.
                    if is_idle_frame and prime_frames_remaining <= 0:
                        now = time.perf_counter()
                        remaining = next_video_send_at - now
                        if remaining > 0:
                            await asyncio.sleep(remaining)
                    elif not is_idle_frame:
                        while True:
                            now = time.perf_counter()
                            drain_virtual_frontend_lead(now)
                            if virtual_frontend_frames < frontend_video_high_water:
                                break
                            await asyncio.sleep(min(
                                0.004,
                                max(0.001, next_video_send_at - now),
                            ))
                        if segment_id != last_burst_segment_id:
                            last_burst_segment_id = segment_id
                            print(
                                f"[video_transport_burst] segment={segment_id} "
                                f"lead={virtual_frontend_frames}/{frontend_video_high_water} "
                                f"result_q={result_queue.qsize()}",
                                flush=True,
                            )
                    frame_tts_id = data.get('tts_id')
                    continuity_only = (
                        isinstance(frame_tts_id, (int, np.integer)) and
                        frame_tts_id < tts_id.value
                    )
                    img = data['img']
                    meta = {
                        'tts_id': data.get('tts_id'),
                        'turn_id': data.get('turn_id', data.get('tts_id')),
                        'segment_id': segment_id,
                        'sentence_id': data.get('sentence_id'),
                        'chunk_index': data.get('chunk_index'),
                        'frame_index': data.get('frame_index'),
                        'source_seq': data.get('source_seq'),
                        'source_asset': data.get('source_asset'),
                        'source_index': data.get('source_index'),
                        # Preserve the direct-TTS sample clock on JPEG packets
                        # too. The browser uses PTS=0 + frame 7 only to learn
                        # its future-turn preroll; presentation remains on the
                        # existing audio timeline.
                        'audio_pts_samples': data.get('audio_pts_samples'),
                        'video_pts_samples': data.get('video_pts_samples'),
                        'sample_rate': data.get('sample_rate', 16000),
                        'is_first_frame': data.get('is_first_frame', False),
                        'is_idle': data.get('is_idle', False),
                        'continuity_only': continuity_only,
                    }
                    next_video_seq = data.get('source_seq')
                    if next_video_seq is None:
                        next_video_seq = last_sent_video_seq + 1
                    meta['video_seq'] = next_video_seq
                    img_bytes = base64.b64decode(img)
                    if (audio_generation.value != video_generation or
                            websocket.client_state != WebSocketState.CONNECTED):
                        break

                    was_priming = prime_frames_remaining > 0
                    if was_priming:
                        prime_frames_remaining -= 1
                        if prime_frames_remaining == 0:
                            # The initial local runway has been sent.  Start
                            # the steady media clock from this exact point.
                            next_video_send_at = time.perf_counter() + frame_interval_sec
                    # Assign before send_bytes yields so an immediate browser
                    # acknowledgement cannot be accidentally clamped to the
                    # preceding sequence value.
                    last_sent_video_seq = next_video_seq
                    await websocket.send_bytes(pack_media_packet(0x12, meta, img_bytes))
                    virtual_frontend_frames += 1
                    if is_idle_frame and not was_priming:
                        next_video_send_at += frame_interval_sec
                        # A rare blocking socket send must not cause an
                        # unbounded catch-up burst.  Resume from "now" after
                        # a large outage; normal sub-frame jitter still keeps
                        # the original absolute deadline.
                        if next_video_send_at < time.perf_counter() - 0.20:
                            next_video_send_at = time.perf_counter() + frame_interval_sec
                    elif not is_idle_frame:
                        # Preserve a physical 40ms boundary if the next FIFO
                        # item is idle, while allowing the following talking
                        # item to bypass this deadline immediately.
                        next_video_send_at = time.perf_counter() + frame_interval_sec
                    # Browser telemetry is deliberately not part of this
                    # pipeline.  The server owns the media clock; a late
                    # browser report must never stall Wav2Lip.
                    if is_idle_frame:
                        with idle_frame_lock:
                            idle_reserved_frames.value = max(
                                0, idle_reserved_frames.value - 1
                            )
                    
                    end = time.time()
                    #if flag:
                        #print(f'发送时间{end - start}')
        except WebSocketDisconnect as e:
            print('Video:', 'Client disconnected')
            print('Video:', f'{e}')
        except ConnectionClosedError as e:
            print('Video:', 'Client disconnected, send failed')
            print('Video:', f'{e}')
        except Exception as e:
            print('Video:', f'{e}')
        finally:
            print('put_data_thread,tts_thread is going to be killed')
            stop_event.set()
            th.join()
            th2.join()
            print('put_data_thread,tts_thread is killed')
            # A video socket can reconnect while the audio/LLM/TTS session is
            # still alive. Clearing text/result queues here drops paragraphs.
            # Only clear when the owning audio session has actually ended.
            if audio_generation.value == video_generation and not audio_flag.value:
                drain_queue(audio_queue)
                discard_unstarted_video_requests(
                    data_queue, idle_reserved_frames, idle_frame_lock,
                    "audio_session_ended",
                )
                drain_queue(text_queue)
                print('queue cleared after audio session ended')
            else:
                print('video session stopped without clearing active queues')

    def put_data_thread(
            stop_event, video_generation, tts_streaming_event,
            tts_streaming_id, session_character_id, work_lock,
            handoff_state):
        # 创建静音音频
        sample_rate = 16000
        # Idle frames must remain continuous with the next talking frames, but
        # they must not build a seconds-long lead that has to be dropped at a
        # speech boundary.  This is only the request granularity; the cached
        # source video itself still keeps its complete ping-pong sequence.
        # A small idle unit bounds the amount of ordered static work ahead of
        # speech while preserving the source-video cursor's continuity.
        duration_seconds = max(0.08, float(os.environ.get('VCF_IDLE_AUDIO_SEC', '0.16')))
        num_samples = int(sample_rate * duration_seconds)
        empty_audio = np.zeros((num_samples, 1), dtype=np.float32)

        # One idle request creates duration_seconds * 25 frames.  Keep the
        # request unit small (normally 4 frames / 160ms), but refill before
        # that unit has drained.  Serially waiting for all four frames to be
        # sent creates a visible gap whenever one Wav2Lip/JPEG operation has
        # ordinary scheduling jitter.
        idle_production_interval = max(
            duration_seconds,
            float(os.environ.get('VCF_IDLE_PRODUCTION_INTERVAL_SEC', str(duration_seconds))),
        )
        # This is a backend-owned cap, not a browser queue target.  With the
        # normal 2-frame refill watermark and 4-frame unit it keeps 2-6
        # continuous idle frames in the producer/transport pipeline. This
        # limits the ordered handoff cost to at most 240 ms without deleting
        # any frame that has already advanced the global reference cursor.
        idle_total_lead_frames = max(
            4, int(os.environ.get('VCF_IDLE_TOTAL_LEAD_FRAMES', '6'))
        )
        # Browser reports are only a hard-cap safeguard. Keep two frames of
        # transport/report race margin inside the short idle budget.
        idle_telemetry_safety_frames = max(
            0, int(os.environ.get('VCF_IDLE_TELEMETRY_SAFETY_FRAMES', '2'))
        )
        idle_expected_frames = max(1, int(round(duration_seconds * 25.0)))
        idle_refill_low_water_frames = max(
            0,
            min(
                idle_total_lead_frames - idle_expected_frames,
                int(os.environ.get('VCF_IDLE_REFILL_LOW_WATER_FRAMES', '4')),
            ),
        )
        idle_result_high_water = max(
            1, int(os.environ.get('VCF_IDLE_RESULT_HIGH_WATER_FRAMES', '4'))
        )

        empty_audio_path = os.path.join(base_dir, 'web_files', "empty_audio.wav")
        os.makedirs(os.path.dirname(empty_audio_path), exist_ok=True)
        wavfile.write(empty_audio_path, sample_rate, empty_audio)

        # Use a monotonic media clock. If the producer is blocked by the hard
        # cap, resume with one unit only; never burst to catch up.
        idle_next_due_time = time.monotonic()
        print(
            f"[idle_timing] clip={duration_seconds:.3f}s frames={idle_expected_frames} "
            f"producer_interval={idle_production_interval:.3f}s "
            f"refill_low={idle_refill_low_water_frames} lead_cap={idle_total_lead_frames} "
            f"safety={idle_telemetry_safety_frames} "
            f"result_high={idle_result_high_water}",
            flush=True,
        )

        # A terminal marker is inserted into audio_queue by tts_thread only
        # after every real segment of a response. It is shared because an RTC
        # reconnect can replace this worker while the marker is waiting for
        # the final talking task to leave data_queue.
        idle_frame_index = 0
        
        while not stop_event.is_set():
            # 检查音频连接状态
            if not audio_flag.value or audio_generation.value != video_generation:
                print('put_data_thread killed by audio_flag')
                break
            if not work_lock.acquire(timeout=0.05):
                continue
            pending_turn_end = handoff_state.get("pending_turn_end")
            # Once the terminal marker reaches the head of audio_queue, do
            # not admit a later turn before this response's 4-frame silent
            # transition.  data_queue may already be empty because Wav2Lip
            # has dequeued the final talking task; appending now still keeps
            # FIFO order behind that in-flight task.
            if pending_turn_end is not None:
                marker_tts_id = pending_turn_end.get("tts_id", -1)
                marker_timestamp = pending_turn_end.get("timestamp", -1)
                if (marker_tts_id < tts_id.value or
                        marker_timestamp < global_timestamp.value):
                    print(
                        f"[turn_end_drop] stale turn={marker_tts_id} "
                        f"current={tts_id.value}",
                        flush=True,
                    )
                    handoff_state["pending_turn_end"] = None
                    pending_turn_end = None
                elif data_queue.qsize() == 0:
                    current_time = time.monotonic()
                    segment_id = (
                        f"idle-transition:{video_generation}:{marker_tts_id}:"
                        f"{int(current_time * 1000)}"
                    )
                    data = {
                        'tts_id': marker_tts_id,
                        'turn_id': marker_tts_id,
                        'segment_id': segment_id,
                        'chunk_index': 0,
                        'audio': empty_audio_path,
                        'subtitle': '',
                        'audio_origin': empty_audio,
                        'timestamp': marker_timestamp,
                        'sentence_id': 0,
                        'is_idle': True,
                        'is_turn_transition': True,
                        'character_id': pending_turn_end.get('character_id', session_character_id),
                    }
                    with idle_frame_lock:
                        idle_reserved_frames.value += idle_expected_frames
                    data_queue.put(data)
                    # Normal idle production may resume after this one unit.
                    # Start its next deadline after the transition interval so
                    # it cannot submit a duplicate idle task in this cycle.
                    idle_next_due_time = current_time + idle_production_interval
                    tts_streaming_event.clear()
                    if tts_streaming_id.value == marker_tts_id:
                        tts_streaming_id.value = -1
                    print(
                        f"[turn_end_idle_enqueued] turn={marker_tts_id} "
                        f"segment={segment_id} frames={idle_expected_frames}",
                        flush=True,
                    )
                    handoff_state["pending_turn_end"] = None
                    pending_turn_end = None
                    work_lock.release()
                    continue
                else:
                    work_lock.release()
                    time.sleep(0.005)
                    continue

            # 处理音频队列中的数据
            if not audio_queue.empty():
                # Real speech must keep the video pipeline fed.  Frontend queue
                # length is a coarse, delayed signal; using it to block real
                # audio causes visible underruns when the browser briefly
                # buffers and then drains.  Keep only local pipeline watermarks.
                # Reserve enough result slots for a complete normal Fish/TTS
                # video segment (40 frames = 1.6 s) plus a safety margin
                # before Wav2Lip is allowed to start it.  Wav2Lip is the sole
                # producer, so once admitted this capacity cannot disappear.
                if (data_queue.qsize() < speech_data_prefetch and
                        result_queue.qsize() <= (
                            speech_result_capacity - speech_segment_reserve_frames - speech_result_safety_frames
                        )):
                #if data_queue.qsize() == 0 and result_queue.qsize() < 25 and token_lengths[0] < 50:
                    item = audio_queue.get()
                    if isinstance(item, dict) and item.get("kind") == "turn_end":
                        # This marker follows all real segments of the current
                        # reply in audio_queue.  Do not use a timeout: a
                        # timeout creates a silence hole exactly at reply end.
                        handoff_state["pending_turn_end"] = item
                        pending_turn_end = item
                        print(
                            f"[turn_end_seen] turn={item.get('tts_id')} "
                            f"waiting_for_data_q={data_queue.qsize()}",
                            flush=True,
                        )
                        work_lock.release()
                        continue
                    if isinstance(item, dict):
                        _tts_id = item.get("tts_id", 0)
                        audio = item.get("audio")
                        subtitle = item.get("subtitle", "")
                        raudio = item.get("audio_origin")
                        sentence_id = item.get("sentence_id", 0)
                        item_timestamp = item.get("timestamp", 0)
                        turn_id = item.get("turn_id", _tts_id)
                        segment_id = item.get("segment_id", f"{turn_id}:{sentence_id}")
                        chunk_index = item.get("chunk_index", sentence_id)
                        audio_pts_samples = item.get("audio_pts_samples")
                        duration_samples = item.get("duration_samples")
                        item_character_id = item.get("character_id", session_character_id)
                        request_started_monotonic = item.get("request_started_monotonic")
                    else:
                        _tts_id, audio, subtitle, raudio, sentence_id, item_timestamp = item
                        turn_id = _tts_id
                        segment_id = f"{turn_id}:{sentence_id}"
                        chunk_index = sentence_id
                        audio_pts_samples = None
                        duration_samples = None
                        item_character_id = session_character_id
                        request_started_monotonic = None
                    if _tts_id < tts_id.value or item_timestamp < global_timestamp.value:
                        print(f'tts_id {_tts_id} expired')
                        print(f"丢弃过期音频 (时间戳 {item_timestamp} < {global_timestamp.value})")
                        work_lock.release()
                        continue
                    # Do not discard already-produced idle frames here.  The
                    # Wav2Lip reference queue consumes source frames in order;
                    # skipping its visible idle output creates a head/body
                    # jump at the silence-to-speech boundary.  Keep the lead
                    # short instead (see filler_target below) and play it out.
                    data = {
                        'tts_id': _tts_id,
                        'turn_id': turn_id,
                        'segment_id': segment_id,
                        'chunk_index': chunk_index,
                        'audio': audio,
                        'subtitle': subtitle,
                        'audio_origin': raudio,
                        'sentence_id': sentence_id,
                        'audio_pts_samples': audio_pts_samples,
                        'duration_samples': duration_samples,
                        'character_id': item_character_id,
                        'request_started_monotonic': request_started_monotonic,
                    }
                    data_queue.put(data)
                    print(
                        f"[speech_admitted] segment={segment_id} reserve={speech_segment_reserve_frames} "
                        f"result_q={result_queue.qsize()}/{speech_result_capacity} "
                        f"data_q={data_queue.qsize()}",
                        flush=True,
                    )
                    # Resume the idle producer promptly once this speech turn
                    # is over; it remains disabled while TTS is streaming.
                    idle_next_due_time = time.monotonic()
                else:
                    # Leave real audio queued until the next complete-segment
                    # admission window opens. Do not create filler or spin a
                    # CPU core while waiting for the sender to drain frames.
                    time.sleep(0.005)
            else:
                # The producer runs on its own 25 FPS media clock.  Browser
                # reports are telemetry only: they must never decide whether
                # the next static Wav2Lip unit is allowed to exist.  A stale
                # report previously created multi-second clock gaps here.
                with idle_frame_lock:
                    idle_unsent_frames = idle_reserved_frames.value
                idle_can_produce = (
                    # Refill *before* the current static unit drains.  The
                    # source cursor remains FIFO because every request still
                    # passes through the one Wav2Lip/data_queue path.  This
                    # reads no browser queue state and never drops frames.
                    idle_unsent_frames <= idle_refill_low_water_frames and
                    idle_unsent_frames + idle_expected_frames <= idle_total_lead_frames
                )
                # if final and text_queue.empty() and data_queue.qsize() == 0 and result_queue.qsize() < 25:
                # print(f"长度: {token_lengths[0]}")
                # 只有在没有音频、没有文本等待处理时才生成静音
                # Filler is only for the genuinely idle avatar.  Once a TTS
                # response is being prepared, inserting 200 ms filler blocks
                # into the same FIFO puts artificial silence between real TTS
                # chunks and makes syllables sound stretched or cut off.
                # A cancel increments tts_id in the audio process before ASR.
                # If a Fish call is still unwinding, its local Event may remain
                # set briefly; its owner id is now stale, so idle may resume.
                active_stream_is_current = (
                    tts_streaming_event.is_set() and
                    tts_streaming_id.value == tts_id.value
                )
                if (not active_stream_is_current and
                        data_queue.qsize() == 0 and
                        result_queue.qsize() < idle_result_high_water and
                        idle_can_produce):
                    current_time = time.monotonic()
                    # Do not rate-limit this refill by wall time.  The bounded
                    # 8-12 frame reservoir above is the pacing mechanism; a
                    # 160ms submit interval was exactly what let the canvas
                    # run dry after a single slow inference batch.
                    _tts_id = tts_id.value
                    segment_id = f"idle:{video_generation}:{int(current_time * 1000)}"
                    data = {
                        'tts_id': _tts_id,
                        'turn_id': _tts_id,
                        'segment_id': segment_id,
                        'chunk_index': 0,
                        'audio': empty_audio_path,
                        'subtitle': '',
                        'audio_origin': empty_audio,
                        'timestamp': global_timestamp.value,
                        'sentence_id': 1 if active_stream_is_current else 0,
                        'is_idle': True,
                        'character_id': session_character_id,
                    }
                    print(
                        f"[idle_request] segment={segment_id} clip={duration_seconds:.3f}s "
                        f"frames={idle_expected_frames} refill_low={idle_refill_low_water_frames} "
                        f"server_pending={idle_unsent_frames} "
                        f"server_target={idle_total_lead_frames} "
                        f"result_q={result_queue.qsize()}",
                        flush=True,
                    )
                    with idle_frame_lock:
                        idle_reserved_frames.value += idle_expected_frames
                    data_queue.put(data)

                    idle_next_due_time = current_time + idle_production_interval
                    # final = max(final - 1, 0)
                # 避免CPU忙等
                time.sleep(0.01)
            work_lock.release()

    # def put_data_thread(stop_event):
    #     # 创建静音音频（0.2秒）
    #     sample_rate = 16000
    #     duration_seconds = 0.2
    #     num_samples = int(sample_rate * duration_seconds)
    #     empty_audio = np.zeros((num_samples, 1), dtype=np.float32)

    #     empty_audio_path = os.path.join(base_dir, 'web_files', "empty_audio.wav")
    #     os.makedirs(os.path.dirname(empty_audio_path), exist_ok=True)
    #     wavfile.write(empty_audio_path, sample_rate, empty_audio)

    #     # 关键：记录「上次向 data_queue 放入真实音频」的时间
    #     last_real_audio_time = time.time()
    #     silence_interval = 0.15  # 每 150ms 最多补一次静音，避免轰炸

    #     while not stop_event.is_set():
    #         if not audio_flag.value:
    #             print('put_data_thread killed by audio_flag')
    #             break

    #         current_time = time.time()

    #         # 优先处理真实音频
    #         if not audio_queue.empty():
    #             if data_queue.qsize() < 25:  # 限制 data_queue 深度
    #                 _tts_id, audio, subtitle, raudio, sentence_id, item_timestamp = audio_queue.get()
    #                 if _tts_id < tts_id.value or item_timestamp < global_timestamp.value:
    #                     print(f'丢弃过期音频 (时间戳 {item_timestamp} < {global_timestamp.value})')
    #                     continue
    #                 data = {
    #                     'tts_id': _tts_id,
    #                     'audio': audio,
    #                     'subtitle': subtitle,
    #                     'audio_origin': raudio,
    #                     'sentence_id': sentence_id
    #                 }
    #                 data_queue.put(data)
    #                 last_real_audio_time = current_time  # 只有放入真实音频才更新
    #                 print(f'音频{_tts_id}_{sentence_id}放入data_queue')
            
    #         else:
    #             # 没有真实音频时，根据「距离上次真实音频的时间」决定是否补静音
    #             time_since_real_audio = current_time - last_real_audio_time

    #             # 条件：data_queue 不满 && TTS 队列也不积压 && 距离上次真实音频已过去足够久
    #             # 关键：不依赖 text_queue.empty()，而是看 TTS 是否真的追平了
    #             if (data_queue.qsize() < 25 
    #                     and result_queue.qsize() < 25
    #                     and token_lengths[0] < 25
    #                     and time_since_real_audio >= silence_interval):
    #                 data = {
    #                     'tts_id': tts_id.value,
    #                     'audio': empty_audio_path,
    #                     'subtitle': '',
    #                     'audio_origin': empty_audio,
    #                     'sentence_id': 0
    #                 }
    #                 data_queue.put(data)
    #                 # 补静音后不更新 last_real_audio_time，
    #                 # 这样会继续补，直到真实音频到来
    #                 print(f'静音放入data_queue (距上次真实音频 {time_since_real_audio:.2f}s)')

    #         time.sleep(0.01)
    
    def tts_thread(
        stop_event,
        video_generation,
        tts_streaming_event,
        tts_streaming_id,
        init_lock,
        work_lock,
        timeline_state,
    ):
        MIN_LIPSYNC_AUDIO = 0.15  # 最小时长阈值（秒）
        MIN_LIPSYNC_SAMPLES = int(16000 * MIN_LIPSYNC_AUDIO)
        
        print("TTS???????...")
        tts_start_time = time.time()
        try:
            # This is process-global state in asr_tts2. Serialize it across
            # video reconnects so an old socket cannot race a new socket into
            # loading a second 20+ GB Fish model.
            with init_lock:
                # The media process already loaded the model and cached every
                # role before opening port 14002.  Re-entering
                # warmup_tts_for_serve(ref_audio) on every RTC connection used
                # to re-encode/switch the active voice and cost about 0.47 s.
                prepare_tts_worker()
            # Full compile warmup is not blocking this thread; otherwise
            # user text waits behind a long graph-building pass.
            warmup_time = time.time() - tts_start_time
            print(f"{TTS_ENGINE.upper()} TTS????????: {warmup_time:.2f}?")
        except Exception as e:
            print(f"{TTS_ENGINE.upper()} TTS?????: {e}")

        while not stop_event.is_set():
            if not audio_flag.value or audio_generation.value != video_generation:
                print('tts_thread killed by audio_flag')
                break
            if not text_queue.empty():
                if not work_lock.acquire(timeout=0.05):
                    continue
                if stop_event.is_set():
                    work_lock.release()
                    break
                # Another reconnect worker may have observed the same non-empty
                # state before waiting on the lock. Re-check atomically so it
                # cannot block here holding the only TTS ordering lock.
                try:
                    text_item = text_queue.get_nowait()
                except queue.Empty:
                    work_lock.release()
                    continue
                if isinstance(text_item, dict) and text_item.get("kind") == "turn_end":
                    marker_tts_id = text_item.get("tts_id", -1)
                    marker_timestamp = text_item.get("timestamp", -1)
                    # Only pass through the terminal marker for media actually
                    # generated by this still-current response.  It is queued
                    # in audio_queue so it cannot overtake a real speech item.
                    if (marker_tts_id == tts_id.value and
                            timeline_state["turn_id"] == marker_tts_id and
                            timeline_state["next_samples"] > 0):
                        audio_queue.put({
                            "kind": "turn_end",
                            "tts_id": marker_tts_id,
                            "turn_id": marker_tts_id,
                            "timestamp": marker_timestamp,
                            "character_id": text_item.get("character_id", "su_shi"),
                        })
                        # The RTC audio track needs the same ordered terminal
                        # marker to distinguish a temporary producer gap from
                        # the true end of the turn. Only then may it zero-pad
                        # the unused end of its final fixed-size 20 ms packet.
                        playback_audio_queue.put({
                            "kind": "turn_end",
                            "tts_id": marker_tts_id,
                            "turn_id": marker_tts_id,
                            "generation": video_generation,
                            "meta": {
                                "tts_id": marker_tts_id,
                                "turn_id": marker_tts_id,
                                "audio_pts_samples": timeline_state["next_samples"],
                                "duration_samples": 0,
                                "sample_rate": 16000,
                                "character_id": text_item.get("character_id", "su_shi"),
                            },
                        })
                        print(
                            f"[turn_end_tts_enqueued] turn={marker_tts_id} "
                            f"samples={timeline_state['next_samples']}",
                            flush=True,
                        )
                    elif marker_tts_id == tts_id.value:
                        # An empty/failed response has no talking tail to
                        # transition from, so let ordinary idle continue.
                        tts_streaming_event.clear()
                        if tts_streaming_id.value == marker_tts_id:
                            tts_streaming_id.value = -1
                    work_lock.release()
                    continue

                if isinstance(text_item, dict):
                    sentence = text_item["sentence"]
                    _tts_id = text_item["tts_id"]
                    response_audios_path = text_item["response_audios_path"]
                    sentence_id = text_item["sentence_id"]
                    current_timestamp = text_item["timestamp"]
                    character_id = text_item.get("character_id", "su_shi")
                    request_started_monotonic = text_item.get("request_started_monotonic")
                else:
                    sentence, _tts_id, response_audios_path, sentence_id, current_timestamp = text_item
                    character_id = "su_shi"
                    request_started_monotonic = None
                voice_audio, voice_text = get_character_voice_config(character_id)
                try:
                    select_tts_voice(voice_audio, voice_text, character_id)
                except Exception as voice_exc:
                    print(f"TTS voice selection failed: {voice_exc}", flush=True)
                    work_lock.release()
                    continue
                tts_streaming_id.value = _tts_id
                # Keep idle filler alive while the first TTS packet is being
                # prepared.  This event now means real speech audio has been
                # queued recently, not merely that a TTS job exists.
                
                tts_start_time = time.time()
                sr = 44100  # Fish Speech S2 codec 默认采样率
                first_chunk = True
                chunk_index = 1
                tts_interrupted = False

                def _enqueue_segment(audio_path, audio_data, chunk_idx):
                    segment_id = f"{_tts_id}:{current_timestamp}:{sentence_id}:{chunk_idx}"
                    if timeline_state["turn_id"] != _tts_id:
                        timeline_state["turn_id"] = _tts_id
                        timeline_state["next_samples"] = 0
                    segment_start_samples = timeline_state["next_samples"]
                    segment_samples = int(len(audio_data))
                    timeline_state["next_samples"] += segment_samples
                    audio_queue.put({
                        "tts_id": _tts_id,
                        "turn_id": _tts_id,
                        "segment_id": segment_id,
                        "sentence_id": sentence_id,
                        "chunk_index": chunk_idx,
                        "audio": audio_path,
                        "subtitle": sentence,
                        "audio_origin": audio_data,
                        "timestamp": current_timestamp,
                        "audio_pts_samples": segment_start_samples,
                        "duration_samples": segment_samples,
                        "character_id": character_id,
                        "request_started_monotonic": request_started_monotonic,
                    })
                    # Decouple browser audio from video inference.  The WAV is
                    # the exact post-processed production audio written above;
                    # its PTS advances only by playable sample duration.
                    with open(audio_path, 'rb') as audio_file:
                        playback_payload = audio_file.read()
                    playback_audio_queue.put({
                        "tts_id": _tts_id,
                        "generation": video_generation,
                        "meta": {
                            "tts_id": _tts_id,
                            "turn_id": _tts_id,
                            "segment_id": segment_id,
                            "sentence_id": sentence_id,
                            "chunk_index": chunk_idx,
                            "audio_pts_samples": segment_start_samples,
                            "duration_samples": segment_samples,
                                "sample_rate": 16000,
                                "character_id": character_id,
                                "request_started_monotonic": request_started_monotonic,
                            },
                        "payload": playback_payload,
                    })
                
                try:
                    reset_xtts_first_sentence_flag()
                    
                    min_video_audio_sec = float(os.environ.get("VCF_MIN_VIDEO_AUDIO_SEC", "0.45"))
                    min_video_audio_samples = max(int(16000 * min_video_audio_sec), int(16000 * 0.20))
                    chunk_fade_out_sec = float(os.environ.get("VCF_TTS_CHUNK_FADE_OUT_SEC", "0.0"))
                    sentence_start_fade_in_sec = float(os.environ.get("VCF_TTS_SENTENCE_START_FADE_IN_SEC", "0.0"))
                    sentence_tail_fade_out_sec = float(os.environ.get("VCF_TTS_SENTENCE_TAIL_FADE_OUT_SEC", "0.0"))
                    codec_tail_silence_enabled = os.environ.get(
                        "FISH_S2_CODEC_TAIL_SILENCE", "1"
                    ).lower() in {"1", "true", "yes", "on"}
                    first_video_audio_sec = float(os.environ.get("VCF_FIRST_VIDEO_AUDIO_SEC", "0.20"))
                    first_video_audio_samples = max(1, int(16000 * first_video_audio_sec))
                    # A zero fade duration must disable tail reservation completely.
                    # Keeping one forced zero sample creates a standalone 62-byte WAV
                    # that has no role in codec flushing or turn-end detection.
                    sentence_tail_reserve_samples = max(0, int(16000 * sentence_tail_fade_out_sec))
                    tts_debug_chunks_enabled = os.environ.get("VCF_TTS_DEBUG_CHUNKS", "0").lower() in {"1", "true", "yes", "on"}
                    continuous_record_enabled = os.environ.get(
                        "VCF_RECORD_BACKEND_CONTINUOUS_AUDIO", "0"
                    ).lower() in {"1", "true", "yes", "on"}
                    continuous_base = os.path.join(
                        response_audios_path,
                        f"backend_continuous_tts{_tts_id}_{current_timestamp}"
                    )
                    continuous_raw_path = continuous_base + ".f32"
                    continuous_wav_path = continuous_base + ".wav"
                    if continuous_record_enabled and sentence_id == 1:
                        for old_path in (continuous_raw_path, continuous_wav_path):
                            try:
                                if os.path.exists(old_path):
                                    os.remove(old_path)
                            except Exception as cleanup_exc:
                                print(f"[backend-audio-record] cleanup failed: {cleanup_exc}")
                    pending_audio_parts = []
                    pending_audio_samples = 0
                    sentence_tail_reserve = np.empty(0, dtype=np.float32)
                    sentence_audio_samples = 0

                    def _append_continuous_record(audio_data):
                        if not continuous_record_enabled:
                            return
                        try:
                            os.makedirs(response_audios_path, exist_ok=True)
                            record_audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
                            if len(record_audio) == 0:
                                return
                            with open(continuous_raw_path, "ab") as raw_fp:
                                raw_fp.write(record_audio.tobytes())
                            full_audio = np.fromfile(continuous_raw_path, dtype=np.float32)
                            wavfile.write(continuous_wav_path, 16000, full_audio)
                            print(
                                f"[backend-audio-record] {continuous_wav_path} "
                                f"duration={len(full_audio)/16000:.3f}s"
                            )
                        except Exception as record_exc:
                            print(f"[backend-audio-record] failed: {record_exc}")


                    def _write_tts_debug_chunk(stage, fish_chunk_idx, audio_data, sample_rate=16000):
                        if not tts_debug_chunks_enabled:
                            return
                        try:
                            debug_dir = os.path.join(
                                response_audios_path,
                                "debug_tts_chunks",
                                f"tts{_tts_id}_sent{sentence_id:03d}",
                            )
                            os.makedirs(debug_dir, exist_ok=True)
                            debug_audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
                            if len(debug_audio) == 0:
                                return
                            debug_path = os.path.join(
                                debug_dir,
                                f"fish{fish_chunk_idx:04d}_{stage}.wav",
                            )
                            wavfile.write(debug_path, sample_rate, debug_audio)
                        except Exception as debug_exc:
                            print(f"[tts-debug] failed to write chunk: {debug_exc}")

                    def _flush_pending_segment(force_last=False):
                        nonlocal chunk_index, pending_audio_parts, pending_audio_samples
                        if not pending_audio_parts:
                            return
                        merged_audio = np.concatenate(pending_audio_parts).astype(np.float32, copy=False)

                        pending_audio_parts = []
                        pending_audio_samples = 0

                        chunk_audio_path = os.path.join(response_audios_path, f"{sentence_id}_{chunk_index}.wav")
                        os.makedirs(os.path.dirname(chunk_audio_path), exist_ok=True)
                        wavfile.write(chunk_audio_path, 16000, merged_audio)
                        _append_continuous_record(merged_audio)
                        # Stop creating new idle Wav2Lip work before the real
                        # segment enters the shared FIFO.  The existing idle
                        # tail is intentionally retained and played out by the
                        # browser; only *new* idle requests are suppressed.
                        tts_streaming_event.set()
                        _enqueue_segment(chunk_audio_path, merged_audio, chunk_index)
                        if (sentence_id == 1 and chunk_index == 1 and
                                request_started_monotonic is not None):
                            print(
                                f"[turn_latency] turn={_tts_id} stage=tts_audio_enqueued "
                                f"elapsed_ms={(time.monotonic() - request_started_monotonic) * 1000.0:.1f} "
                                f"tts_ms={(time.time() - tts_start_time) * 1000.0:.1f}",
                                flush=True,
                            )
                        print(
                            f'[tts->video] segment={sentence_id}_{chunk_index} '
                            f'duration={len(merged_audio)/16000:.3f}s'
                        )
                        chunk_index += 1

                    def _append_pending_audio(audio_data, allow_flush=True):
                        nonlocal pending_audio_samples
                        part = np.asarray(audio_data, dtype=np.float32).reshape(-1)
                        if len(part) == 0:
                            return
                        pending_audio_parts.append(part)
                        pending_audio_samples += len(part)
                        ready_samples = first_video_audio_samples if chunk_index == 1 else min_video_audio_samples
                        if allow_flush and pending_audio_samples >= ready_samples:
                            _flush_pending_segment(force_last=False)

                    def _push_sentence_audio(audio_data):
                        """Emit audio older than the rolling sentence-tail reserve."""
                        nonlocal sentence_tail_reserve, sentence_audio_samples
                        chunk = np.asarray(audio_data, dtype=np.float32).reshape(-1)
                        if len(chunk) == 0:
                            return
                        sentence_audio_samples += len(chunk)
                        if len(sentence_tail_reserve) == 0:
                            combined = chunk
                        else:
                            combined = np.concatenate((sentence_tail_reserve, chunk))
                        if len(combined) <= sentence_tail_reserve_samples:
                            sentence_tail_reserve = combined.copy()
                            return
                        safe_count = len(combined) - sentence_tail_reserve_samples
                        safe_audio = combined[:safe_count]
                        sentence_tail_reserve = combined[safe_count:].copy()
                        _append_pending_audio(safe_audio)

                    def _finish_sentence_audio(debug_chunk_idx, retry_stage=False):
                        """Fade and emit the retained sentence tail as one segment."""
                        nonlocal sentence_tail_reserve
                        if len(sentence_tail_reserve) == 0:
                            _flush_pending_segment(force_last=True)
                            return
                        tail_audio = sentence_tail_reserve.astype(np.float32, copy=True)
                        # Restore the verified pre-codec-tail behaviour: fade
                        # the final 300 ms, or at most the latter two thirds of
                        # a short sentence.  The tail is emitted only once,
                        # never as a small follow-up packet.
                        fade_out_len = min(
                            sentence_tail_reserve_samples,
                            len(tail_audio),
                            max(1, int(sentence_audio_samples * 2 / 3)),
                        )
                        if fade_out_len > 0:
                            fade_out_env = np.linspace(1.0, 0.0, fade_out_len, dtype=np.float32)
                            tail_audio[-fade_out_len:] *= fade_out_env
                            tail_audio[-min(8, len(tail_audio)):] = 0.0
                        stage = "retry_tail_post" if retry_stage else "tail_post"
                        _write_tts_debug_chunk(stage, debug_chunk_idx, tail_audio, 16000)
                        _append_pending_audio(tail_audio, allow_flush=False)
                        sentence_tail_reserve = np.empty(0, dtype=np.float32)
                        _flush_pending_segment(force_last=True)

                    fish_chunk_index = 0
                    for gen_sr, audio_chunk in unified_stream_tts(sentence):
                        fish_chunk_index += 1
                        if first_chunk:
                            first_chunk_time = time.time() - tts_start_time
                            print(f'---------------------{TTS_ENGINE.upper()}首包延迟: {first_chunk_time:.2f}秒 --------------------')
                            first_chunk = False
                        
                        # ── 重采样 44100 → 16000 ──
                        audio_chunk = resample_audio_16k(audio_chunk, gen_sr)
                        sr = 16000
                        audio_chunk = soft_de_ess_audio(audio_chunk, sr)
                        audio_chunk = apply_tts_speed(audio_chunk, TTS_SPEED)
                        _write_tts_debug_chunk("pre", fish_chunk_index, audio_chunk, sr)

                        # Protect only the true beginning of the sentence. Ordinary
                        # Fish boundaries are left untouched.
                        if fish_chunk_index == 1 and sentence_start_fade_in_sec > 0:
                            start_fade_len = min(int(sentence_start_fade_in_sec * sr), len(audio_chunk) // 4)
                            if start_fade_len > 0:
                                start_env = np.linspace(0, 1, start_fade_len, dtype=np.float32)
                                audio_chunk[:start_fade_len] = audio_chunk[:start_fade_len] * start_env
                        _write_tts_debug_chunk("post", fish_chunk_index, audio_chunk, sr)

                        if tts_id.value != _tts_id:
                            print("TTS中途中断")
                            tts_interrupted = True
                            tts_streaming_event.clear()
                            if tts_streaming_id.value == _tts_id:
                                tts_streaming_id.value = -1
                            break
                        
                        if fish_chunk_index == 1:
                            # Do not reserve the first Fish chunk: its full ~0.55 s
                            # duration is the playback runway while Fish produces the
                            # next chunk. Tail reservation starts with chunk two.
                            sentence_audio_samples += len(audio_chunk)
                            _append_pending_audio(audio_chunk)
                        else:
                            _push_sentence_audio(audio_chunk)

                    if not tts_interrupted:
                        _finish_sentence_audio(fish_chunk_index)


                except Exception as e:
                    print(f"TTS生成失败: {e}")
                    retry_interrupted = False
                    try:
                        print("重试TTS生成...")
                        reset_xtts_first_sentence_flag()
                        pending_audio_parts = []
                        pending_audio_samples = 0
                        sentence_tail_reserve = np.empty(0, dtype=np.float32)
                        sentence_audio_samples = 0
                        retry_chunk_idx = 1
                        for gen_sr, audio_chunk in unified_stream_tts(sentence):
                            if tts_id.value != _tts_id:
                                print("TTS重试中途中断")
                                retry_interrupted = True
                                tts_streaming_event.clear()
                                if tts_streaming_id.value == _tts_id:
                                    tts_streaming_id.value = -1
                                break

                            # ── 重采样 ──
                            audio_chunk = resample_audio_16k(audio_chunk, gen_sr)
                            audio_chunk = soft_de_ess_audio(audio_chunk, 16000)
                            audio_chunk = apply_tts_speed(audio_chunk, TTS_SPEED)
                            _write_tts_debug_chunk("retry_pre", retry_chunk_idx, audio_chunk, 16000)
                            # Retry path follows the same sentence-start-only fade.
                            if retry_chunk_idx == 1 and sentence_start_fade_in_sec > 0:
                                sr_retry = 16000
                                start_fade_len = min(int(sentence_start_fade_in_sec * sr_retry), len(audio_chunk) // 4)
                                if start_fade_len > 0:
                                    start_env = np.linspace(0, 1, start_fade_len, dtype=np.float32)
                                    audio_chunk[:start_fade_len] = audio_chunk[:start_fade_len] * start_env
                            _write_tts_debug_chunk("retry_post", retry_chunk_idx, audio_chunk, 16000)
                            if retry_chunk_idx == 1:
                                sentence_audio_samples += len(audio_chunk)
                                _append_pending_audio(audio_chunk)
                            else:
                                _push_sentence_audio(audio_chunk)
                            retry_chunk_idx += 1

                        if not retry_interrupted:
                            _finish_sentence_audio(retry_chunk_idx - 1, retry_stage=True)

                    except Exception as retry_e:
                        print(f"TTS重试失败: {retry_e}")
                        work_lock.release()
                        continue

                tts_time = time.time() - tts_start_time
                print(f'---------------------{TTS_ENGINE.upper()}耗时: {tts_time:.1f}s | {chunk_index-1} chunks')
                print(f'---------------------文本: {sentence}')
                work_lock.release()
            else:
                # End-of-turn is explicit (the marker above).  Keeping the
                # event set avoids the former 2.5-second timeout hole between
                # final speech and the first silent Wav2Lip task.
                time.sleep(0.01)

        tts_streaming_event.clear()
        tts_streaming_id.value = -1


    uvicorn.run(app=app, host="0.0.0.0", port=port, access_log=False)

# ── WAV 音频诊断功能（从 test_fish2.py 集成） ──────────────────

def diagnose_wav(wav_path: str, prev_wav: str = None, next_wav: str = None):
    """
    诊断 WAV 文件的音频质量问题，重点检测擦音问题和拼接处跳变。
    
    分析内容：
    1. 基本信息（采样率、时长、通道数）
    2. DC 偏移检测
    3. 峰值分析（检测削波/失真）
    4. 波形跳变检测（相邻样本差分）
    5. 高频能量分析（擦音特征）
    6. 末尾截断检测
    7. 与相邻 chunk 的拼接处分析（如果提供了 prev_wav/next_wav）
    """
    print(f"\n{'=' * 60}")
    print(f"  WAV 音频诊断: {os.path.basename(wav_path)}")
    print(f"{'=' * 60}")

    if not os.path.exists(wav_path):
        print(f"  文件不存在: {wav_path}")
        return

    sr, data = wavfile.read(wav_path)

    # 转换为 float32 归一化到 [-1, 1]
    if data.dtype == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        audio = data.astype(np.float32) / 2147483648.0
    else:
        audio = data.astype(np.float32)

    if len(audio.shape) > 1:
        audio = audio[:, 0]

    n = len(audio)
    duration = n / sr

    print(f"  采样率: {sr} Hz, 时长: {duration:.3f}s ({duration*1000:.1f}ms)")

    # ── 1. DC 偏移 ──
    dc_offset = np.mean(audio)
    print(f"  DC 偏移: {dc_offset:.6f} ({dc_offset*100:.3f}%)",
          "  ⚠️" if abs(dc_offset) > 0.01 else "  ✓")

    # ── 2. 峰值分析 ──
    peak = np.max(np.abs(audio))
    print(f"  峰值: {peak*100:.2f}%",
          "  🔴 削波!" if peak >= 0.99 else ("  ⚠️ 偏高" if peak >= 0.95 else "  ✓"))

    clip_samples = np.sum(np.abs(audio) >= 0.99)
    if clip_samples > 0:
        print(f"  削波样本: {clip_samples} ({clip_samples/n*100:.3f}%)")

    # ── 3. 波形跳变检测 ──
    diff = np.abs(np.diff(audio))
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    std_diff = np.std(diff)
    jump_threshold = mean_diff + 5 * std_diff
    abnormal_jumps = np.sum(diff > jump_threshold)

    print(f"  波形跳变: 最大={max_diff*100:.3f}%, 平均={mean_diff:.6f}, 异常跳变数={abnormal_jumps}",
          "  ⚠️" if abnormal_jumps > 10 else "  ✓")

    if abnormal_jumps > 0:
        severe_jumps = np.where(diff > jump_threshold)[0]
        for i, idx in enumerate(severe_jumps[:3]):
            print(f"    跳变 [{i+1}] @{idx/sr*1000:.1f}ms: {diff[idx]:.4f}")

    # ── 4. 频谱分析（擦音特征） ──
    n_fft = min(2048, n)
    spectrum = np.abs(rfft(audio[:n - n % n_fft], n=n_fft))
    freqs = rfftfreq(n_fft, 1/sr)

    low_energy = np.sum(spectrum[(freqs >= 100) & (freqs < 1000)]**2)
    mid_energy = np.sum(spectrum[(freqs >= 1000) & (freqs < 3000)]**2)
    high_energy = np.sum(spectrum[(freqs >= 3000) & (freqs < 8000)]**2)
    very_high_energy = np.sum(spectrum[(freqs >= 8000)]**2)
    total_energy = low_energy + mid_energy + high_energy + very_high_energy

    if total_energy > 0:
        fricative_ratio = (high_energy + very_high_energy) / total_energy
        print(f"  频谱能量: 低:{low_energy/total_energy*100:.0f}% 中:{mid_energy/total_energy*100:.0f}% "
              f"高:{high_energy/total_energy*100:.0f}% 极高:{very_high_energy/total_energy*100:.0f}%",
              "  🔴 擦音!" if fricative_ratio > 0.5 else ("  ⚠️ 偏高" if fricative_ratio > 0.3 else "  ✓"))

    # ── 5. 末尾截断检测 ──
    tail_check = min(int(0.03 * sr), n)
    tail_samples = audio[-tail_check:]
    tail_mean = np.mean(np.abs(tail_samples))
    tail_peak = np.max(np.abs(tail_samples))
    
    print(f"  末尾(30ms): 均值={tail_mean:.6f}, 峰值={tail_peak:.6f}",
          "  ✓ 已淡出" if tail_mean < 0.001 and tail_peak < 0.01 else
          "  🔴 截断!" if tail_mean > 0.05 else "  ⚠️ 有残留")

    # ── 6. 拼接处分析 ──
    if prev_wav and os.path.exists(prev_wav):
        _, prev_data = wavfile.read(prev_wav)
        if prev_data.dtype == np.int16:
            prev_audio = prev_data.astype(np.float32) / 32768.0
        else:
            prev_audio = prev_data.astype(np.float32)
        if len(prev_audio.shape) > 1:
            prev_audio = prev_audio[:, 0]
        if len(prev_audio) > 0:
            jump_at_join = abs(audio[0] - prev_audio[-1])
            print(f"  与前个拼接: 跳变={jump_at_join*100:.1f}%",
                  "  🔴 跳变!" if jump_at_join > 0.1 else ("  ⚠️" if jump_at_join > 0.01 else "  ✓"))

    if next_wav and os.path.exists(next_wav):
        _, next_data = wavfile.read(next_wav)
        if next_data.dtype == np.int16:
            next_audio = next_data.astype(np.float32) / 32768.0
        else:
            next_audio = next_data.astype(np.float32)
        if len(next_audio.shape) > 1:
            next_audio = next_audio[:, 0]
        if len(next_audio) > 0:
            jump_at_join = abs(next_audio[0] - audio[-1])
            print(f"  与后个拼接: 跳变={jump_at_join*100:.1f}%",
                  "  🔴 跳变!" if jump_at_join > 0.1 else ("  ⚠️" if jump_at_join > 0.01 else "  ✓"))

    # ── 总结 ──
    issues = []
    if abs(dc_offset) > 0.01: issues.append("DC偏移")
    if peak >= 0.99: issues.append("削波")
    if abnormal_jumps > 10: issues.append(f"异常跳变({abnormal_jumps}处)")
    if total_energy > 0 and (high_energy + very_high_energy) / total_energy > 0.5:
        issues.append("擦音")
    if tail_mean > 0.05: issues.append("末尾截断")
    print(f"  {'='*56}")
    print(f"  {'发现问题: ' + ', '.join(issues) if issues else '未发现明显问题'}")
    print()


def diagnose_wav_auto(wav_dir: str, chunk_idx: int = None, sentence_idx: int = None):
    """自动诊断目录下的一系列 chunk 文件"""
    pattern = os.path.join(wav_dir, "*.wav")
    chunks = sorted(glob.glob(pattern))
    
    if not chunks:
        print(f"在 {wav_dir} 中未找到 WAV 文件")
        return
    
    print(f"找到 {len(chunks)} 个 WAV 文件")
    for i, chunk_path in enumerate(chunks):
        basename = os.path.basename(chunk_path)
        if sentence_idx is not None and not basename.startswith(f"s{sentence_idx:02d}"):
            continue
        if chunk_idx is not None and f"_{chunk_idx}." not in basename and f"_{chunk_idx:03d}" not in basename:
            continue
        prev_wav = chunks[i-1] if i > 0 else None
        next_wav = chunks[i+1] if i < len(chunks)-1 else None
        diagnose_wav(chunk_path, prev_wav, next_wav)


def signal_handler(sig, frame):
    print('Ctrl+C detected, exiting...')
    sys.exit(0)
signal.signal(signal.SIGINT, signal_handler)


if __name__ == "__main__":
    # Bounded queues provide backpressure when inference or a browser stalls;
    # otherwise JPEG frames and audio chunks can grow without limit.
    # Video ingress must not block direct TTS audio delivery. It is paced later
    # by the bounded Wav2Lip data/result working set.
    audio_queue = Queue()
    playback_audio_queue = Queue()
    data_queue = Queue(maxsize=max(1, int(os.environ.get("VCF_VIDEO_DATA_QUEUE_SEGMENTS", "4"))))
    result_queue = Queue(maxsize=max(48, int(os.environ.get("VCF_VIDEO_RESULT_QUEUE_FRAMES", "96"))))
    text_queue = Queue()  # 文本队列不设上限，避免 TTS 短时落后时静默丢字
    
    tts_id = Value("i", 0)
    # Owner of the local TTS streaming Event in the video process.  This lets
    # the idle producer distinguish a live reply from a cancelled Fish call
    # that is still returning its final iterator chunk.
    tts_streaming_id = Value("i", -1)
    audio_flag = Value('i', 1)
    audio_generation = Value('i', 0)
    global_timestamp = Value('i', 0)
    
    # asr_online = ASROnlineBase()
    # punc_online = PuncOnlineBase()
    # bart_online = BartOnlineBase()
    # tts_online = TTSSambertOnlineBase()
    
    MAX_TOKENS = 100
    token_lengths = Array('i', MAX_TOKENS)  # 共享数组
    token_lengths[0] = 0
    token_lengths[1] = 0
    # Server-side idle frames not yet sent to the browser. Combined with
    # token_lengths[1] this bounds the complete static-video lead.
    idle_reserved_frames = Value('i', 0)
    idle_sent_unreported_frames = Value('i', 0)
    idle_frame_lock = Lock()

    try:
        process = Process(
            target=inference, 
            # target=main, 
            args=(
                data_queue, 
                result_queue
            )
        )
        process.start()

        process_uvi2 = Process(
            target=second_uvicorn, 
            args=(
                port + 1, 
                audio_queue, 
                data_queue, 
                result_queue,
                text_queue, 
                playback_audio_queue,
                tts_id,
                tts_streaming_id,
                audio_flag,
                audio_generation,
                token_lengths,
                global_timestamp,
                idle_reserved_frames,
                idle_sent_unreported_frames,
                idle_frame_lock
            )
        )
        process_uvi2.start()

        print("主进程预热 ASR...")
        try:
            from asr_tts2 import warmup_asr
            warmup_asr(os.path.join(base_dir, "reference", "zhongli_reference.wav"))
        except Exception as e:
            print(f"ASR 预热失败（首次识别时会再加载）: {e}")

        print("主进程预热生产提示词管线...")
        try:
            ssllm2.warmup_prompt_pipeline()
        except Exception as e:
            print(f"提示词管线预热失败（首次请求时会再加载）: {e}")

        llm_prefix_warmup_enabled = os.environ.get(
            "LLM_PREFIX_WARMUP", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if llm_prefix_warmup_enabled:
            print("主进程预热三个人物的 LLM 固定前缀...")
            try:
                warmup_characters = []
                for character_id in ("su_shi", "li_bai", "li_qingzhao"):
                    profile = character_registry.get(character_id)
                    warmup_characters.append(
                        {
                            "character_id": profile.character_id,
                            "system_prompt": profile.system_prompt(),
                            "opening_message": "" if profile.legacy_runtime else profile.greeting,
                            "style_examples": profile.style_examples(),
                        }
                    )
                asyncio.run(ssllm2.warmup_character_prefixes(warmup_characters))
            except Exception as e:
                print(f"人物 LLM 前缀预热失败（首次请求时会自然预热）: {e}")
        else:
            print("人物 LLM 前缀预热已关闭（LLM_PREFIX_WARMUP=0）")

        print("启动服务器...")
        uvicorn.run(app=app, host="0.0.0.0", port=port, access_log=False)
    finally:
        process.terminate()
        process.join()
        process_uvi2.terminate()
        process_uvi2.join()
    
