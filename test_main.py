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
#import re
import threading
import time
import glob
import subprocess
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
import queue
import asyncio
import cv2

# 在导入 asr_tts2 之前确保环境变量已设置
from asr_tts2 import asr, unified_stream_tts, warmup_tts_for_serve, prepare_tts_worker, resample_audio_16k, TTS_ENGINE, reset_xtts_first_sentence_flag, warmup_tts_inference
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
        return
    while not q.empty():
        try:
            q.get_nowait()
        except Exception:
            break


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
    try:
        profile = character_registry.select(data.token, data.character_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="character not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"character": profile.public()}


# 流式调用大模型得到结果
async def ask_llm_by_stream(query, history_messages, max_message_turns, _tts_id, text_queue, response_audios_path, req_timestamp, rag_user_id, rag_session_id, character: CharacterProfile):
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
    async for chunk in ssllm2.chat_with_stream(
        query,
        history_messages,
        max_message_turns,
        rag_context=rag_context,
        system_prompt=character.system_prompt(),
        opening_message="" if character.legacy_runtime else character.greeting,
    ):
        collected_messages.append(chunk)
        full_response_parts.append(chunk)
        
        # 每遇到标点符号，就构成一个小段落送入 TTS
        if chunk in split_list:
            sentence = "".join(collected_messages).strip()
            collected_messages.clear()
            if len(sentence) <= 1:
                continue
            print(f'[段落] 送入TTS ({len(sentence)}字): {sentence[:50]}... @ {datetime.now().strftime("%H:%M:%S.%f")[:-3]}')
            data = (sentence, _tts_id, response_audios_path, sentence_id, req_timestamp)
            text_queue.put(data)
            sentence_id += 1

    # LLM 流式结束：剩余文本作为最后一段送入 TTS
    remaining = "".join(collected_messages).strip()
    if remaining:
        print(f'[末段] 送入TTS ({len(remaining)}字): {remaining[:50]}... @ {datetime.now().strftime("%H:%M:%S.%f")[:-3]}')
        data = (remaining, _tts_id, response_audios_path, sentence_id, req_timestamp)
        text_queue.put(data)

    # This must be a separate marker, rather than inferred from a quiet
    # interval.  The TTS worker receives it after every paragraph belonging to
    # this response, so it can preserve the existing speech FIFO order.
    text_queue.put({
        "kind": "turn_end",
        "tts_id": _tts_id,
        "timestamp": req_timestamp,
    })
    full_answer = "".join(full_response_parts).strip()
    memory_candidate = None
    if full_answer:
        history_messages.extend([
            {"role": "user", "content": query},
            {"role": "assistant", "content": full_answer},
        ])
        del history_messages[:-max_message_turns * 2]
        # RAG's durable session state is written only after the actual vLLM
        # answer is complete, so it records what was really spoken.
        memory_candidate = await rag_client.record_turn(
            query, full_answer, rag_user_id, role_scope, character.character_id
        )
    print('大模型调用结束')
    return memory_candidate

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
    print('---------- audio accept ----------')
    global audio_flag, audio_generation, current_timestamp
    # A late disconnect from an older browser socket must not mark a newer
    # session as disconnected. Keep a monotonic generation for that purpose.
    with audio_generation.get_lock():
        audio_generation.value += 1
        session_generation = audio_generation.value
    audio_flag.value = 1
    drain_queue(audio_queue)
    drain_queue(data_queue)
    drain_queue(result_queue)
    drain_queue(text_queue)
    drain_queue(playback_audio_queue)
    # Old-turn idle requests are drained with the media queues above.  Their
    # reservation must be reset too, otherwise the next idle cycle believes
    # that invisible old frames still occupy its budget.
    with idle_frame_lock:
        idle_reserved_frames.value = 0
        idle_sent_unreported_frames.value = 0
    token_lengths[0] = 0
    token_lengths[1] = 0
    
    # 清空所有队列确保状态重置
    while not audio_queue.empty(): audio_queue.get()
    # print(token)
    await websocket.send_text(
        json.dumps({"sample_rate": 16000, "channel": 1, "character": character.public()})
    )

    history_messages = []
    max_message_turns = 5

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
        drain_queue(data_queue)
        drain_queue(result_queue)
        drain_queue(text_queue)
        drain_queue(playback_audio_queue)
        with idle_frame_lock:
            idle_reserved_frames.value = 0
            idle_sent_unreported_frames.value = 0
        token_lengths[0] = 0
        token_lengths[1] = 0
        print(f"[reply_cancel] reason={reason} tts_id={cancelled_tts_id} timestamp={request_timestamp}")
        return cancelled_tts_id, request_timestamp

    try:
        while True:
            # print("in while true")
            bytes_message = await websocket.receive_bytes()
            # Barge-in takes effect before ASR.  Previously the old reply kept
            # producing media for the full ASR duration and raced the new one.
            _tts_id, req_timestamp = cancel_active_reply("new_user_audio")
            yystart = time.time()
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
                memory_candidate = await ask_llm_by_stream(
                    bart_res, 
                    history_messages, 
                    max_message_turns, 
                    _tts_id, 
                    text_queue, 
                    response_audios_path, 
                    current_timestamp,
                    token,
                    token,
                    character,
                )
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
    # The server, rather than the browser, owns the presentation cadence.  A
    # Wav2Lip worker can render faster than real time; sending those JPEGs in a
    # burst makes the browser accumulate seconds of obsolete video.  Keep the
    # production cadence at the actual presentation frame rate.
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
        print("SKIP_BACKEND_WARMUP=1: skipping ASR/Ollama/TTS startup warmup before video server")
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
            llm_api_base = os.getenv("LLM_API_BASE", os.getenv("OLLAMA_API_BASE", "http://localhost:18081/v1"))
            llm_model = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "qwen2.5-7b-instruct"))
            start_time = time.time()
            resp = sync_requests.post(
                f"{llm_api_base}/chat/completions",
                json={
                    "model": llm_model,
                    "messages": [{"role": "user", "content": "预热"}],
                    "stream": False,
                    "keep_alive": "60m",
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
        except Exception as e:
            print(f"{TTS_ENGINE.upper()} TTS预热失败: {e}")
            print("TTS将在首次请求时延迟加载...")
        print("=" * 60)
    
    # A browser reconnect must never start a second Fish-S2 model load while
    # the first one is still loading.  One model already occupies most of the
    # GPU; concurrent loads cause OOM and also starve the video WebSocket.
    tts_init_lock = threading.Lock()

    app = FastAPI()
    idle_video_path = os.environ.get(
        "IDLE_VIDEO_PATH",
        os.path.join(base_dir, "wav2lip384x384", "reference videos", "4.mp4"),
    )
    idle_video_frames = load_idle_video_frames(idle_video_path, target_fps=30)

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

        try:
            while True:
                if (not audio_flag.value or
                        audio_generation.value != media_generation or
                        websocket.client_state != WebSocketState.CONNECTED):
                    break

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
    async def video_process(websocket: WebSocket, token: str):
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
        th = threading.Thread(target=put_data_thread, args=(stop_event, video_generation, tts_streaming_event, tts_streaming_id))
        th.start()
        th2 = threading.Thread(
            target=tts_thread,
            args=(stop_event, video_generation, tts_streaming_event, tts_streaming_id, tts_init_lock),
        )
        th2.start()

        # JPEG output is paced by this server's monotonic media clock.  The
        # browser is deliberately not part of this flow-control loop: browser
        # feedback can be delayed by image decode, rendering or a background
        # tab, and used to freeze the avatar after the initial frame reserve.
        # result_queue is the only bounded renderer reserve.
        last_sent_video_seq = -1
        prime_frames_remaining = min(
            video_transport_window_frames, video_send_prime_frames
        )
        frame_interval_sec = 1.0 / 25.0
        next_video_send_at = time.perf_counter()
        print(
            f"[video_transport_clock] fps=25 prime_frames={prime_frames_remaining} "
            "renderer_reserve=bounded_result_queue",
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
                # Send the first local runway immediately.  Every subsequent
                # JPEG is released by an absolute 25 fps deadline, rather
                # than a "sleep 40 ms after work" loop that accumulates jitter.
                if prime_frames_remaining <= 0:
                    now = time.perf_counter()
                    remaining = next_video_send_at - now
                    if remaining > 0:
                        await asyncio.sleep(min(remaining, 0.004))
                        continue

                if result_queue.empty():
                    # Do not busy-spin inside the async websocket handler.
                    await asyncio.sleep(0.002)
                    continue
                else:
                    start = time.time()
                    # 逐帧返回的方法
                    data = result_queue.get()
                    #_tts_id = data['tts_id']
                    segment_id = data.get('segment_id')
                    is_idle_frame = (
                        data.get('is_idle') is True or
                        (isinstance(segment_id, str) and segment_id.startswith('idle:'))
                    )
                    # Queue draining cannot revoke a Wav2Lip request that was
                    # already in flight.  Do not let such an old talking frame
                    # cross a newer reply boundary and block its presentation.
                    frame_tts_id = data.get('tts_id')
                    if (
                        not is_idle_frame and
                        isinstance(frame_tts_id, (int, np.integer)) and
                        frame_tts_id < tts_id.value
                    ):
                        print(
                            f"[stale_video_drop] frame_tts_id={frame_tts_id} "
                            f"active_tts_id={tts_id.value} segment={segment_id}"
                        )
                        continue
                    img = data['img']
                    meta = {
                        'tts_id': data.get('tts_id'),
                        'turn_id': data.get('turn_id', data.get('tts_id')),
                        'segment_id': segment_id,
                        'sentence_id': data.get('sentence_id'),
                        'chunk_index': data.get('chunk_index'),
                        'frame_index': data.get('frame_index'),
                        # Preserve the direct-TTS sample clock on JPEG packets
                        # too. The browser uses PTS=0 + frame 7 only to learn
                        # its future-turn preroll; presentation remains on the
                        # existing audio timeline.
                        'audio_pts_samples': data.get('audio_pts_samples'),
                        'video_pts_samples': data.get('video_pts_samples'),
                        'sample_rate': data.get('sample_rate', 16000),
                        'is_first_frame': data.get('is_first_frame', False),
                        'is_idle': data.get('is_idle', False),
                    }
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
                    if not was_priming:
                        next_video_send_at += frame_interval_sec
                        # A rare blocking socket send must not cause an
                        # unbounded catch-up burst.  Resume from "now" after
                        # a large outage; normal sub-frame jitter still keeps
                        # the original absolute deadline.
                        if next_video_send_at < time.perf_counter() - 0.20:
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
                drain_queue(data_queue)
                drain_queue(result_queue)
                drain_queue(text_queue)
                print('queue cleared after audio session ended')
            else:
                print('video session stopped without clearing active queues')

    def put_data_thread(stop_event, video_generation, tts_streaming_event, tts_streaming_id):
        # 创建静音音频
        sample_rate = 16000
        # Idle frames must remain continuous with the next talking frames, but
        # they must not build a seconds-long lead that has to be dropped at a
        # speech boundary.  This is only the request granularity; the cached
        # source video itself still keeps its complete ping-pong sequence.
        # A small idle unit is essential here.  It lets a speech request wait
        # behind at most 160 ms of in-flight silence, rather than behind a
        # whole 320 ms batch, while the source-video frames remain contiguous.
        duration_seconds = max(0.08, float(os.environ.get('VCF_IDLE_AUDIO_SEC', '0.16')))
        num_samples = int(sample_rate * duration_seconds)
        empty_audio = np.zeros((num_samples, 1), dtype=np.float32)

        # One idle request creates duration_seconds * 25 frames.  Its producer
        # clock must match consumption: a 4-frame / 160ms unit is scheduled
        # every 160ms, independent of delayed browser queue reports.
        idle_production_interval = max(
            duration_seconds,
            float(os.environ.get('VCF_IDLE_PRODUCTION_INTERVAL_SEC', str(duration_seconds))),
        )
        # 560 ms at 25 FPS is an accounting hard cap, not the normal display
        # lead. It fits the 8-frame playout target, one next 4-frame unit and
        # two report-race frames; normal playback remains around 4-8 frames.
        # No already-generated static frame is deleted.
        idle_total_lead_frames = max(
            4, int(os.environ.get('VCF_IDLE_TOTAL_LEAD_FRAMES', '14'))
        )
        # Browser reports are only a hard-cap safeguard. Keep two frames of
        # transport/report race margin inside the ten-frame static budget.
        idle_telemetry_safety_frames = max(
            0, int(os.environ.get('VCF_IDLE_TELEMETRY_SAFETY_FRAMES', '2'))
        )
        idle_expected_frames = max(1, int(round(duration_seconds * 25.0)))
        idle_result_high_water = max(
            1, int(os.environ.get('VCF_IDLE_RESULT_HIGH_WATER_FRAMES', '1'))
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
            f"lead_cap={idle_total_lead_frames} safety={idle_telemetry_safety_frames} "
            f"result_high={idle_result_high_water}",
            flush=True,
        )

        # A terminal marker is inserted into audio_queue by tts_thread only
        # after every real segment of a response.  Holding it here preserves
        # the shared Wav2Lip source-frame cursor: the transition idle task is
        # queued behind the final talking task, never pre-rendered elsewhere.
        pending_turn_end = None
        idle_frame_index = 0
        
        while not stop_event.is_set():
            # 检查音频连接状态
            if not audio_flag.value or audio_generation.value != video_generation:
                print('put_data_thread killed by audio_flag')
                break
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
                    pending_turn_end = None
                    continue
                else:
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
                        pending_turn_end = item
                        print(
                            f"[turn_end_seen] turn={item.get('tts_id')} "
                            f"waiting_for_data_q={data_queue.qsize()}",
                            flush=True,
                        )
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
                    else:
                        _tts_id, audio, subtitle, raudio, sentence_id, item_timestamp = item
                        turn_id = _tts_id
                        segment_id = f"{turn_id}:{sentence_id}"
                        chunk_index = sentence_id
                        audio_pts_samples = None
                        duration_samples = None
                    if _tts_id < tts_id.value or item_timestamp < global_timestamp.value:
                        print(f'tts_id {_tts_id} expired')
                        print(f"丢弃过期音频 (时间戳 {item_timestamp} < {global_timestamp.value})")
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
                    # A Wav2Lip unit that is still rendering/awaiting send
                    # cannot overlap the next unit.  Once the unit has been
                    # sent, its fixed 25-FPS server clock governs the next
                    # submission; no client-side queue measurement is read.
                    idle_unsent_frames == 0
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
                    if (current_time >= idle_next_due_time and
                            result_queue.qsize() < idle_result_high_water):
                        # ?????????? /home/houkunchi/project/vcf ???
                        # ????? Wav2Lip??????? is_idle/base_frame_index ???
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
                        }
                        print(
                            f"[idle_request] segment={segment_id} clip={duration_seconds:.3f}s "
                            f"frames={idle_expected_frames} clock_interval={idle_production_interval:.3f}s "
                            f"clock_lag_ms={max(0.0, current_time - idle_next_due_time) * 1000:.1f} "
                            f"server_pending={idle_unsent_frames} "
                            f"server_target={idle_total_lead_frames} "
                            f"result_q={result_queue.qsize()}",
                            flush=True,
                        )
                        with idle_frame_lock:
                            idle_reserved_frames.value += idle_expected_frames
                        data_queue.put(data)

                        idle_next_due_time = max(
                            idle_next_due_time + idle_production_interval,
                            current_time + idle_production_interval,
                        )
                        # final = max(final - 1, 0)
                # 避免CPU忙等
                time.sleep(0.01)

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
    
    def tts_thread(stop_event, video_generation, tts_streaming_event, tts_streaming_id, init_lock):
        MIN_LIPSYNC_AUDIO = 0.15  # 最小时长阈值（秒）
        MIN_LIPSYNC_SAMPLES = int(16000 * MIN_LIPSYNC_AUDIO)
        
        print("TTS???????...")
        tts_start_time = time.time()
        try:
            # This is process-global state in asr_tts2. Serialize it across
            # video reconnects so an old socket cannot race a new socket into
            # loading a second 20+ GB Fish model.
            with init_lock:
                custom_voice_path = os.path.join(base_dir, "reference", "zhongli_reference.wav")
                if os.path.exists(custom_voice_path):
                    warmup_tts_for_serve(custom_voice_path)
                else:
                    warmup_tts_for_serve()
            # Full compile warmup is not blocking this thread; otherwise
            # user text waits behind a long graph-building pass.
            warmup_time = time.time() - tts_start_time
            print(f"{TTS_ENGINE.upper()} TTS????????: {warmup_time:.2f}?")
        except Exception as e:
            print(f"{TTS_ENGINE.upper()} TTS?????: {e}")

        timeline_turn_id = None
        timeline_next_samples = 0

        while not stop_event.is_set():
            if not audio_flag.value or audio_generation.value != video_generation:
                print('tts_thread killed by audio_flag')
                break
            if not text_queue.empty():
                text_item = text_queue.get()
                if isinstance(text_item, dict) and text_item.get("kind") == "turn_end":
                    marker_tts_id = text_item.get("tts_id", -1)
                    marker_timestamp = text_item.get("timestamp", -1)
                    # Only pass through the terminal marker for media actually
                    # generated by this still-current response.  It is queued
                    # in audio_queue so it cannot overtake a real speech item.
                    if (marker_tts_id == tts_id.value and
                            timeline_turn_id == marker_tts_id and
                            timeline_next_samples > 0):
                        audio_queue.put({
                            "kind": "turn_end",
                            "tts_id": marker_tts_id,
                            "turn_id": marker_tts_id,
                            "timestamp": marker_timestamp,
                        })
                        print(
                            f"[turn_end_tts_enqueued] turn={marker_tts_id} "
                            f"samples={timeline_next_samples}",
                            flush=True,
                        )
                    elif marker_tts_id == tts_id.value:
                        # An empty/failed response has no talking tail to
                        # transition from, so let ordinary idle continue.
                        tts_streaming_event.clear()
                        if tts_streaming_id.value == marker_tts_id:
                            tts_streaming_id.value = -1
                    continue

                sentence, _tts_id, response_audios_path, sentence_id, current_timestamp = text_item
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
                    nonlocal timeline_turn_id, timeline_next_samples
                    segment_id = f"{_tts_id}:{current_timestamp}:{sentence_id}:{chunk_idx}"
                    if timeline_turn_id != _tts_id:
                        timeline_turn_id = _tts_id
                        timeline_next_samples = 0
                    segment_start_samples = timeline_next_samples
                    segment_samples = int(len(audio_data))
                    timeline_next_samples += segment_samples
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
                    sentence_tail_reserve_samples = max(1, int(16000 * sentence_tail_fade_out_sec))
                    tts_debug_chunks_enabled = os.environ.get("VCF_TTS_DEBUG_CHUNKS", "1").lower() in {"1", "true", "yes", "on"}
                    continuous_record_enabled = os.environ.get(
                        "VCF_RECORD_BACKEND_CONTINUOUS_AUDIO", "1"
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
                        continue

                tts_time = time.time() - tts_start_time
                print(f'---------------------{TTS_ENGINE.upper()}耗时: {tts_time:.1f}s | {chunk_index-1} chunks')
                print(f'---------------------文本: {sentence}')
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

        print("启动服务器...")
        uvicorn.run(app=app, host="0.0.0.0", port=port, access_log=False)
    finally:
        process.terminate()
        process.join()
        process_uvi2.terminate()
        process_uvi2.join()
    
