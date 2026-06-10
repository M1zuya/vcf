import sys
import os
import io
import traceback
#import logging
from datetime import datetime
import json
import random
#import re
import threading
import time

# 设置 TTS 引擎（如果未设置环境变量）
if 'TTS_ENGINE' not in os.environ:
    os.environ['TTS_ENGINE'] = 'fish-s2'  # 默认使用 Fish Speech S2 Pro
if 'TTS_DEVICE' not in os.environ:
    os.environ['TTS_DEVICE'] = 'cuda:5'

# 先设置环境变量，再导入依赖模块
from fastapi import FastAPI, WebSocket
import uvicorn
from torch.multiprocessing import Process, Queue, Value, set_start_method
from scipy.io import wavfile
import numpy as np
import signal
import base64
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosedError
from fastapi.middleware.cors import CORSMiddleware
from torch.multiprocessing import Value, Array
from pydantic import BaseModel
import queue
import asyncio

# 在导入 asr_tts2 之前确保环境变量已设置
from asr_tts2 import asr, unified_stream_tts, warmup_tts_for_serve, prepare_tts_worker, resample_audio_16k, TTS_ENGINE
import ssllm2  # 单独导入，避免 asyncio 导入问题
from inference_invoker import inference  # 导入推理函数

# 验证 TTS_ENGINE 值
print(f"TTS_ENGINE 设置为: {TTS_ENGINE}")

# 全局变量初始化
timestamp_lock = threading.Lock()
current_timestamp = 0
audio_flag = Value('i', 1)

def randName(n=5):
    return "".join(random.sample("zyxwvutsrqponmlkjihgfedcba", n))

base_dir = os.path.dirname(os.path.abspath(__file__))
save_path = os.path.join(base_dir, "web_files")

# 确保目录存在
os.makedirs(os.path.join(save_path, "audio"), exist_ok=True)
os.makedirs(os.path.join(save_path, "response", "audios"), exist_ok=True)

class LengthData(BaseModel):
    token: str
    length: int

set_start_method("spawn", force=True)

port = 14001  # 修改端口，避免与 14001 冲突
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]  # 新增这一行
)


# 流式调用大模型得到结果
async def ask_llm_by_stream(query, history_messages, max_message_turns, _tts_id, text_queue, response_audios_path, req_timestamp):
    split_list = ["。", "，", "？", "：", "；", ",", "?", ":", ";", "!", "！", "“", "”", "、", "\n"]
    collected_messages = []
    sentence_id = 1
    last_send_time = time.time()  # 添加超时计时器
    
    flag = 1
    
    async for chunk in ssllm2.chat_with_stream(query, history_messages, max_message_turns):
        
        # # 检查时间戳是否过期
        # with timestamp_lock:
        #     if req_timestamp < current_timestamp:
        #         print(f"LLM生成中断: 请求时间戳{req_timestamp}已过期 (当前{current_timestamp})")
        #         return
            
        # chunk 是一个完整的字符串片段，直接添加到收集列表
        collected_messages.append(chunk)
        
        # 检查当前收到的chunk是否是完整句子结束符（流式返回中标点通常单独返回）
        # 如果当前chunk是标点符号，则认为构成完整句子
        if chunk in split_list:
            sentence = "".join(collected_messages)
            collected_messages.clear()
            if flag:
                flag  = 0
                print(f'开始收到第一段句子:{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
            if len(sentence) == 1:
                continue
            data = (sentence, _tts_id, response_audios_path, sentence_id, current_timestamp)
            try:
                # 使用带超时的 put，如果队列满了等 0.1 秒，给 TTS 一点处理时间
                text_queue.put(data, timeout=0.1)
            except queue.Full:
                # 如果等了 0.1 秒还是满的，说明 TTS 真的卡住了，丢弃最旧的数据
                if not text_queue.empty():
                    text_queue.get()
                text_queue.put_nowait(data)
            
            # 减少日志频率，只在 DEBUG 模式下打印
            # print(f'加入tts队列：{data[0]}, 时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
            sentence_id += 1
            # 添加延迟，避免队列积压
            #time.sleep(0.1)

    print('大模型调用结束')

@app.post("/length")
async def update_length(data: LengthData):
    # 使用接收到的 JSON 数据
    token_lengths[0] = data.length
    # print(f"Updated queue length for token {data.token}: {data.length}")
    return {"status": "success"}

@app.websocket("/audio/{token}")
async def asr_process(websocket: WebSocket, token: str):
    await websocket.accept()
    print('---------- audio accept ----------')
    global audio_flag, current_timestamp
    audio_flag.value = 1
    
    # 清空所有队列确保状态重置
    while not audio_queue.empty(): audio_queue.get()
    while not data_queue.empty(): data_queue.get()
    while not result_queue.empty(): result_queue.get()
    while not text_queue.empty(): text_queue.get()

    # print(token)
    await websocket.send_text(
        json.dumps({"sample_rate": 16000, "channel": 1})
    )

    history_messages = []
    max_message_turns = 5

    try:
        while True:
            # print("in while true")
            bytes_message = await websocket.receive_bytes()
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
            print(f"音频处理时间: {yyend - yystart}")

            # ------------------------------------------------------------
            # 使用 pycorrector 会出现段错误
            # pycorrect_res, _ = pycorrector.correct(bart_res)
            # print("pycorrector 结果: ", pycorrect_res)
            # ------------------------------------------------------------

            # ------------------------------------------------------------
            # 不知道这段的作用
            # 更新全局时间戳
            with timestamp_lock:
                current_timestamp += 1
                req_timestamp = current_timestamp
                global_timestamp.value = current_timestamp  # 更新共享变量
                #print(f"新请求开始, 时间戳: {req_timestamp})
            
            # 重置 TTS 首句标记，准备新一轮对话
            from asr_tts2 import reset_xtts_first_sentence_flag
            reset_xtts_first_sentence_flag()

            while not audio_queue.empty():
                audio_queue.get()
            while not text_queue.empty():
                text_queue.get()
            # ------------------------------------------------------------

            # 判断是否是停止指令
            stop_list = ["闭嘴", "别说了", "吵", "停"]
            is_stop = False
            for stop_sentence in stop_list:
                if (stop_sentence in bart_res) \
                    and len(bart_res) < 13:
                    is_stop = True
                    break
            if is_stop:
                while not audio_queue.empty():
                    audio_queue.get()
                continue

            # 苏轼大模型生成回答
            try:
                #print(f"llm开始生成:{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
                tts_id.value = 1
                _tts_id = tts_id.value

                response_audios_path = os.path.join(save_path, "response", "audios", audio_name.split('.')[0])
                os.makedirs(response_audios_path, exist_ok=True)

                # 调用大模型生成回答（必须await等待完成）
                await ask_llm_by_stream(
                    bart_res, 
                    history_messages, 
                    max_message_turns, 
                    _tts_id, 
                    text_queue, 
                    response_audios_path, 
                    current_timestamp
                )
            except Exception as e:
                # 网络请求失败, 还没实现提示
                print("in moonai: ", e)
    except WebSocketDisconnect:
        # 客户端连接断开
        print('Audio:', 'Client disconnected')
        audio_flag.value = 0
    finally:
        # 确保所有资源释放
        audio_flag.value = 0


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)
        print(f"文件 {filename} 删除成功！")
    else:
        print(f"文件 {filename} 不存在。")



def second_uvicorn(port, audio_queue, data_queue, result_queue, text_queue, tts_id, audio_flag, token_lengths, global_timestamp):
    current_pid = os.getpid()
    print(f"second_uvicorn进程ID: {current_pid}")
    # TTS 子进程：只预热 TTS（与 ASR 分设备，避免抢 GPU）
    # 在子进程里预热ASR模型
    # ==============================================
    print("=" * 60)
    print("子进程正在预热ASR模型...")
    print("=" * 60)
    try:
        warmup_audio_path = "/home/houkunchi/project/vcf/reference/zhongli_reference.wav"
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
    # 预热 Ollama LLM 模型
    # ==============================================
    print("=" * 60)
    print("子进程正在预热 Ollama 模型...")
    print("=" * 60)
    try:
        import requests as sync_requests
        start_time = time.time()
        resp = sync_requests.post(
            "http://10.82.1.242:11435/v1/chat/completions",
            json={
                "model": "qwen:4b",
                "messages": [{"role": "user", "content": "预热"}],
                "stream": False,
                "keep_alive": "60m",
                "max_tokens": 1024
            },
            timeout=30
        )
        if resp.status_code == 200:
            warmup_time = time.time() - start_time
            print(f"✓ Ollama 模型预热完成！耗时: {warmup_time:.2f}秒")
        else:
            print(f"⚠ Ollama 预热返回状态码: {resp.status_code}")
    except Exception as e:
        print(f"Ollama预热失败: {e}")
    print("=" * 60)
    
    # ==============================================
    # 在子进程里预热 TTS模型（Fish Speech S2 Pro 流式 + 音色克隆）
    # ==============================================
    print("=" * 60)
    print(f"子进程正在预热 {TTS_ENGINE.upper()} TTS模型（流式 + 音色克隆）...")
    print("=" * 60)
    try:
        custom_voice_path = "/home/houkunchi/project/vcf/reference/zhongli_reference.wav"
        if os.path.exists(custom_voice_path):
            print(f"正在设置参考音频: {custom_voice_path}")
            warmup_tts_for_serve(custom_voice_path)
            print("✓ 参考音频设置成功！")
        else:
            warmup_tts_for_serve()
        
        # 额外预热：生成一个短音频确保完全加载
        warmup_text = "你好"
        print(f"预热文本: {warmup_text}")
        start_time = time.time()
        for sr, audio_chunk in unified_stream_tts(warmup_text):
            first_chunk_time = time.time() - start_time
            print(f"首包: {first_chunk_time:.3f}s, 音频块长度: {len(audio_chunk)}, 采样率: {sr}")
            break
        warmup_time = time.time() - start_time
        print(f"{TTS_ENGINE.upper()} TTS预热完成！耗时: {warmup_time:.2f}秒")
    except Exception as e:
        print(f"{TTS_ENGINE.upper()} TTS预热失败: {e}")
        print("TTS将在首次请求时延迟加载...")
    print("=" * 60)
    
    app = FastAPI()
    
    @app.websocket("/video/{token}")
    async def video_process(websocket: WebSocket, token: str):
        await websocket.accept()
        print('---------- video accept ----------')

        while not audio_queue.empty(): audio_queue.get()
        while not data_queue.empty(): data_queue.get()
        while not result_queue.empty(): result_queue.get()
        while not text_queue.empty(): text_queue.get()

        token_lengths[0] = 0
        stop_event = threading.Event()
        th = threading.Thread(target=put_data_thread, args=(stop_event,))
        th.start()
        th2 = threading.Thread(target=tts_thread, args=(stop_event,))
        th2.start()

        # ★ 截取音频：累积所有推送给前端的 PCM int16 原始字节
        captured_audio_bytes = []

        try:
            frame_time = 1.0 / 30
            last_time = time.time()
            while True:
                # 主动检查音频连接状态
                if not audio_flag.value:
                    print("Audio disconnected, closing video connection")
                    await websocket.close()
                    break
                if result_queue.empty():
                    continue
                else:
                    start = time.time()
                    # 逐帧返回的方法
                    data = result_queue.get()
                    #_tts_id = data['tts_id']
                    img = data['img']
                    wavs = data['wavs']
                    flag = False
                    if wavs is not None:
                        flag = True
                        audio_pcm = base64.b64decode(wavs)
                        captured_audio_bytes.append(audio_pcm)  # ★ 截取保存
                        print(f'[capture] 截取音频块 {len(audio_pcm)} bytes @ {datetime.now().strftime("%H:%M:%S.%f")[:-3]}')
                        await websocket.send_bytes(
                            b'\x02' + audio_pcm
                        )
                    img_bytes = base64.b64decode(img)
                    await websocket.send_bytes(b'\x01' + img_bytes)
                    
                    now_time = time.time()
                    if now_time - last_time < frame_time:
                        time.sleep(frame_time - (now_time - last_time))
                        # print('sleep', frame_time - (now_time - last_time))
                    last_time = time.time()
                    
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
            while not audio_queue.empty():
                audio_queue.get()
            while not data_queue.empty():
                data_queue.get()
            while not result_queue.empty():
                result_queue.get()
            while not text_queue.empty():
                text_queue.get()
            print('queue cleared')

            # ★ 保存截取的音频到本地 wav 文件
            # 注意：每个 chunk 是完整的 WAV 文件（含文件头），需要解析后提取 PCM 拼接
            if captured_audio_bytes:
                try:
                    all_pcm_segments = []
                    out_dir = os.path.join(base_dir, 'test_fish_output')
                    os.makedirs(out_dir, exist_ok=True)
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

                    for i, wav_chunk in enumerate(captured_audio_bytes):
                        buf = io.BytesIO(wav_chunk)
                        wav_sr, wav_data = wavfile.read(buf)
                        print(f'[capture]   chunk #{i}: sr={wav_sr}, shape={wav_data.shape}, '
                              f'dtype={wav_data.dtype}, {len(wav_data)/wav_sr:.3f}s')
                        # 确保单声道
                        if wav_data.ndim > 1:
                            wav_data = wav_data[:, 0]
                        all_pcm_segments.append(wav_data)

                    if all_pcm_segments:
                        full_audio = np.concatenate(all_pcm_segments, axis=0)
                        captured_path = os.path.join(out_dir, f'captured_audio_{ts}.wav')
                        wavfile.write(captured_path, 16000, full_audio)
                        duration = len(full_audio) / 16000
                        print(f'[capture] ★★★★★ 音频已保存: {captured_path}')
                        print(f'[capture]    句子数={len(captured_audio_bytes)}, '
                              f'total_samples={len(full_audio)}, {duration:.3f}s')
                except Exception as save_e:
                    print(f'[capture] 保存音频失败: {save_e}')
                    import traceback as tb
                    tb.print_exc()
            else:
                print('[capture] 未截取到任何音频数据')


    def put_data_thread(stop_event):
        # 创建静音音频
        sample_rate = 16000
        duration_seconds = 0.2
        num_samples = int(sample_rate * duration_seconds)
        empty_audio = np.zeros((num_samples, 1), dtype=np.float32)

        empty_audio_path = os.path.join(base_dir, 'web_files', "empty_audio.wav")
        os.makedirs(os.path.dirname(empty_audio_path), exist_ok=True)
        wavfile.write(empty_audio_path, sample_rate, empty_audio)

        last_silence_time = time.time()  # 初始化上次生成静音的时间

        # final = 3
        
        while not stop_event.is_set():
            # 检查音频连接状态
            if not audio_flag.value:
                print('put_data_thread killed by audio_flag')
                break
            # 处理音频队列中的数据
            if not audio_queue.empty():
                if data_queue.qsize() == 0 and result_queue.qsize() < 25 and token_lengths[0] < 50:
                #if data_queue.qsize() == 0 and result_queue.qsize() < 25 and token_lengths[0] < 50:
                    _tts_id, audio, subtitle, raudio, sentence_id, item_timestamp = audio_queue.get()
                    if _tts_id < tts_id.value or item_timestamp < global_timestamp.value:
                        print(f'tts_id {_tts_id} expired')
                        print(f"丢弃过期音频 (时间戳 {item_timestamp} < {global_timestamp.value})")
                        continue
                    data = {
                        'tts_id': _tts_id,
                        'audio': audio,
                        'subtitle': subtitle,
                        'audio_origin': raudio,
                        'sentence_id': sentence_id
                    }
                    data_queue.put(data)
                    print(f'音频{_tts_id}_{sentence_id}放入data_queue: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
                    last_silence_time = time.time()  # 更新静音计时器 
            else:
                # if final and text_queue.empty() and data_queue.qsize() == 0 and result_queue.qsize() < 25:
                # print(f"长度: {token_lengths[0]}")
                # 只有在没有音频、没有文本等待处理时才生成静音
                if data_queue.qsize() == 0 and result_queue.qsize() < 25 and token_lengths[0] < 25: 
                    current_time = time.time()
                    # 只有在没有文本等待处理且TTS队列也为空时才生成静音
                    if current_time - last_silence_time >= 0 and text_queue.empty():
                        # 生成静音数据
                        _tts_id = tts_id.value
                        data = {
                            'tts_id': _tts_id,
                            'audio': empty_audio_path,
                            'subtitle': '',
                            'audio_origin': empty_audio,
                            'sentence_id': 0  # 标识静音片段
                        }
                        # data = {
                        #     'tts_id': _tts_id,
                        #     'audio': '/home/zhouxishi/project/vcf/wav2lip384x384/temp/20240419141048some_tokencekbm.wav',
                        #     'subtitle': '',
                        #     'audio_origin': empty_audio,
                        #     'sentence_id': 1  # 标识静音片段
                        # }
                        print(f'静音放入data_queue: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
                        data_queue.put(data)

                        last_silence_time = current_time  # 重置计时器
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
    
    def tts_thread(stop_event):
        MIN_WAV2LIP_AUDIO = 0.15  # 降低阈值，从 0.3 改为 0.15 秒
        MIN_WAV2LIP_SAMPLES = int(16000 * MIN_WAV2LIP_AUDIO)
        
        print("TTS线程初始化...")
        tts_start_time = time.time()
        try:
            #prepare_tts_worker()
            warmup_time = time.time() - tts_start_time
            print(f"{TTS_ENGINE.upper()} TTS初始化完成！耗时: {warmup_time:.2f}秒")
            
            # Fish Speech S2 额外预热：生成一句话确保缓存就绪
            warmup_text = "我是钟离，岩王帝君的契约之约。"
            warmup_start = time.time()
            n = 0
            for sr, audio_chunk in unified_stream_tts(warmup_text):
                if n == 0:
                    print(f'子进程{TTS_ENGINE.upper()}首包实测: {(time.time()-warmup_start)*1000:.0f}ms, 采样率: {sr}')
                n += 1
                if n >= 3:
                    break
            warmup_end = time.time() - warmup_start
            print(f"{TTS_ENGINE.upper()}额外预热完成！首包 {n} 块, 耗时: {warmup_end:.3f}s")
        except Exception as e:
            print(f"{TTS_ENGINE.upper()} TTS初始化失败: {e}")
        while not stop_event.is_set():
            if not audio_flag.value:
                print('tts_thread killed by audio_flag')
                break
            if not text_queue.empty():
                sentence, _tts_id, response_audios_path, sentence_id, current_timestamp = text_queue.get()
                #print(f'取到{sentence}')
                
                tts_start_time = time.time()
                sr = 44100  # Fish Speech S2 codec 默认采样率
                first_chunk = True
                chunk_index = 1
                tts_interrupted = False
                try:
                    for sr, audio_chunk in unified_stream_tts(sentence):
                        if first_chunk:
                            first_chunk_time = time.time() - tts_start_time
                            print(f'---------------------{TTS_ENGINE.upper()}首包延迟: {first_chunk_time:.2f}秒 --------------------')
                            first_chunk = False
                        
                        audio_chunk = resample_audio_16k(audio_chunk, sr)
                        sr = 16000
                        # 末尾淡出，避免 chunk 结束时波形截断产生咔嚓音
                        fade_len = min(int(0.02 * sr), len(audio_chunk) // 3)  # 20ms
                        if fade_len > 0:
                            fade_env = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                            audio_chunk[-fade_len:] = audio_chunk[-fade_len:] * fade_env
                        if tts_id.value != _tts_id:
                            print("TTS中途中断")
                            tts_interrupted = True
                            break
                        
                        chunk_audio_path = os.path.join(response_audios_path, f"{sentence_id}_{chunk_index}.wav")
                        os.makedirs(os.path.dirname(chunk_audio_path), exist_ok=True)
                        wavfile.write(chunk_audio_path, 16000, audio_chunk)
                        audio_queue.put((_tts_id, chunk_audio_path, sentence, audio_chunk, chunk_index, current_timestamp))
                        print(f'---------------------put audio_queue 时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]} --------------------')
                        chunk_index += 1
                    # 句子结束后添加静音停顿，形成自然的句间间隔
                    if not tts_interrupted:
                        silence_samples = int(16000 * 0.2)  # 200ms
                        silence = np.zeros(silence_samples, dtype=np.float32)
                        silence_path = os.path.join(response_audios_path, f"{sentence_id}_{chunk_index}_silence.wav")
                        os.makedirs(os.path.dirname(silence_path), exist_ok=True)
                        wavfile.write(silence_path, 16000, silence.reshape(-1, 1))
                        audio_queue.put((_tts_id, silence_path, sentence, silence, chunk_index, current_timestamp))
                        chunk_index += 1
                except Exception as e:
                    print(f"TTS生成失败: {e}")
                    retry_interrupted = False
                    try:
                        print("重试TTS生成...")
                        for sr, audio_chunk in unified_stream_tts(sentence):
                            if tts_id.value != _tts_id:
                                print("TTS重试中途中断")
                                retry_interrupted = True
                                break
                            audio_chunk = resample_audio_16k(audio_chunk, sr)
                            # 末尾淡出，避免 chunk 结束时波形截断产生咔嚓音
                            fade_len = min(int(0.02 * 16000), len(audio_chunk) // 3)
                            if fade_len > 0:
                                fade_env = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                                audio_chunk[-fade_len:] = audio_chunk[-fade_len:] * fade_env
                            audio_queue.put((_tts_id, None, sentence, audio_chunk, chunk_index, current_timestamp))
                            chunk_index += 1
                        # 重试成功也添加句间停顿
                        if not retry_interrupted:
                            silence = np.zeros(int(16000 * 0.2), dtype=np.float32)
                            audio_queue.put((_tts_id, None, sentence, silence, chunk_index, current_timestamp))
                            chunk_index += 1
                    except Exception as retry_e:
                        print(f"TTS重试失败: {retry_e}")
                        continue
                
                tts_time = time.time() - tts_start_time
                print(f'---------------------{TTS_ENGINE.upper()}生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]} --------------------')
                print(f'---------------------{TTS_ENGINE.upper()}生成耗时: {tts_time:.1f} 秒--------------------')
                print(f'---------------------生成文本 {sentence} --------------------')
            else:
                # 避免CPU忙等
                time.sleep(0.01)


    uvicorn.run(app=app, host="0.0.0.0", port=port, access_log=False)

def signal_handler(sig, frame):
    print('Ctrl+C detected, exiting...')
    sys.exit(0)
signal.signal(signal.SIGINT, signal_handler)


if __name__ == "__main__":
    audio_queue = Queue()
    data_queue = Queue()
    result_queue = Queue()
    text_queue = Queue(maxsize=20)  # 增大队列，避免 LLM 生成快于 TTS 时丢弃短句导致漏字
    
    tts_id = Value("i", 0)
    audio_flag = Value('i', 1)
    global_timestamp = Value('i', 0)
    
    # asr_online = ASROnlineBase()
    # punc_online = PuncOnlineBase()
    # bart_online = BartOnlineBase()
    # tts_online = TTSSambertOnlineBase()
    
    MAX_TOKENS = 100
    token_lengths = Array('i', MAX_TOKENS)  # 共享数组
    token_lengths[0] = 0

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
                tts_id,
                audio_flag,
                token_lengths,
                global_timestamp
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
    