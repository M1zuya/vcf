import sys
import os
#import logging
from datetime import datetime
import json
import random
#import re
import threading
import time
from fastapi import FastAPI, WebSocket
import uvicorn
from asr_tts2 import asr, tts, stream_tts, set_voice, get_available_voices, load_custom_voice
from torch.multiprocessing import Process, Queue, Value, set_start_method
import scipy.signal as sps
from scipy.io import wavfile
import numpy as np
import signal
import base64
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosedError
from inference_invoker import inference
from fastapi.middleware.cors import CORSMiddleware
from torch.multiprocessing import Value, Array
from pydantic import BaseModel
import queue
import ssllm2, asyncio

# 维护llm的时间戳
timestamp_lock = threading.Lock()
current_timestamp = 0

class LengthData(BaseModel):
    token: str
    length: int


audio_flag = Value('i', 1)

def randName(n=5):
    return "".join(random.sample("zyxwvutsrqponmlkjihgfedcba", n))

base_dir = os.path.dirname(os.path.abspath(__file__))

save_path = os.path.join(base_dir, "web_files")

set_start_method("spawn", force=True)

port = 14001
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
        if flag:
            flag  = 0
            print(f'开始收到返回:{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
            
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
            if len(sentence) == 1:
                continue
            data = (sentence, _tts_id, response_audios_path, sentence_id, current_timestamp)
            text_queue.put(data)
            print(f'加入tts队列：{data[0]}, 时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
            sentence_id += 1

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
                print("ASR 结果: ", asr_res)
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
                print(f"新请求开始, 时间戳: {req_timestamp}")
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
                print(f"llm开始生成:{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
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
        import traceback
        traceback.print_exc()
    print("=" * 60)
    
    # ==============================================
    # 在子进程里预热TTS模型（可选）
    # ==============================================
    print("=" * 60)
    print("子进程正在预热TTS模型...")
    print("=" * 60)
    try:
        # 加载自定义音色
        custom_voice_path = "/home/houkunchi/project/vcf/reference/zhongli_reference.wav"
        if os.path.exists(custom_voice_path):
            print(f"正在加载自定义音色: {custom_voice_path}")
            if load_custom_voice(custom_voice_path):
                print("✓ 自定义音色加载成功！")
            else:
                print("⚠ 自定义音色加载失败，使用默认音色")
        else:
            print(f"⚠ 自定义音色文件不存在: {custom_voice_path}")
        
        # 预热
        warmup_text = "你好"
        print(f"预热文本: {warmup_text}")
        start_time = time.time()
        sr, audio_data = tts(warmup_text)
        warmup_time = time.time() - start_time
        print(f"TTS预热完成！耗时: {warmup_time:.2f}秒")
        print(f"采样率: {sr}, 数据类型: {audio_data.dtype}, 形状: {audio_data.shape}")
    except Exception as e:
        print(f"TTS预热失败: {e}")
        print("TTS将在首次请求时延迟加载...")
    print("=" * 60)

    # 调用大模型生成回答（必须await等待完成）
    try:
        temp_queue = queue.Queue()
        asyncio.run(
            ask_llm_by_stream(
                "你好", 
                [], 
                5, 
                0, 
                temp_queue, 
                "", 
                time.time()
            )
        )
    except Exception as e:
        # 网络请求失败, 还没实现提示
        print(f"大模型预热失败: {e}")
    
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
                        #print(f'发送音频到前端: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
                        await websocket.send_bytes(
                            b'\x02' + 
                            base64.b64decode(wavs)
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
                if data_queue.qsize() == 0 and result_queue.qsize() < 25 and token_lengths[0] < 25: #改生成阈值
                # if data_queue.qsize() == 0 and result_queue.qsize() < 25 and token_lengths[0] < 25: #改生成阈值
                    # 每隔1秒检测并添加静音
                    current_time = time.time()
                    if current_time - last_silence_time >= 0:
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
                        #print(f'静音放入data_queue: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
                        data_queue.put(data)

                        last_silence_time = current_time  # 重置计时器
                        # final = max(final - 1, 0)
                # 避免CPU忙等
                time.sleep(0.1)

    
    def tts_thread(stop_event):
        #split_list = ["。", "，", "？", "：", "；", ",", "?", ":", ";", "!", "！", "(", ")", "“", "”", "、", "《", "》", "\n", "."]
        while not stop_event.is_set():
            # 检查音频连接状态
            if not audio_flag.value:
                print('tts_thread killed by audio_flag')
                break
            # 处理tts队列中的数据
            if not text_queue.empty():
                sentence, _tts_id, response_audios_path, sentence_id, current_timestamp = text_queue.get()
                print(f'取到{sentence}')
                
                # ========== 流式 TTS ==========
                tts_start_time = time.time()
                sr = 24000
                first_chunk = True
                chunk_index = 1  # 每个句子内的片段序号，从1开始
                
                try:
                    for sr, audio_chunk in stream_tts(sentence, use_reference=True):
                        if first_chunk:
                            first_chunk_time = time.time() - tts_start_time
                            print(f'---------------------TTS首包延迟: {first_chunk_time:.2f}秒 --------------------')
                            first_chunk = False
                        
                        # 重采样到 16000 Hz
                        if sr != 16000:
                            number_of_samples = round(len(audio_chunk) * float(16000) / sr)
                            audio_chunk = sps.resample(audio_chunk, number_of_samples)
                        
                        # 检查中断
                        if tts_id.value != _tts_id:
                            print("TTS中途中断")
                            break
                        
                        # 每个片段直接放入 audio_queue
                        chunk_audio_path = os.path.join(response_audios_path, f"{sentence_id}_{chunk_index}.wav")
                        os.makedirs(os.path.dirname(chunk_audio_path), exist_ok=True)
                        wavfile.write(chunk_audio_path, 16000, audio_chunk)
                        
                        audio_queue.put((_tts_id, chunk_audio_path, sentence, audio_chunk, chunk_index, current_timestamp))
                        print(f"流式音频片段 {sentence_id}_{chunk_index} 加入队列")
                        
                        chunk_index += 1
                        
                        
                except Exception as e:
                    print(f"TTS生成失败: {e}")
                    continue
                
                tts_time = time.time() - tts_start_time
                print(f'---------------------TTS生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]} --------------------')
                print(f'---------------------TTS生成耗时: {tts_time:.1f} 秒--------------------')
                print(f'---------------------生成文本 {sentence} --------------------')
            else:
                # 避免CPU忙等
                time.sleep(0.05)


    uvicorn.run(app=app, host="0.0.0.0", port=port, access_log=False)

def signal_handler(sig, frame):
    print('Ctrl+C detected, exiting...')
    sys.exit(0)
signal.signal(signal.SIGINT, signal_handler)


if __name__ == "__main__":
    audio_queue = Queue()
    data_queue = Queue()
    result_queue = Queue()
    text_queue = Queue()
    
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

        print("启动服务器...")
        uvicorn.run(app=app, host="0.0.0.0", port=port, access_log=False)
    finally:
        process.terminate()
        process.join()
        process_uvi2.terminate()
        process_uvi2.join()
    