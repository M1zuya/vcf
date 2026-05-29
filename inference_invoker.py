import time
from torch.multiprocessing import Queue
import requests
import json
import os
from datetime import datetime


# 唇形匹配模型接口地址
url = "http://10.82.1.240:6596/generate_video_from_url"

last_tts_id = -1
index = 0

frames = []
last_index = 0
inversed = False

def inference(data_queue, result_queue):
    current_pid = os.getpid()
    print(f"inference进程ID: {current_pid}")
    while True:
        # 等待队列数据
        while data_queue.empty():
            time.sleep(0.01)
        
        # 获取请求数据
        data = data_queue.get()
        audio_path = data['audio']
        tts_id = data['tts_id']
        sentence_id = data['sentence_id']
        if sentence_id == 0 and data_queue.qsize() > 0:
            continue
        # print(f"开始处理 TTS ID {tts_id}, 音频路径: {audio_path}")

        # 初始化状态跟踪
        first_chunk = True
        session = requests.Session()
        
        try:
            # 构建流式请求
            tar_url = f'http://10.82.1.240:6596/generate_stream?audio_url={audio_path}&tts_id=0&sentence_id={sentence_id}'
            with session.get(tar_url, stream=True, timeout=30) as response:
                response.raise_for_status()
                
                # 初始化流式读取
                buffer = b''
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        buffer += chunk
                        # 分割完整JSON对象
                        while b'\n' in buffer:
                            line, buffer = buffer.split(b'\n', 1)
                            try:
                                data = json.loads(line.decode('utf-8'))
                                
                                # 构建响应格式
                                result = {
                                    "tts_id": tts_id,
                                    "img": data.get('img', ''),
                                    "wavs": data.get('wavs') if first_chunk else None
                                }
                                
                                # 放入结果队列
                                result_queue.put(result)
                                
                                # 标记首帧已处理
                                if first_chunk:
                                    print(f'sentence_id 放入result_queue: {datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]}')
                                    first_chunk = False
                                
                            except json.JSONDecodeError as e:
                                print(f"JSON解析失败: {e}, 原始数据: {line}")

        except requests.exceptions.RequestException as e:
            print(f"请求失败: {str(e)}")
            result_queue.put({
                "tts_id": tts_id,
                "error": str(e)
            })
        finally:
            session.close()
            # sentence_id == 0 表示静音片段，不打印
            # if sentence_id != 0:
            #     print(f"处理完成 TTS ID {tts_id}")


if __name__ == '__main__':
    data_queue = Queue()
    result_queue = Queue()
    data = {
        'tts_id': 1,
        'audio': '/home/houkunchi/project/vcf/wav2lip384x384/temp/empty_audio.wav',
        'sentence_id': 1
    }
    data_queue.put(data)
    data_queue.put(data)
    data_queue.put(data)
    data_queue.put(data)
    data_queue.put(data)
    data_queue.put(data)
    data_queue.put(data)
    data_queue.put(data)
    inference(data_queue, result_queue)
