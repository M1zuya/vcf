import time
from torch.multiprocessing import Queue
import requests
import json
import os


# Both processes run on the same server. Loopback avoids routing the request
# through the external interface and one persistent session reuses the socket.
STREAM_URL = "http://127.0.0.1:6596/generate_stream"

last_tts_id = -1
index = 0

frames = []
last_index = 0
inversed = False

def inference(data_queue, result_queue):
    current_pid = os.getpid()
    print(f"inference进程ID: {current_pid}")
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1, max_retries=0)
    session.mount('http://', adapter)
    while True:
        # 等待队列数据
        while data_queue.empty():
            time.sleep(0.01)
        
        # 获取请求数据
        data = data_queue.get()
        audio_path = data['audio']
        tts_id = data['tts_id']
        sentence_id = data['sentence_id']
        turn_id = data.get('turn_id', tts_id)
        segment_id = data.get('segment_id', f"{turn_id}:{sentence_id}")
        chunk_index = data.get('chunk_index', sentence_id)
        if sentence_id == 0 and data_queue.qsize() > 0:
            continue
        # print(f"开始处理 TTS ID {tts_id}, 音频路径: {audio_path}")

        # 初始化状态跟踪
        first_chunk = True
        frame_index = 0
        request_start = time.time()
        first_frame_time = None
        try:
            with session.get(
                STREAM_URL,
                params={
                    'audio_url': audio_path,
                    'tts_id': tts_id,
                    'sentence_id': sentence_id,
                },
                stream=True,
                timeout=(3, 60),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(chunk_size=64 * 1024):
                    if not line:
                        continue
                    try:
                        response_data = json.loads(line.decode('utf-8'))
                        if first_frame_time is None:
                            first_frame_time = time.time()
                            print(
                                f"[video_first_frame] segment={segment_id} "
                                f"latency_ms={(first_frame_time - request_start) * 1000:.1f}",
                                flush=True,
                            )
                        result_queue.put({
                            "tts_id": tts_id,
                            "turn_id": turn_id,
                            "segment_id": segment_id,
                            "sentence_id": sentence_id,
                            "chunk_index": chunk_index,
                            "frame_index": frame_index,
                            "is_first_frame": frame_index == 0,
                            "img": response_data.get('img', ''),
                            "wavs": response_data.get('wavs') if first_chunk else None,
                        })
                        first_chunk = False
                        frame_index += 1
                    except json.JSONDecodeError as e:
                        print(f"JSON解析失败: {e}")

        except requests.exceptions.RequestException as e:
            print(f"请求失败: {str(e)}")
            result_queue.put({
                "tts_id": tts_id,
                "error": str(e)
            })
        finally:
            print(
                f"[video_segment_done] segment={segment_id} frames={frame_index} "
                f"elapsed_ms={(time.time() - request_start) * 1000:.1f}",
                flush=True,
            )
        # Keep the session alive for the next 200 ms chunk.


if __name__ == '__main__':
    data_queue = Queue()
    result_queue = Queue()
    data = {
        'tts_id': 1,
        'audio': '/home/houkunchi/project/new_vcf/wav2lip384x384/temp/empty_audio.wav',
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
