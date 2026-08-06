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


def video_frame_budget(audio_pts_samples, duration_samples, sample_rate=16000, fps=25):
    """Allocate frames from cumulative audio endpoints, not per-chunk rounding.

    The per-segment formula ``round(duration * fps)`` loses fractional frames
    repeatedly during a long reply.  Endpoint differencing guarantees that the
    sum of every segment's video frames equals the whole turn's audio duration.
    """
    if audio_pts_samples is None or duration_samples is None:
        return None
    rate = max(1, int(sample_rate))
    start = max(0, int(audio_pts_samples))
    end = max(start, start + int(duration_samples))
    start_frame = int(round(start * float(fps) / rate))
    end_frame = int(round(end * float(fps) / rate))
    return max(1, end_frame - start_frame)

def inference(data_queue, result_queue):
    current_pid = os.getpid()
    print(f"inference进程ID: {current_pid}")
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1, max_retries=0)
    session.mount('http://', adapter)
    expected_source_seq = None
    expected_character_id = None
    while True:
        # 等待队列数据
        while data_queue.empty():
            time.sleep(0.01)
        
        # 获取请求数据
        data = data_queue.get()
        audio_path = data['audio']
        tts_id = data['tts_id']
        sentence_id = data['sentence_id']
        character_id = data.get('character_id', 'su_shi')
        turn_id = data.get('turn_id', tts_id)
        segment_id = data.get('segment_id', f"{turn_id}:{sentence_id}")
        chunk_index = data.get('chunk_index', sentence_id)
        audio_pts_samples = data.get('audio_pts_samples')
        duration_samples = data.get('duration_samples')
        request_started_monotonic = data.get('request_started_monotonic')
        sample_rate = int(data.get('sample_rate', 16000))
        frame_count = video_frame_budget(
            audio_pts_samples,
            duration_samples,
            sample_rate,
        )
        # Idle requests must not be skipped just because speech arrived after
        # them.  The Wav2Lip reference-video sequence is one continuous
        # timeline; skipping an accepted idle request creates a motion-phase
        # jump at the idle-to-speech boundary.
        is_idle = (
            data.get("is_idle") is True or
            (isinstance(segment_id, str) and segment_id.startswith("idle:"))
        )
        # print(f"开始处理 TTS ID {tts_id}, 音频路径: {audio_path}")

        # 初始化状态跟踪
        first_chunk = True
        frame_index = 0
        request_start = time.time()
        first_frame_time = None
        result_put_wait_ms = 0.0
        result_put_wait_events = 0
        try:
            request_params = {
                'audio_url': audio_path,
                'tts_id': tts_id,
                'sentence_id': sentence_id,
                'character_id': character_id,
            }
            if frame_count is not None:
                request_params['frame_count'] = frame_count
                print(
                    f"[video_frame_budget] segment={segment_id} "
                    f"audio_start={audio_pts_samples} duration={duration_samples} "
                    f"frames={frame_count}",
                    flush=True,
                )
            with session.get(
                STREAM_URL,
                params=request_params,
                stream=True,
                timeout=(3, 60),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(chunk_size=64 * 1024):
                    if not line:
                        continue
                    try:
                        response_data = json.loads(line.decode('utf-8'))
                        source_seq = response_data.get("source_seq")
                        if source_seq is None:
                            raise RuntimeError("Wav2Lip response is missing source_seq")
                        source_seq = int(source_seq)
                        if character_id != expected_character_id or source_seq == 0:
                            expected_character_id = character_id
                            expected_source_seq = source_seq
                        if source_seq != expected_source_seq:
                            raise RuntimeError(
                                f"source-frame discontinuity: expected={expected_source_seq} "
                                f"received={source_seq} character={character_id}"
                            )
                        expected_source_seq = source_seq + 1
                        if first_frame_time is None:
                            first_frame_time = time.time()
                            e2e_suffix = ""
                            if request_started_monotonic is not None:
                                e2e_suffix = (
                                    f" request_elapsed_ms="
                                    f"{(time.monotonic() - request_started_monotonic) * 1000.0:.1f}"
                                )
                            print(
                                f"[video_first_frame] segment={segment_id} "
                                f"latency_ms={(first_frame_time - request_start) * 1000:.1f}"
                                f"{e2e_suffix}",
                                flush=True,
                            )
                        video_pts_samples = None
                        if audio_pts_samples is not None:
                            video_pts_samples = int(audio_pts_samples) + int(
                                round(frame_index * sample_rate / 25.0)
                            )
                        result_item = {
                            "tts_id": tts_id,
                            "turn_id": turn_id,
                            "segment_id": segment_id,
                            "sentence_id": sentence_id,
                            "chunk_index": chunk_index,
                            "frame_index": frame_index,
                            "source_seq": source_seq,
                            "source_asset": response_data.get("source_asset"),
                            "source_index": response_data.get("source_index"),
                            "is_first_frame": frame_index == 0,
                            "is_idle": is_idle,
                            "character_id": character_id,
                            "img": response_data.get('img', ''),
                            "wavs": response_data.get('wavs') if first_chunk else None,
                            "audio_pts_samples": audio_pts_samples,
                            "video_pts_samples": video_pts_samples,
                            "sample_rate": sample_rate,
                            "request_started_monotonic": request_started_monotonic,
                        }
                        put_started = time.monotonic()
                        result_queue.put(result_item)
                        put_wait = (time.monotonic() - put_started) * 1000.0
                        result_put_wait_ms += put_wait
                        if put_wait >= 20.0:
                            result_put_wait_events += 1
                        first_chunk = False
                        frame_index += 1
                    except json.JSONDecodeError as e:
                        raise RuntimeError(f"Wav2Lip stream JSON decode failed: {e}") from e

                if frame_count is not None and frame_index != frame_count:
                    raise RuntimeError(
                        f"video frame-count mismatch for {segment_id}: "
                        f"expected={frame_count} received={frame_index}"
                    )

        except requests.exceptions.RequestException as e:
            print(f"请求失败: {str(e)}")
            result_queue.put({
                "tts_id": tts_id,
                "error": str(e)
            })
        except Exception as e:
            print(f"[video_pipeline_error] segment={segment_id} error={e}", flush=True)
            result_queue.put({
                "tts_id": tts_id,
                "segment_id": segment_id,
                "error": str(e),
            })
        finally:
            print(
                f"[video_segment_done] segment={segment_id} frames={frame_index} "
                f"elapsed_ms={(time.time() - request_start) * 1000:.1f} "
                f"result_put_wait_ms={result_put_wait_ms:.1f} "
                f"result_put_wait_events={result_put_wait_events}",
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
