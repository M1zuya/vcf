import asyncio
import base64
import io
import queue
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.io import wavfile

from webrtc_transport import AvatarAudioTrack, AvatarVideoTrack, WebRTCMediaState


async def main():
    video_queue = queue.Queue()
    audio_queue = queue.Queue()
    state = WebRTCMediaState(1, SimpleNamespace(value=1), prefill_frames=12)

    image = np.full((384, 384, 3), 96, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    jpeg = base64.b64encode(encoded.tobytes()).decode("ascii")
    for index in range(12):
        video_queue.put({
            "tts_id": 1,
            "turn_id": 1,
            "segment_id": "1:1:1:1",
            "frame_index": index,
            "is_idle": False,
            "video_pts_samples": index * 640,
            "sample_rate": 16000,
            "img": jpeg,
        })

    pcm = (np.sin(np.arange(16000) * 2 * np.pi * 220 / 16000) * 6000).astype(np.int16)
    wav = io.BytesIO()
    wavfile.write(wav, 16000, pcm)
    audio_queue.put({
        "tts_id": 1,
        "generation": 1,
        "meta": {
            "tts_id": 1,
            "turn_id": 1,
            "segment_id": "1:1:1:1",
            "audio_pts_samples": 0,
            "duration_samples": len(pcm),
            "sample_rate": 16000,
        },
        "payload": wav.getvalue(),
    })

    video_track = AvatarVideoTrack(video_queue, state)
    audio_track = AvatarAudioTrack(audio_queue, state)
    video_frame = await video_track.recv()
    audio_frame = await audio_track.recv()
    assert video_frame.width == 384 and video_frame.height == 384
    assert video_frame.time_base is not None
    assert audio_frame.sample_rate == 16000
    assert audio_frame.samples == 320
    assert any(bytes(audio_frame.planes[0]))
    video_track.stop()
    audio_track.stop()
    state.closed = True

    idle_video_queue = queue.Queue()
    idle_state = WebRTCMediaState(2, SimpleNamespace(value=2), prefill_frames=4)
    idle_reservations = SimpleNamespace(value=3)
    idle_lock = threading.Lock()
    for index in range(3):
        idle_video_queue.put({
            "tts_id": 2,
            "turn_id": 2,
            "segment_id": "idle:test",
            "frame_index": index,
            "is_idle": True,
            "img": jpeg,
        })
    idle_track = AvatarVideoTrack(
        idle_video_queue,
        idle_state,
        idle_reserved_frames=idle_reservations,
        idle_frame_lock=idle_lock,
    )
    await idle_track.recv()
    assert idle_reservations.value == 2, idle_reservations.value
    await idle_track.recv()
    assert idle_reservations.value == 1, idle_reservations.value
    await idle_track.recv()
    assert idle_reservations.value == 0, idle_reservations.value
    idle_track.stop()
    idle_state.closed = True

    # Generated idle frames have already advanced the global reference cursor.
    # Drain them in strict FIFO order before the first speech frame; otherwise
    # the avatar pose jumps even though RTP timestamps remain continuous.
    bridge_queue = queue.Queue()
    bridge_state = WebRTCMediaState(3, SimpleNamespace(value=3), prefill_frames=4)
    for index in range(3):
        bridge_queue.put({
            "tts_id": 3,
            "turn_id": 3,
            "segment_id": "idle:bridge",
            "frame_index": index,
            "is_idle": True,
            "img": jpeg,
        })
    for index in range(4):
        bridge_queue.put({
            "tts_id": 3,
            "turn_id": 3,
            "segment_id": "3:3:1:1",
            "frame_index": index,
            "is_idle": False,
            "video_pts_samples": index * 640,
            "sample_rate": 16000,
            "img": jpeg,
        })
    bridge_reservations = SimpleNamespace(value=3)
    bridge_track = AvatarVideoTrack(
        bridge_queue,
        bridge_state,
        idle_reserved_frames=bridge_reservations,
        idle_frame_lock=threading.Lock(),
    )
    await bridge_track._fill_pending()
    drained_idle_indices = []
    for _ in range(3):
        idle_item = bridge_track._choose_item()
        assert idle_item["is_idle"] is True
        drained_idle_indices.append(idle_item["frame_index"])
        assert bridge_state.active_turn is None
    assert drained_idle_indices == [0, 1, 2]
    assert bridge_reservations.value == 0
    assert bridge_track.transition_idle_frames == 3

    first_speech = bridge_track._choose_item()
    assert first_speech["is_idle"] is False
    assert first_speech["frame_index"] == 0
    assert bridge_track.transition_idle_frames == 0
    assert bridge_track.transition_dropped_idle_frames == 0
    assert bridge_state.active_turn == 3
    assert len(bridge_track.pending) == 3
    bridge_track.stop()
    bridge_state.closed = True

    # The RTC-side queue is part of the visible idle lead. Keep its default at
    # eight frames so FIFO continuity adds no more than 320 ms at 25 FPS.
    bounded_queue = queue.Queue()
    bounded_state = WebRTCMediaState(30, SimpleNamespace(value=30), prefill_frames=8)
    for index in range(12):
        bounded_queue.put({
            "tts_id": 30,
            "turn_id": 30,
            "segment_id": "idle:bounded",
            "frame_index": index,
            "is_idle": True,
            "img": jpeg,
        })
    bounded_track = AvatarVideoTrack(bounded_queue, bounded_state)
    await bounded_track._fill_pending()
    assert bounded_track.max_buffer_frames == 8
    assert len(bounded_track.pending) == 8
    assert bounded_queue.qsize() == 4
    bounded_track.stop()
    bounded_state.closed = True

    # Reply interruption changes tts_id but does not invalidate body-motion
    # frames already generated from the global source cursor.  A replacement
    # RTC track must inherit the same pending deque and continue at source_seq.
    reconnect_pending = __import__("collections").deque()
    reconnect_queue = queue.Queue()
    reconnect_state = WebRTCMediaState(31, SimpleNamespace(value=32), prefill_frames=4)
    for source_seq in range(100, 106):
        reconnect_queue.put({
            "tts_id": 31,
            "turn_id": 31,
            "character_id": "su_shi",
            "source_seq": source_seq,
            "segment_id": "31:old",
            "frame_index": source_seq - 100,
            "is_idle": False,
            "img": jpeg,
        })
    first_reconnect_track = AvatarVideoTrack(
        reconnect_queue, reconnect_state, max_buffer_frames=4,
        pending=reconnect_pending,
    )
    await first_reconnect_track._fill_pending()
    assert [item["source_seq"] for item in reconnect_pending] == [100, 101, 102, 103]
    assert first_reconnect_track._choose_item()["source_seq"] == 100
    first_reconnect_track.stop()
    reconnect_state.closed = True

    replacement_state = WebRTCMediaState(32, SimpleNamespace(value=32), prefill_frames=4)
    replacement_track = AvatarVideoTrack(
        reconnect_queue, replacement_state, max_buffer_frames=4,
        pending=reconnect_pending,
    )
    await replacement_track._fill_pending()
    assert [item["source_seq"] for item in reconnect_pending] == [101, 102, 103, 104]
    assert replacement_track._choose_item()["source_seq"] == 101
    replacement_track.stop()
    replacement_state.closed = True

    # A role switch is deliberately different from a reconnect. Old-role
    # frames may remain in the inherited RTC deque or arrive late from an
    # already-running Wav2Lip request; neither may reach the new role track.
    switch_pending = __import__("collections").deque([
        {
            "tts_id": 40,
            "turn_id": 40,
            "character_id": "su_shi",
            "source_seq": 900,
            "segment_id": "idle:old-role",
            "frame_index": 0,
            "is_idle": True,
            "img": jpeg,
        },
    ])
    switch_queue = queue.Queue()
    switch_queue.put({
        "tts_id": 40,
        "turn_id": 40,
        "character_id": "su_shi",
        "source_seq": 901,
        "segment_id": "idle:late-old-role",
        "frame_index": 1,
        "is_idle": True,
        "img": jpeg,
    })
    switch_queue.put({
        "tts_id": 41,
        "turn_id": 41,
        "character_id": "li_bai",
        "source_seq": 0,
        "segment_id": "idle:new-role",
        "frame_index": 0,
        "is_idle": True,
        "img": jpeg,
    })
    switch_reservations = SimpleNamespace(value=3)
    switch_state = WebRTCMediaState(41, SimpleNamespace(value=41), prefill_frames=4)
    switch_track = AvatarVideoTrack(
        switch_queue,
        switch_state,
        pending=switch_pending,
        idle_reserved_frames=switch_reservations,
        idle_frame_lock=threading.Lock(),
        character_id="li_bai",
    )
    assert len(switch_pending) == 0
    assert switch_reservations.value == 2
    await switch_track._fill_pending()
    assert [item["character_id"] for item in switch_pending] == ["li_bai"]
    assert switch_track.dropped_character_frames == 2
    assert switch_reservations.value == 1
    assert switch_track._choose_item()["source_seq"] == 0
    assert switch_reservations.value == 0
    switch_track.stop()
    switch_state.closed = True

    # Generated idle frames remain FIFO even with the two-frame speech start
    # target; lowering the target must never discard already-generated motion.
    thin_queue = queue.Queue()
    thin_state = WebRTCMediaState(5, SimpleNamespace(value=5), prefill_frames=4)
    for index in range(2):
        thin_queue.put({
            "tts_id": 5,
            "turn_id": 5,
            "segment_id": "idle:thin",
            "frame_index": index,
            "is_idle": True,
            "img": jpeg,
        })
    for index in range(2):
        thin_queue.put({
            "tts_id": 5,
            "turn_id": 5,
            "segment_id": "5:5:1:1",
            "frame_index": index,
            "is_idle": False,
            "video_pts_samples": index * 640,
            "sample_rate": 16000,
            "img": jpeg,
        })
    thin_track = AvatarVideoTrack(thin_queue, thin_state)
    await thin_track._fill_pending()
    assert thin_track._choose_item()["is_idle"] is True
    assert thin_track.transition_idle_frames == 1
    assert thin_track.transition_dropped_idle_frames == 0
    thin_track.stop()
    thin_state.closed = True

    # Two contiguous speech frames now start immediately and leave one frame
    # behind the presented one; production normally receives a 4-frame batch.
    two_frame_queue = queue.Queue()
    two_frame_state = WebRTCMediaState(51, SimpleNamespace(value=51), prefill_frames=4)
    for index in range(2):
        two_frame_queue.put({
            "tts_id": 51,
            "turn_id": 51,
            "segment_id": "51:51:1:1",
            "frame_index": index,
            "is_idle": False,
            "video_pts_samples": index * 640,
            "sample_rate": 16000,
            "img": jpeg,
        })
    two_frame_track = AvatarVideoTrack(two_frame_queue, two_frame_state)
    await two_frame_track._fill_pending()
    assert two_frame_track._choose_item() is not None
    assert two_frame_state.active_turn == 51
    assert len(two_frame_track.pending) == 1
    two_frame_track.stop()
    two_frame_state.closed = True

    # A 200 ms reply can only create five 25 FPS frames.  Its prefill target
    # must shrink from twelve to five instead of holding the last idle image
    # for the old 650 ms timeout.
    short_queue = queue.Queue()
    short_state = WebRTCMediaState(4, SimpleNamespace(value=4), prefill_frames=12)
    short_state.audio_ready_horizon[4] = 3200
    for index in range(5):
        short_queue.put({
            "tts_id": 4,
            "turn_id": 4,
            "segment_id": "4:4:1:1",
            "frame_index": index,
            "is_idle": False,
            "video_pts_samples": index * 640,
            "sample_rate": 16000,
            "img": jpeg,
        })
    short_track = AvatarVideoTrack(short_queue, short_state)
    await short_track._fill_pending()
    assert short_track._speech_prefill_target(4) == 5
    assert short_track._choose_item() is not None
    assert short_state.active_turn == 4
    short_track.stop()
    short_state.closed = True

    def audio_item(turn_id, segment_id, pts, pcm_samples):
        buffer = io.BytesIO()
        wavfile.write(buffer, 16000, pcm_samples)
        return {
            "tts_id": turn_id,
            "generation": turn_id,
            "meta": {
                "tts_id": turn_id,
                "turn_id": turn_id,
                "segment_id": segment_id,
                "audio_pts_samples": pts,
                "duration_samples": len(pcm_samples),
                "sample_rate": 16000,
            },
            "payload": buffer.getvalue(),
        }

    def turn_end_item(turn_id, pts):
        return {
            "kind": "turn_end",
            "tts_id": turn_id,
            "turn_id": turn_id,
            "generation": turn_id,
            "meta": {
                "tts_id": turn_id,
                "turn_id": turn_id,
                "audio_pts_samples": pts,
                "duration_samples": 0,
                "sample_rate": 16000,
            },
        }

    # PTS is only a continuity assertion.  Even deliberately inconsistent PTS
    # must not insert silence, delete samples, or reorder valid-turn backend
    # PCM.  Queue order and total sample count are authoritative.
    preserve_queue = queue.Queue()
    preserve_state = WebRTCMediaState(10, SimpleNamespace(value=10), prefill_frames=4)
    preserve_state.active_turn = 10
    preserve_a = np.full(333, 1200, dtype=np.int16)
    preserve_b = np.full(287, -2300, dtype=np.int16)
    preserve_queue.put(audio_item(10, "10:first", 400, preserve_a))
    preserve_queue.put(audio_item(10, "10:second", 0, preserve_b))
    preserve_queue.put(turn_end_item(10, 620))
    preserve_track = AvatarAudioTrack(preserve_queue, preserve_state)
    preserve_track._drain_segments()
    first_preserved_packet = preserve_track._speech_packet()
    final_preserved_packet = preserve_track._speech_packet()
    preserved_output = np.concatenate(
        (first_preserved_packet, final_preserved_packet)
    )
    expected_preserved = np.concatenate((preserve_a, preserve_b))
    assert np.array_equal(
        preserved_output[:len(expected_preserved)], expected_preserved
    )
    assert np.all(preserved_output[len(expected_preserved):] == 0)
    assert preserve_track.pts_mismatch_count == 2
    assert 10 in preserve_track.flushed_turns
    preserve_track.stop()
    preserve_state.closed = True

    # Audio is the media clock. Once video activates a turn, a temporarily
    # short video horizon must not turn a ready speech packet into 20 ms zeros.
    clock_queue = queue.Queue()
    clock_state = WebRTCMediaState(6, SimpleNamespace(value=6), prefill_frames=4)
    clock_state.active_turn = 6
    clock_pcm = (
        np.sin(np.arange(320) * 2 * np.pi * 330 / 16000) * 6000
    ).astype(np.int16)
    clock_queue.put(audio_item(6, "6:clock", 0, clock_pcm))
    clock_track = AvatarAudioTrack(clock_queue, clock_state)
    clock_frame = await clock_track.recv()
    assert any(bytes(clock_frame.planes[0]))
    assert clock_state.video_ready_horizon[6] == 0
    clock_track.stop()
    clock_state.closed = True

    # A producer gap during an active turn waits for real PCM. It must not
    # return an all-zero packet and then resume speech on the next call.
    gap_queue = queue.Queue()
    gap_state = WebRTCMediaState(7, SimpleNamespace(value=7), prefill_frames=4)
    gap_state.active_turn = 7
    gap_pcm = (
        np.sin(np.arange(320) * 2 * np.pi * 440 / 16000) * 7000
    ).astype(np.int16)
    gap_queue.put(audio_item(7, "7:first", 0, gap_pcm))
    gap_track = AvatarAudioTrack(gap_queue, gap_state)
    first_gap_frame = await gap_track.recv()
    assert any(bytes(first_gap_frame.planes[0]))

    async def feed_gap_tail():
        await asyncio.sleep(0.04)
        gap_queue.put(audio_item(7, "7:second", 320, gap_pcm))
        gap_queue.put(turn_end_item(7, 640))

    feeder = asyncio.create_task(feed_gap_tail())
    gap_wait_started = time.monotonic()
    second_gap_frame = await asyncio.wait_for(gap_track.recv(), timeout=0.5)
    gap_wait = time.monotonic() - gap_wait_started
    await feeder
    assert gap_wait >= 0.035, gap_wait
    assert any(bytes(second_gap_frame.planes[0]))
    gap_track.stop()
    gap_state.closed = True

    # A final fragment shorter than one 20 ms RTC packet is retained. Zeros
    # may fill only the unused suffix after the explicit turn-end marker.
    tail_queue = queue.Queue()
    tail_state = WebRTCMediaState(8, SimpleNamespace(value=8), prefill_frames=4)
    tail_state.active_turn = 8
    tail_pcm = (
        np.sin(np.arange(400) * 2 * np.pi * 550 / 16000) * 8000
    ).astype(np.int16)
    tail_segment = audio_item(8, "8:tail", 0, tail_pcm)
    decoded_tail = AvatarAudioTrack._decode_audio(tail_segment)
    real_tail_samples = len(decoded_tail) - 320
    assert 0 < real_tail_samples < 320
    tail_queue.put(tail_segment)
    tail_queue.put(turn_end_item(8, len(tail_pcm)))
    tail_track = AvatarAudioTrack(tail_queue, tail_state)
    await tail_track.recv()
    final_frame = await tail_track.recv()
    final_samples = np.frombuffer(bytes(final_frame.planes[0]), dtype=np.int16)[:320]
    assert np.any(final_samples[:real_tail_samples])
    assert np.all(final_samples[real_tail_samples:] == 0)
    assert 8 in tail_track.flushed_turns
    tail_track.stop()
    tail_state.closed = True

    # Barge-in must retire PCM that has already been decoded by the RTC track,
    # not only segments that are still waiting in the multiprocessing queue.
    # Video continues independently on the global source timeline.
    interrupted_queue = queue.Queue()
    interrupted_tts_id = SimpleNamespace(value=9)
    interrupted_state = WebRTCMediaState(9, interrupted_tts_id, prefill_frames=4)
    interrupted_state.active_turn = 9
    interrupted_pcm = (
        np.sin(np.arange(1600) * 2 * np.pi * 660 / 16000) * 9000
    ).astype(np.int16)
    interrupted_queue.put(audio_item(9, "9:interrupted", 0, interrupted_pcm))
    interrupted_track = AvatarAudioTrack(interrupted_queue, interrupted_state)
    first_interrupted_frame = await interrupted_track.recv()
    assert any(bytes(first_interrupted_frame.planes[0]))
    assert len(interrupted_track.audio_buffer) > 0
    interrupted_tts_id.value = 10
    silent_after_barge_in = await interrupted_track.recv()
    assert not any(bytes(silent_after_barge_in.planes[0]))
    assert len(interrupted_track.audio_buffer) == 0
    assert 9 not in interrupted_track.pending
    interrupted_track.stop()
    interrupted_state.closed = True

    print("webrtc transport frame test passed")


if __name__ == "__main__":
    asyncio.run(main())
