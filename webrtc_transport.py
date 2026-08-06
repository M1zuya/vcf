"""WebRTC media tracks backed by the existing TTS and Wav2Lip queues."""

import asyncio
import base64
import io
import math
import os
import queue
import time
from collections import defaultdict, deque
from fractions import Fraction

import cv2
import numpy as np
from aiortc import MediaStreamTrack
from aiortc.codecs import h264 as aiortc_h264
from av import AudioFrame, VideoFrame
from scipy.io import wavfile
from scipy.signal import resample_poly


VIDEO_FPS = 25
VIDEO_CLOCK_RATE = 90_000
VIDEO_PTS_STEP = VIDEO_CLOCK_RATE // VIDEO_FPS
# Keep the media track on the backend's native clock.  aiortc's OpusEncoder
# owns one persistent 48 kHz resampler for the lifetime of the sender, so
# handing it continuous 16 kHz frames avoids restarting a resampler at every
# TTS segment boundary.
AUDIO_SAMPLE_RATE = 16_000
AUDIO_PACKET_SAMPLES = 320
SOURCE_SAMPLE_RATE = 16_000
SOURCE_PACKET_SAMPLES = 320
MIN_SPEECH_START_FRAMES = max(
    1, int(os.environ.get("VCF_WEBRTC_MIN_SPEECH_START_FRAMES", "2"))
)
MAX_SPEECH_HANDOFF_HOLD_SECONDS = max(
    0.0, float(os.environ.get("VCF_WEBRTC_SPEECH_HANDOFF_HOLD_SECONDS", "0.04"))
)


def _configure_h264_bitrate():
    """Raise the 960p starting bitrate while preserving REMB downshifts."""
    default_bitrate = max(
        int(aiortc_h264.MIN_BITRATE),
        int(os.environ.get("VCF_WEBRTC_H264_DEFAULT_BITRATE", "3000000")),
    )
    max_bitrate = max(
        default_bitrate,
        int(os.environ.get("VCF_WEBRTC_H264_MAX_BITRATE", "4000000")),
    )
    aiortc_h264.DEFAULT_BITRATE = default_bitrate
    aiortc_h264.MAX_BITRATE = max_bitrate
    print(
        f"[webrtc_h264_bitrate] default={default_bitrate} "
        f"min={aiortc_h264.MIN_BITRATE} max={max_bitrate}",
        flush=True,
    )


_configure_h264_bitrate()


class WebRTCMediaState:
    """Small shared A/V scheduler state for one peer connection."""

    def __init__(self, generation, tts_id, prefill_frames=12):
        self.generation = generation
        self.tts_id = tts_id
        self.prefill_frames = max(4, int(prefill_frames))
        self.active_turn = None
        self.video_ready_horizon = defaultdict(int)
        self.audio_ready_horizon = defaultdict(int)
        self.closed = False

    def note_video_frame(self, item):
        if item.get("is_idle", False):
            return
        turn_id = item.get("turn_id", item.get("tts_id"))
        pts = item.get("video_pts_samples")
        if turn_id is None or pts is None:
            return
        sample_rate = max(1, int(item.get("sample_rate", SOURCE_SAMPLE_RATE)))
        frame_samples = max(1, int(round(sample_rate / VIDEO_FPS)))
        self.video_ready_horizon[turn_id] = max(
            self.video_ready_horizon[turn_id], int(pts) + frame_samples
        )

    def note_audio_segment(self, item):
        meta = item.get("meta", {})
        turn_id = meta.get("turn_id", item.get("tts_id"))
        if turn_id is None:
            return
        pts = max(0, int(meta.get("audio_pts_samples", 0)))
        duration = max(0, int(meta.get("duration_samples", 0)))
        self.audio_ready_horizon[turn_id] = max(
            self.audio_ready_horizon[turn_id], pts + duration
        )

    def activate_turn(self, turn_id):
        if turn_id is not None:
            self.active_turn = turn_id


class AvatarVideoTrack(MediaStreamTrack):
    kind = "video"

    def __init__(
        self,
        result_queue,
        state,
        max_buffer_frames=8,
        idle_reserved_frames=None,
        idle_frame_lock=None,
        pending=None,
        character_id=None,
    ):
        super().__init__()
        self.result_queue = result_queue
        self.state = state
        # The deque may be shared by successive RTC tracks.  Keeping it outside
        # a PeerConnection prevents renegotiation from deleting frames that
        # Wav2Lip has already consumed from the global source timeline.
        self.pending = pending if pending is not None else deque()
        self.max_buffer_frames = max(state.prefill_frames, int(max_buffer_frames))
        self.last_image = None
        self.started_at = None
        self.frame_number = 0
        self.waiting_turn = None
        self.waiting_since = None
        self.speech_turn = None
        self.transition_idle_frames = 0
        self.transition_dropped_idle_frames = 0
        self.transition_hold_frames = 0
        self.idle_reserved_frames = idle_reserved_frames
        self.idle_frame_lock = idle_frame_lock
        # A reconnect for the same role inherits the shared pending deque, but
        # a role switch is a hard media boundary.  The producer can finish one
        # old Wav2Lip request after the queues were drained, so validate every
        # frame again at the final RTC consumer.
        self.character_id = character_id
        self.dropped_character_frames = 0
        self._discard_mismatched_pending()
        self.last_accepted_source_seq = None
        self.last_accepted_character_id = None
        if self.pending:
            tail = self.pending[-1]
            self.last_accepted_source_seq = tail.get("source_seq")
            self.last_accepted_character_id = tail.get("character_id")

    def _matches_character(self, item):
        if self.character_id is None or not isinstance(item, dict):
            return True
        item_character_id = item.get("character_id")
        # Older tests and diagnostic packets may not carry a role. Production
        # Wav2Lip frames do, so only an explicit mismatch is discarded.
        return item_character_id is None or item_character_id == self.character_id

    def _discard_mismatched_pending(self):
        if self.character_id is None or not self.pending:
            return
        retained = deque()
        while self.pending:
            item = self.pending.popleft()
            if self._matches_character(item):
                retained.append(item)
                continue
            self._release_idle_reservation(item)
            self.dropped_character_frames += 1
        self.pending.extend(retained)
        if self.dropped_character_frames:
            print(
                f"[webrtc_role_frame_drop] character={self.character_id} "
                f"dropped={self.dropped_character_frames}",
                flush=True,
            )

    async def _pace(self):
        if self.started_at is None:
            self.started_at = time.monotonic()
            return
        deadline = self.started_at + self.frame_number / VIDEO_FPS
        delay = deadline - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        elif delay < -0.25:
            self.started_at = time.monotonic() - self.frame_number / VIDEO_FPS

    def _valid_item(self, item):
        if not isinstance(item, dict) or not item.get("img"):
            return False
        return True

    def _accept_item(self, item):
        if not self._valid_item(item):
            self._release_idle_reservation(item)
            return
        if not self._matches_character(item):
            self._release_idle_reservation(item)
            self.dropped_character_frames += 1
            print(
                f"[webrtc_role_frame_drop] character={self.character_id} "
                f"received={item.get('character_id')} "
                f"source_seq={item.get('source_seq')}",
                flush=True,
            )
            return
        source_seq = item.get("source_seq")
        character_id = item.get("character_id")
        if source_seq is not None:
            source_seq = int(source_seq)
            if (
                self.last_accepted_source_seq is not None
                and character_id == self.last_accepted_character_id
                and source_seq != int(self.last_accepted_source_seq) + 1
            ):
                print(
                    f"[source_seq_gap] stage=rtc_accept "
                    f"expected={int(self.last_accepted_source_seq) + 1} "
                    f"received={source_seq} character={character_id}",
                    flush=True,
                )
            self.last_accepted_source_seq = source_seq
            self.last_accepted_character_id = character_id
        self.state.note_video_frame(item)
        self.pending.append(item)

    def _release_idle_reservation(self, item):
        """Release one producer reservation when an idle frame leaves WebRTC.

        The legacy WebSocket sender did this after sending each JPEG.  WebRTC
        drains the same result queue into its own pending deque, so failing to
        release here leaves the producer permanently parked after its initial
        8-12 frame runway has played.
        """
        if not isinstance(item, dict) or not item.get("is_idle", False):
            return
        if self.idle_reserved_frames is None:
            return

        def release():
            self.idle_reserved_frames.value = max(
                0, self.idle_reserved_frames.value - 1
            )

        if self.idle_frame_lock is None:
            release()
        else:
            with self.idle_frame_lock:
                release()

    def _pop_pending(self):
        item = self.pending.popleft()
        self._release_idle_reservation(item)
        return item

    async def _fill_pending(self):
        while len(self.pending) < self.max_buffer_frames:
            try:
                self._accept_item(self.result_queue.get_nowait())
            except queue.Empty:
                break

        while not self.pending and self.last_image is None and not self.state.closed:
            try:
                item = await asyncio.to_thread(self.result_queue.get, True, 0.5)
            except queue.Empty:
                continue
            self._accept_item(item)

    def _speech_runway(self, turn_id):
        count = 0
        for item in self.pending:
            item_turn = item.get("turn_id", item.get("tts_id"))
            if item.get("is_idle", False) or item_turn != turn_id:
                break
            count += 1
        return count

    def _speech_runway_after_idle(self):
        """Return the first queued speech turn and its contiguous runway.

        Inspecting past the idle prefix is diagnostic only. Those frames have
        already advanced Wav2Lip's global source cursor and must still be
        emitted in FIFO order before speech starts.
        """
        turn_id = None
        count = 0
        for item in self.pending:
            if turn_id is None:
                if item.get("is_idle", False):
                    continue
                turn_id = item.get("turn_id", item.get("tts_id"))
            item_turn = item.get("turn_id", item.get("tts_id"))
            if item.get("is_idle", False) or item_turn != turn_id:
                break
            count += 1
        return turn_id, count

    def _speech_prefill_target(self, turn_id):
        """Return the useful runway for the audio currently known to exist.

        A fixed 12-frame target cannot be reached by a short reply.  The audio
        track records each decoded TTS segment's end PTS in source samples, so
        cap the target at the number of video frames that audio can produce.
        """
        audio_samples = self.state.audio_ready_horizon.get(turn_id, 0)
        if audio_samples <= 0:
            return self.state.prefill_frames
        audio_frames = max(
            1,
            int(math.ceil(audio_samples * VIDEO_FPS / SOURCE_SAMPLE_RATE)),
        )
        return min(self.state.prefill_frames, audio_frames)

    def _choose_item(self):
        if not self.pending:
            return None

        item = self.pending[0]
        if item.get("is_idle", False):
            turn_id, runway = self._speech_runway_after_idle()
            if turn_id is None:
                self.speech_turn = None
                return self._pop_pending()
            # Wav2Lip has already advanced the one global forward/reverse
            # source cursor for every generated idle frame.  Dropping any of
            # them here would make the first speech image jump ahead in pose.
            # Drain the short producer lead in strict FIFO order instead.
            self.transition_idle_frames += 1
            self.speech_turn = None
            return self._pop_pending()

        turn_id = item.get("turn_id", item.get("tts_id"))
        if turn_id != self.speech_turn:
            if turn_id != self.waiting_turn:
                self.waiting_turn = turn_id
                self.waiting_since = time.monotonic()
            runway = self._speech_runway(turn_id)
            waited = time.monotonic() - (self.waiting_since or time.monotonic())
            target = self._speech_prefill_target(turn_id)
            minimum = min(target, MIN_SPEECH_START_FRAMES)
            # Residual idle frames normally cover the full target. If they do
            # not, use only the short configured handoff hold while the minimum
            # moving runway is incomplete. Once it is ready, continuity wins
            # over waiting for the larger adaptive target.
            if (
                runway < minimum
                and waited < MAX_SPEECH_HANDOFF_HOLD_SECONDS
                and self.last_image is not None
            ):
                self.transition_hold_frames += 1
                return None
            self.speech_turn = turn_id
            self.waiting_turn = None
            self.waiting_since = None
            self.state.activate_turn(turn_id)
            request_started_monotonic = item.get("request_started_monotonic")
            request_suffix = ""
            if request_started_monotonic is not None:
                request_suffix = (
                    f" request_elapsed_ms="
                    f"{(time.monotonic() - request_started_monotonic) * 1000.0:.1f}"
                )
            print(
                f"[webrtc_turn_start] turn={turn_id} runway={runway} "
                f"target={target} idle_bridge={self.transition_idle_frames} "
                f"dropped_idle={self.transition_dropped_idle_frames} "
                f"held_frames={self.transition_hold_frames} wait_ms={waited * 1000:.1f}"
                f"{request_suffix}",
                flush=True,
            )
            self.transition_idle_frames = 0
            self.transition_dropped_idle_frames = 0
            self.transition_hold_frames = 0

        return self._pop_pending()

    @staticmethod
    def _decode(item):
        encoded = base64.b64decode(item["img"])
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Wav2Lip JPEG decode failed")
        return image

    async def recv(self):
        if self.state.closed:
            raise asyncio.CancelledError
        await self._pace()
        await self._fill_pending()
        item = self._choose_item()
        if item is not None:
            try:
                self.last_image = self._decode(item)
            except Exception as exc:
                print(f"[webrtc_video_decode_error] {exc}", flush=True)

        if self.last_image is None:
            # _fill_pending blocks for the first real frame, so this is only a
            # defensive fallback during shutdown.
            self.last_image = np.zeros((512, 512, 3), dtype=np.uint8)

        frame = VideoFrame.from_ndarray(self.last_image, format="bgr24")
        frame.pts = self.frame_number * VIDEO_PTS_STEP
        frame.time_base = Fraction(1, VIDEO_CLOCK_RATE)
        self.frame_number += 1
        return frame


class AvatarAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, playback_audio_queue, state):
        super().__init__()
        self.playback_audio_queue = playback_audio_queue
        self.state = state
        self.pending = defaultdict(list)
        self.seen_segments = set()
        self.ended_turns = set()
        self.flushed_turns = set()
        self.active_turn = None
        self.turn_cursor = 0
        self.audio_buffer = np.empty(0, dtype=np.int16)
        self.started_at = None
        self.packet_number = 0
        self.pts_mismatch_count = 0
        self.pts_mismatch_samples = 0

    async def _pace(self):
        if self.started_at is None:
            self.started_at = time.monotonic()
            return
        deadline = self.started_at + self.packet_number * (AUDIO_PACKET_SAMPLES / AUDIO_SAMPLE_RATE)
        delay = deadline - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        elif delay < -0.25:
            self.started_at = time.monotonic() - self.packet_number * (
                AUDIO_PACKET_SAMPLES / AUDIO_SAMPLE_RATE
            )

    def _accept_item(self, item):
        if not isinstance(item, dict):
            return
        if item.get("generation") != self.state.generation:
            return
        if item.get("tts_id", -1) < self.state.tts_id.value:
            return

        meta = item.get("meta", {})
        turn_id = meta.get("turn_id", item.get("turn_id", item.get("tts_id")))
        if item.get("kind") == "turn_end":
            if turn_id is not None:
                self.ended_turns.add(turn_id)
            return

        segment_id = meta.get("segment_id")
        if segment_id is not None:
            if segment_id in self.seen_segments:
                return
            self.seen_segments.add(segment_id)
        self.pending[turn_id].append(item)
        # multiprocessing.Queue already preserves producer order.  PTS is
        # diagnostic metadata, not permission to reorder backend PCM.
        self.state.note_audio_segment(item)

    def _drain_segments(self):
        while True:
            try:
                item = self.playback_audio_queue.get_nowait()
            except queue.Empty:
                break
            self._accept_item(item)

    @staticmethod
    def _decode_audio(item):
        sample_rate, samples = wavfile.read(io.BytesIO(item["payload"]))
        samples = np.asarray(samples)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if np.issubdtype(samples.dtype, np.floating):
            samples = np.clip(samples, -1.0, 1.0)
            samples = (samples * 32767.0).astype(np.int16)
        elif samples.dtype != np.int16:
            max_value = max(1, np.iinfo(samples.dtype).max)
            samples = np.clip(samples.astype(np.float32) / max_value, -1.0, 1.0)
            samples = (samples * 32767.0).astype(np.int16)
        if int(sample_rate) != AUDIO_SAMPLE_RATE:
            divisor = int(np.gcd(int(sample_rate), AUDIO_SAMPLE_RATE))
            samples = resample_poly(
                samples.astype(np.float32),
                AUDIO_SAMPLE_RATE // divisor,
                int(sample_rate) // divisor,
            )
            samples = np.clip(np.rint(samples), -32768, 32767).astype(np.int16)
        return samples

    def _append_next_segment(self, turn_id):
        segments = self.pending.get(turn_id)
        if not segments:
            return False
        item = segments.pop(0)
        meta = item.get("meta", {})
        segment_pts = max(0, int(meta.get("audio_pts_samples", 0)))
        samples = self._decode_audio(item)

        # The current stream endpoint includes samples already emitted *and*
        # real backend samples still buffered for later RTP packets.  Older
        # code compared PTS only with turn_cursor, alternately inserting up to
        # 20 ms of zeros or deleting the next segment's prefix.  Preserve all
        # valid-turn PCM exactly; PTS mismatches are evidence to log, not an
        # instruction to modify audio content.
        buffered_source_samples = int(round(
            len(self.audio_buffer) * SOURCE_SAMPLE_RATE / AUDIO_SAMPLE_RATE
        ))
        expected_pts = self.turn_cursor + buffered_source_samples
        pts_delta = segment_pts - expected_pts
        if pts_delta:
            self.pts_mismatch_count += 1
            self.pts_mismatch_samples += abs(pts_delta)
            print(
                f"[webrtc_audio_pts_mismatch] turn={turn_id} "
                f"segment={meta.get('segment_id')} expected={expected_pts} "
                f"actual={segment_pts} delta={pts_delta} action=preserve",
                flush=True,
            )

        self.audio_buffer = np.concatenate((self.audio_buffer, samples))
        return True

    def _speech_packet(self):
        turn_id = self.state.active_turn
        if turn_id is None:
            return None
        try:
            current_tts_id = int(self.state.tts_id.value)
        except (AttributeError, TypeError, ValueError):
            current_tts_id = turn_id
        if turn_id < current_tts_id:
            # Barge-in retires the old voice immediately.  Audio already
            # decoded into this track is just as stale as packets still in the
            # multiprocessing queue; keeping it produced up to a second of old
            # speech after the user had started the next question.
            stale_samples = len(self.audio_buffer)
            stale_segments = len(self.pending.pop(turn_id, []))
            self.audio_buffer = np.empty(0, dtype=np.int16)
            self.active_turn = None
            self.turn_cursor = 0
            if stale_samples or stale_segments:
                print(
                    f"[webrtc_audio_barge_in] retired_turn={turn_id} "
                    f"current_turn={current_tts_id} dropped_samples={stale_samples} "
                    f"dropped_segments={stale_segments}",
                    flush=True,
                )
            return None
        if turn_id != self.active_turn:
            self.active_turn = turn_id
            self.turn_cursor = 0
            self.audio_buffer = np.empty(0, dtype=np.int16)

        while len(self.audio_buffer) < AUDIO_PACKET_SAMPLES:
            if not self._append_next_segment(turn_id):
                break

        if len(self.audio_buffer) < AUDIO_PACKET_SAMPLES:
            if turn_id not in self.ended_turns or not len(self.audio_buffer):
                return None

            # RTP audio packets are fixed at 20 ms, but the final TTS segment is
            # not. Preserve every real tail sample and pad only the unused end
            # of the final packet after an explicit turn-end marker has arrived.
            actual_samples = len(self.audio_buffer)
            packet = np.zeros(AUDIO_PACKET_SAMPLES, dtype=np.int16)
            packet[:actual_samples] = self.audio_buffer
            self.audio_buffer = np.empty(0, dtype=np.int16)
            actual_source_samples = int(round(
                actual_samples * SOURCE_SAMPLE_RATE / AUDIO_SAMPLE_RATE
            ))
            self.turn_cursor += actual_source_samples
            self.flushed_turns.add(turn_id)
            print(
                f"[webrtc_audio_tail_flush] turn={turn_id} "
                f"real_samples={actual_samples} padded_samples="
                f"{AUDIO_PACKET_SAMPLES - actual_samples}",
                flush=True,
            )
            return packet

        packet = self.audio_buffer[:AUDIO_PACKET_SAMPLES]
        self.audio_buffer = self.audio_buffer[AUDIO_PACKET_SAMPLES:]
        self.turn_cursor += SOURCE_PACKET_SAMPLES
        return packet

    def _waiting_for_current_turn_audio(self):
        turn_id = self.state.active_turn
        if turn_id is None or turn_id != self.active_turn:
            return False
        if turn_id in self.ended_turns or turn_id in self.flushed_turns:
            return False
        try:
            if turn_id < self.state.tts_id.value:
                return False
        except TypeError:
            pass
        return True

    async def recv(self):
        if self.state.closed:
            raise asyncio.CancelledError
        await self._pace()
        wait_started = None
        while True:
            self._drain_segments()
            samples = self._speech_packet()
            if samples is not None:
                if wait_started is not None:
                    print(
                        f"[webrtc_audio_resumed] turn={self.active_turn} "
                        f"wait_ms={(time.monotonic() - wait_started) * 1000:.1f}",
                        flush=True,
                    )
                break
            if not self._waiting_for_current_turn_audio():
                samples = np.zeros(AUDIO_PACKET_SAMPLES, dtype=np.int16)
                break

            # Once speech has started, lack of producer data is not silence.
            # Wait for the next real segment or its terminal marker instead of
            # injecting a discontinuous all-zero packet into the utterance.
            if wait_started is None:
                wait_started = time.monotonic()
            try:
                item = await asyncio.to_thread(
                    self.playback_audio_queue.get, True, 0.05
                )
            except queue.Empty:
                if self.state.closed:
                    raise asyncio.CancelledError
                continue
            self._accept_item(item)

        frame = AudioFrame(format="s16", layout="mono", samples=AUDIO_PACKET_SAMPLES)
        frame.planes[0].update(samples.tobytes())
        frame.sample_rate = AUDIO_SAMPLE_RATE
        frame.pts = self.packet_number * AUDIO_PACKET_SAMPLES
        frame.time_base = Fraction(1, AUDIO_SAMPLE_RATE)
        self.packet_number += 1
        return frame


def prefer_h264(transceiver, sender_class):
    """Prefer browser-supported H.264 while retaining negotiated fallbacks."""
    codecs = sender_class.getCapabilities("video").codecs
    h264 = [codec for codec in codecs if codec.mimeType.lower() == "video/h264"]
    other = [codec for codec in codecs if codec.mimeType.lower() != "video/h264"]
    if h264:
        transceiver.setCodecPreferences(h264 + other)
