import random

import numpy as np


def ping_pong_items(items):
    """Return one endpoint-safe forward/reverse cycle.

    Endpoints are not duplicated: [0, 1, 2] becomes [0, 1, 2, 1].
    Repeating the returned cycle therefore remains frame-adjacent.
    """
    values = list(items)
    if len(values) <= 2:
        return values
    return values + values[-2:0:-1]


class GlobalReferenceTimeline:
    """One role-level source-frame cursor shared by silence and speech."""

    def __init__(self, chooser=None):
        self._chooser = chooser or random.randrange
        self.role = None
        self.asset_name = None
        self.frames = ()
        self.face_data = ()
        self.cursor = 0

    @property
    def ready(self):
        return bool(self.frames)

    def select(self, role, sequences, names):
        if not sequences:
            raise ValueError(f"no reference sequences for role {role}")
        if len(sequences) != len(names):
            raise ValueError("reference sequence/name count mismatch")
        selected = int(self._chooser(len(sequences)))
        frames, face_data = sequences[selected]
        if not frames or len(frames) != len(face_data):
            raise ValueError(f"invalid reference sequence {names[selected]}")
        self.role = role
        self.asset_name = names[selected]
        self.frames = frames
        self.face_data = face_data
        self.cursor = 0
        return selected

    def restart(self):
        if not self.ready:
            raise RuntimeError("reference timeline is not selected")
        self.cursor = 0

    def take(self, count):
        if not self.ready:
            raise RuntimeError("reference timeline is not selected")
        result = []
        size = len(self.frames)
        anchor = self.face_data[0]
        for _ in range(max(0, int(count))):
            index = self.cursor
            result.append((self.frames[index], self.face_data[index], anchor, index))
            self.cursor = (index + 1) % size
        return result


class ReferencePoolTimeline:
    """One state-independent source-video stream for a role.

    Silence and speech are audio conditions, not video-source selectors.  This
    object is therefore deliberately unaware of ``sentence_id`` or audio mode:
    every request consumes the next source frame from one role-level cursor.
    Multiple configured clips remain in the pool (including duplicates), but a
    clip rotation is attempted only after a complete ping-pong cycle and only
    through an adjacent-looking real source frame.  If no safe seam exists, the
    current clip simply continues.  No dissolve, reset, truncation or skipped
    source frame is used to change material.
    """

    def __init__(self, chooser=None, seam_threshold=2.8, transition_frames=None):
        self._chooser = chooser or random.randrange
        self.seam_threshold = max(0.0, float(seam_threshold))
        self.role = None
        self.entries = []
        self.asset_name = None
        self.asset_index = None
        self.frames = ()
        self.face_data = ()
        self.signatures = None
        self.cursor = 0
        self.remaining = 0
        self.last_frame = None
        self.source_seq = 0

    @property
    def ready(self):
        return bool(self.entries)

    def configure(
        self,
        role,
        sequences,
        names,
    ):
        if len(sequences) != len(names):
            raise ValueError("reference sequence/name count mismatch")
        if not sequences:
            raise ValueError(f"no reference sequences for role {role}")

        def build_entries(sequences, names):
            entries = []
            for sequence, name in zip(sequences, names):
                frames, face_data = sequence
                if not frames or len(frames) != len(face_data):
                    raise ValueError(f"invalid reference sequence {name}")
                signatures = np.stack([self._signature(frame) for frame in frames])
                entries.append((sequence, name, signatures))
            return entries

        self.role = role
        self.entries = build_entries(sequences, names)
        self.asset_name = None
        self.asset_index = None
        self.frames = ()
        self.face_data = ()
        self.signatures = None
        self.cursor = 0
        self.remaining = 0
        self.last_frame = None
        self.source_seq = 0

    @staticmethod
    def _signature(frame):
        values = np.asarray(frame)
        if values.ndim < 2:
            return values.astype(np.float32).reshape(-1)
        height, width = values.shape[:2]
        stride_y = max(1, height // 32)
        stride_x = max(1, width // 32)
        sampled = values[::stride_y, ::stride_x][:32, :32]
        if sampled.ndim == 3:
            sampled = np.mean(sampled, axis=2)
        return sampled.astype(np.float32).reshape(-1)

    def _closest_index(self, signatures):
        if self.last_frame is None:
            return 0, 0.0
        previous = self._signature(self.last_frame)
        if signatures.ndim != 2 or signatures.shape[1:] != previous.shape:
            return 0, float("inf")
        scores = np.mean(np.abs(signatures - previous[None]), axis=1)
        index = int(np.argmin(scores))
        return index, float(scores[index])

    def _select(self, require_safe=False, exclude_current=False):
        entries = self.entries
        compatible = []
        for entry_index, ((frames, face_data), asset_name, signatures) in enumerate(entries):
            if (exclude_current and entry_index == self.asset_index and len(entries) > 1):
                continue
            start, score = self._closest_index(signatures)
            if not require_safe or score <= self.seam_threshold:
                compatible.append((entry_index, start, score))
        if not compatible:
            return None

        chosen = compatible[int(self._chooser(len(compatible)))]
        selected, start, score = chosen
        (frames, face_data), asset_name, signatures = entries[selected]
        self.asset_name = asset_name
        self.asset_index = selected
        self.frames = frames
        self.face_data = face_data
        self.signatures = signatures
        self.cursor = start
        self.remaining = len(frames)
        return selected, start, score

    def prime(self):
        if not self.ready:
            raise RuntimeError("reference timeline is not configured")
        return self._select()

    def restart(self):
        if not self.ready:
            raise RuntimeError("reference timeline is not configured")
        self.asset_name = None
        self.asset_index = None
        self.frames = ()
        self.face_data = ()
        self.signatures = None
        self.cursor = 0
        self.remaining = 0
        self.last_frame = None
        self.source_seq = 0
        return self.prime()

    def take(self, count):
        if not self.ready:
            raise RuntimeError("reference timeline is not configured")
        result = []
        for _ in range(max(0, int(count))):
            cycle_switch = self.remaining <= 0
            switched = False
            if cycle_switch:
                selected = self._select(
                    require_safe=self.last_frame is not None,
                    exclude_current=True,
                )
                if selected is None:
                    # Keep the current source motion until a real frame seam is
                    # available. Retry on every following output frame.
                    if self.remaining <= 0:
                        self.remaining = len(self.frames)
                else:
                    switched = self.last_frame is not None

            index = self.cursor
            target = np.asarray(self.frames[index])
            frame = target.copy()

            anchor = self.face_data[0]
            result.append((
                frame,
                self.face_data[index],
                anchor,
                index,
                self.asset_name,
                switched,
                self.source_seq,
            ))
            self.last_frame = frame.copy()
            self.cursor = (index + 1) % len(self.frames)
            self.remaining -= 1
            self.source_seq += 1
        return result
