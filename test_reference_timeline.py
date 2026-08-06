import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "wav2lip384x384"))

from reference_timeline import GlobalReferenceTimeline, ping_pong_items


def main():
    assert ping_pong_items([0]) == [0]
    assert ping_pong_items([0, 1]) == [0, 1]
    assert ping_pong_items([0, 1, 2, 3]) == [0, 1, 2, 3, 2, 1]

    # Duplicate pool entries are intentionally preserved. The deterministic
    # chooser selects the second entry, then silence and speech consume the
    # exact same global cursor without knowing or changing the audio mode.
    sequence = ping_pong_items([0, 1, 2, 3])
    face_data = [f"face-{value}" for value in sequence]
    timeline = GlobalReferenceTimeline(chooser=lambda size: 1)
    selected = timeline.select(
        "su_shi",
        [([99], ["face-99"]), (sequence, face_data), (sequence, face_data)],
        ["other.mp4", "duplicate-a.mp4", "duplicate-b.mp4"],
    )
    assert selected == 1
    assert timeline.asset_name == "duplicate-a.mp4"

    idle = timeline.take(3)
    speech = timeline.take(5)
    assert [item[0] for item in idle + speech] == [0, 1, 2, 3, 2, 1, 0, 1]
    assert [item[3] for item in idle + speech] == [0, 1, 2, 3, 4, 5, 0, 1]

    timeline.restart()
    assert [item[0] for item in timeline.take(6)] == [0, 1, 2, 3, 2, 1]
    print("global reference timeline test passed")


if __name__ == "__main__":
    main()
