#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///

import numpy as np

from latency import BLOCK_FRAMES, SAMPLE_RATE, CycleProcessor


def simulate(delay: int, fixed: float | None = None, dropout: bool = False) -> None:
    processor = CycleProcessor(fixed)
    processor.set_origin_frame(0)
    # Keep both acoustic paths delayed, including when the headset arrives first.
    difference = round(delay * SAMPLE_RATE / 1000)
    speaker = SAMPLE_RATE // 5 + max(0, -difference)
    headset = speaker + difference
    microphone = np.zeros(48 * SAMPLE_RATE, dtype=np.float32)
    for start in range(0, microphone.size - SAMPLE_RATE, BLOCK_FRAMES):
        sound = processor.clock.render(BLOCK_FRAMES)
        if not (dropout and 5 * SAMPLE_RATE <= start < 7 * SAMPLE_RATE):
            for channel, lag in enumerate((speaker, headset)):
                microphone[start + lag : start + lag + BLOCK_FRAMES] += sound[:, channel]
        processor.add_capture(microphone[start : start + BLOCK_FRAMES])
        processor.process()
        if processor.complete:
            break
    intervals = processor.clock.intervals
    assert processor.complete, (delay, intervals, processor.values)
    assert all(abs(offset - delay) < 0.1 for offset in processor.values), processor.values
    expected = round(max(250, 2 * abs(delay) + 100) * SAMPLE_RATE / 1000)
    if fixed is not None:
        assert intervals == [round(SAMPLE_RATE * fixed)]
    elif dropout:
        assert intervals == [SAMPLE_RATE, expected, SAMPLE_RATE, expected]
    else:
        assert intervals == [SAMPLE_RATE, expected], intervals


if __name__ == "__main__":
    for offset in (0, 20, 100, -100, 203, -315, 390):
        simulate(offset)
    simulate(100, dropout=True)
    simulate(100, fixed=1)
    simulate(20, fixed=0.25)
