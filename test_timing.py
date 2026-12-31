#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///

import numpy as np

from latency import BLOCK_FRAMES, SAMPLE_RATE, CycleProcessor, tone_chunk


def near_zero_transition(delay: int) -> None:
    processor = CycleProcessor()
    processor.set_origin_frame(0)
    tones = tone_chunk(0, SAMPLE_RATE // 16, SAMPLE_RATE)

    def feed(period: int, starts: list[int], extras: list[tuple[int, int]]) -> None:
        samples = np.zeros(period * 48, dtype=np.float32)
        for start in starts:
            samples[start * 48 : start * 48 + len(tones)] += tones[:, 0]
            position = (start + delay) * 48
            samples[position : position + len(tones)] += tones[:, 1] / 100
        for start, channel in extras:
            level = 1 if channel == 0 else 0.01
            samples[start * 48 : start * 48 + len(tones)] += level * tones[:, channel]
        processor.add_capture(samples)
        processor.process()

    feed(3000, [200, 1200, 2200], [])
    assert processor.clock.interval == SAMPLE_RATE // 4
    # A leftover pair of speaker bursts in the transition should not compete
    # with the stable reference in the following three fast periods.
    feed(1800, [1100, 1350, 1600], [(200, 0), (450, 0), (1427, 1)])
    assert processor.clock.interval == SAMPLE_RATE // 4
    assert len(processor.values) == 6 and processor.rejected_count == 0
    feed(1000, [], [])
    assert processor.clock.interval == SAMPLE_RATE
    # The final fast headset beep is still inside the first slow search window.
    feed(3000, [350, 1350, 2350], [(100 + delay, 1), (1427, 1)])
    assert len(processor.values) == 9
    assert all(abs(offset - delay) < 0.1 for offset in processor.values)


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
    near_zero_transition(0)
    near_zero_transition(-4)
    for offset in (0, 20, 100, -100, 203, -315, 390):
        simulate(offset)
    simulate(100, dropout=True)
    simulate(100, fixed=1)
    simulate(20, fixed=0.25)
