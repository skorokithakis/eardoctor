# eardoctor

`eardoctor` measures the acoustic arrival difference between two audio outputs using a microphone on Linux with PipeWire. One stereo PipeWire producer drives a left-channel tone to a speaker output and a right-channel tone to a headset output on the same graph frame clock. A selected microphone captures both acoustic arrivals, and the program reports signed `headset arrival - speaker arrival` in milliseconds.

## Requirements

- Linux with a running PipeWire session and the PipeWire tools `pw-dump`, `pw-record`, `pw-cat` and `pw-link`; `pw-top` is optional for xrun monitoring.
- Python 3.12 or newer and `uv`.
- `numpy` is declared in the script's inline metadata and installed by `uv` automatically.
- Permission to access the selected PipeWire audio nodes.

The script is executable and self-contained:

```sh
./latency.py --help
```

Equivalently, run it through `uv`:

```sh
uv run ./latency.py --help
```

## Selecting devices

Device selection is explicit. There is no automatic detection, default-device fallback or interactive picker. List the available PipeWire audio outputs and inputs with their numeric IDs, exact node names and descriptions:

```sh
./latency.py --list
```

`--speaker OUTPUT`, `--headset OUTPUT` and `--mic INPUT` are required for a measurement and for `--check`. Each selector accepts a numeric PipeWire node ID or an exact node name. The IDs below are illustrative only:

```sh
./latency.py --speaker 42 --headset 57 --mic 63
```

The speaker and headset selections must be audio outputs; the microphone selection must be an audio input. A second input can be kept open and discarded without saving by using `--open-mic INPUT`:

```sh
./latency.py --speaker 42 --headset 57 --mic 63 --open-mic 71
```

Use `--check` to resolve the selections and verify planned ports without opening streams, playing tones or changing settings:

```sh
./latency.py --check --speaker 42 --headset 57 --mic 63
./latency.py --check --speaker 42 --headset 57 --mic 63 --open-mic 71
```

Missing, ambiguous, wrong-direction, duplicate or disappeared selections are rejected. Links are verified against the selected output and input nodes, and no silent fallback is used.

## Physical setup

Connect the two outputs you want to compare as the speaker and headset outputs. Place the measurement microphone where it can hear both tones clearly, at a level that does not clip. Speaker and headset are role labels for the two independent output paths; they are not detected from hardware names.

In the default mode, only the selected measurement microphone is opened. In the optional open-mic mode, the selected open microphone input is also opened, verified active, and its input is discarded without saving.

Make sure the selected nodes are present and not muted, run `--check` first if desired, and keep the selected devices connected for the duration of the run. A numeric ID is only valid for the current PipeWire node; rerun `--list` after devices reconnect or reorder.

## Measurement and reports

Each cycle plays two distinct short tones simultaneously, one to each selected output. The test starts with one second between tone pairs. Once three consecutive offsets agree within 30 ms, the interval changes to twice the absolute median of those offsets plus 100 ms, with a minimum of 250 ms. For example, a 100 ms delay gives a 300 ms interval. If synchronization is lost or three consecutive pairs are rejected, adaptive timing returns to one second and recalibrates. Earlier confirmed readings stay in the report.

For comparisons at a fixed pace, specify `--interval` in seconds (0.25 to 10):

```sh
./latency.py --speaker 42 --headset 57 --mic 63 --interval 1
```

Choose a fixed interval longer than twice the expected absolute delay. Otherwise, a tone could be paired with the wrong cycle. The detector searches up to 400 ms on either side of the speaker tone. Missing, ambiguous or implausible bursts are rejected.

The measurement stops automatically after 30 confirmed valid measurements and prints a `Final report:`. Pressing Ctrl+C during startup, measurement or teardown stops the run, cleans up created links and processes, and prints a `Partial report:` when interrupted.

Reports include:

- the speaker, headset and measurement microphone descriptions and PipeWire node names,
- `Headset microphone: open (...)` with the extra input's details when using `--open-mic`, or `Headset microphone: closed` otherwise,
- for Bluetooth outputs, the profile and codec reported by PipeWire after playback starts. Arrows show changes observed during the run. Missing fields appear as `unknown`. A USB adapter that handles Bluetooth internally may expose only a USB audio output, in which case these lines are omitted,
- accepted and rejected counts,
- elapsed test duration,
- beep intervals in milliseconds, in the order used, and whether timing was adaptive or fixed,
- median, minimum and maximum offsets in milliseconds,
- population standard deviation in milliseconds.

Each final or partial report printed to the terminal is also appended to `/tmp/eardoctor.log`, preceded by a local ISO 8601 timestamp line and separated from earlier entries by a blank line. The logged text matches the terminal report, including device lines and headset-microphone open/closed status. Per-cycle lines are not logged. `--list` and `--check` never write the log, and existing log entries are never truncated.

The log is created owner-only with mode `0600` and is never opened through a symbolic link. Before writing, the target must be a regular file owned by the current user with a single link; symlinks, FIFOs and other nonregular files, foreign-owned files and hardlinked files are rejected. Log write failures print a warning to standard error without hiding the terminal report or masking a measurement error.

`--open-mic` does not change the measurement; it only adds a verified, discarded input stream.

## Limitations

- The result is an acoustic measurement for the selected setup. Microphone placement, output level, room reflections, noise, device processing and PipeWire scheduling all affect it.
- The reported offset is a relative arrival difference, not an absolute latency specification for either device.
- Tones are audible; choose appropriate output levels.
- Xrun monitoring depends on `pw-top`. If monitoring is unavailable or incomplete, the program prints a warning; a changed xrun counter aborts the run.
- Device IDs and node names come from the current PipeWire graph. Selections are not persisted and devices that disappear are reported as errors.
- Reports are printed to the terminal and appended to `/tmp/eardoctor.log`. The program does not create recording files, change persistent settings or modify device routes.

## License

AGPL-3.0-only. See [LICENSE](LICENSE) for the complete GNU Affero General Public License version 3 text.
