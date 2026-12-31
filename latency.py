#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
# ]
# ///

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Callable, NamedTuple

import numpy as np

SAMPLE_RATE = 48_000
CHANNELS = 2
CALIBRATION_FRAMES = SAMPLE_RATE
MIN_INTERVAL_SECONDS = 0.25
TONE_DURATION_SECONDS = 0.06
SPEAKER_TONE_HZ = 700.0
HEADSET_TONE_HZ = 1700.0
TONE_AMPLITUDE = 0.25
BURST_CONTRAST_THRESHOLD = 6.0
MIN_TONE_AMPLITUDE = 1e-4
BURST_WIDTH_FRACTION = 0.3
MIN_BURST_WIDTH_RATIO = 0.4
MAX_BURST_WIDTH_RATIO = 1.5
PREROLL_SECONDS = 1.0
BLOCK_FRAMES = 1024
NODE_WAIT_SECONDS = 5.0
LINK_WAIT_SECONDS = 3.0
POLL_SECONDS = 0.02
MAX_CAPTURE_STALL_SECONDS = 0.5
PHASE_TOLERANCE_SECONDS = 0.05
MAX_PLAUSIBLE_OFFSET_SECONDS = 0.4
OFFSET_CONSISTENCY_MILLISECONDS = 30.0
TARGET_MEASUREMENT_COUNT = 30
REPORT_LOG_PATH = "/tmp/eardoctor.log"


class BluetoothMode(NamedTuple):
    profile: str
    codec: str


class Node(NamedTuple):
    id: int; name: str; description: str; media_class: str
    device_id: int | None; profile_device: int | None
    object_serial: int | None = None
    bluetooth: BluetoothMode | None = None


class Port(NamedTuple):
    id: int; node_id: int; name: str; direction: str


class Link(NamedTuple):
    output_node: int; output_port: int; input_node: int; input_port: int; state: str


class Route(NamedTuple):
    direction: str; name: str; description: str; device: int; port_type: str; mute: bool | None


class Device(NamedTuple):
    id: int; name: str; routes: tuple[Route, ...]


class Graph(NamedTuple):
    nodes: tuple[Node, ...]; ports: tuple[Port, ...]
    links: tuple[Link, ...]; devices: tuple[Device, ...]


class Selection(NamedTuple):
    speaker: Node; headset: Node; mic: Node; open_mic: Node | None


class CycleMeasurement(NamedTuple):
    speaker_position: int | None; headset_position: int | None; delta_milliseconds: float | None


class CycleOutcome(NamedTuple):
    cycle: int; measurement: CycleMeasurement; median_milliseconds: float | None
    accepted_count: int; rejection: str | None; pending: bool = False
    confirmed_prior_reading: bool = False


class PlannedLink(NamedTuple):
    out_node: int; out_port: int; in_node: int; in_port: int
    out_endpoint: str; in_endpoint: str


class MeasurementStopped(Exception):
    pass


def add_error(errors: list[str], message: str) -> None:
    if not errors:
        errors.append(message)


def check_errors(errors: list[str]) -> None:
    if errors:
        raise RuntimeError(errors[0])


def require(error: str | None) -> None:
    if error is not None:
        raise RuntimeError(error)


def _int_or_none(value: Any) -> int | None:
    return int(value) if value is not None else None


def parse_graph(payload: list[dict[str, Any]]) -> Graph:
    nodes: list[Node] = []
    ports: list[Port] = []
    links: list[Link] = []
    devices: list[Device] = []
    for item in payload:
        kind = item.get("type")
        info = item.get("info") or {}
        props = info.get("props") or {}
        if kind == "PipeWire:Interface:Node":
            media_class = str(props.get("media.class", ""))
            if media_class.startswith(("Audio/", "Stream/")):
                profile = props.get("api.bluez5.profile")
                codec = props.get("api.bluez5.codec")
                bluetooth = None
                if props.get("device.api") == "bluez5" or profile or codec:
                    bluetooth = BluetoothMode(profile or "unknown", codec or "unknown")
                nodes.append(Node(
                    int(item["id"]), str(props.get("node.name", "")),
                    str(props.get("node.description", "")), media_class,
                    _int_or_none(props.get("device.id")),
                    _int_or_none(props.get("card.profile.device")),
                    _int_or_none(props.get("object.serial")),
                    bluetooth,
                ))
        elif kind == "PipeWire:Interface:Port" and "node.id" in props:
            ports.append(Port(
                int(item["id"]), int(props["node.id"]),
                str(props.get("port.name", "")), str(props.get("port.direction", "")),
            ))
        elif kind == "PipeWire:Interface:Link":
            links.append(Link(
                int(info["output-node-id"]), int(info["output-port-id"]),
                int(info["input-node-id"]), int(info["input-port-id"]),
                str(info.get("state", "")),
            ))
        elif kind == "PipeWire:Interface:Device":
            routes: list[Route] = []
            for route in (info.get("params") or {}).get("Route", []):
                raw = route.get("info") or []
                route_info = {str(raw[i]): raw[i + 1] for i in range(1, len(raw) - 1, 2)}
                mute = (route.get("props") or {}).get("mute")
                routes.append(Route(
                    str(route.get("direction", "")), str(route.get("name", "")),
                    str(route.get("description", "")), int(route.get("device", -1)),
                    str(route_info.get("port.type", "")),
                    mute if isinstance(mute, bool) else None,
                ))
            devices.append(Device(int(item["id"]), str(props.get("device.name", "")), tuple(routes)))
    return Graph(tuple(nodes), tuple(ports), tuple(links), tuple(devices))


def load_graph() -> Graph:
    result = subprocess.run(["pw-dump"], check=True, capture_output=True, text=True)
    return parse_graph(json.loads(result.stdout))


def print_audio_nodes(nodes: tuple[Node, ...]) -> None:
    groups = (
        ("Outputs", sorted(
            (node for node in nodes if node.media_class == "Audio/Sink"),
            key=lambda node: (node.id, node.name),
        )),
        ("Inputs", sorted(
            (node for node in nodes if node.media_class == "Audio/Source"),
            key=lambda node: (node.id, node.name),
        )),
    )
    for heading, entries in groups:
        print(f"{heading}:")
        if not entries:
            print("  (none)")
            continue
        for node in entries:
            print(f"  ID {node.id}: {node.name} — {node.description}")


def select_device(
    nodes: tuple[Node, ...],
    *,
    selector: str | int,
    direction: str,
    role: str,
) -> Node:
    selector_text = str(selector)
    try:
        numeric_id = int(selector_text)
    except ValueError:
        numeric_id = None
    matches = [
        node for node in nodes
        if node.name == selector_text or (numeric_id is not None and node.id == numeric_id)
    ]
    if not matches:
        raise RuntimeError(f"No PipeWire node matches {role} selector {selector_text!r}")
    if len(matches) > 1:
        details = ", ".join(f"{node.name!r} (ID {node.id})" for node in matches)
        raise RuntimeError(f"Ambiguous {role} selector {selector_text!r}: matches {details}")
    node = matches[0]
    expected_class = "Audio/Sink" if direction == "output" else "Audio/Source"
    if node.media_class != expected_class:
        raise RuntimeError(
            f"Selected {role} {selector_text!r} is not an audio {direction}: "
            f"{node.name!r} (ID {node.id}) has media class {node.media_class!r}, expected {expected_class!r}"
        )
    name_matches = [other for other in nodes if other.name == node.name]
    if len(name_matches) != 1:
        raise RuntimeError(
            f"Selected {role} node name {node.name!r} is ambiguous across {len(name_matches)} nodes"
        )
    id_matches = [other for other in nodes if other.id == node.id]
    if len(id_matches) != 1:
        raise RuntimeError(
            f"Selected {role} node ID {node.id} is ambiguous across {len(id_matches)} nodes"
        )
    return node


def resolve_devices(
    nodes: tuple[Node, ...],
    *,
    speaker: str | int,
    headset: str | int,
    mic: str | int,
    open_mic: str | int | None = None,
) -> Selection:
    speaker_node = select_device(nodes, selector=speaker, direction="output", role="speaker output")
    headset_node = select_device(nodes, selector=headset, direction="output", role="headset output")
    mic_node = select_device(nodes, selector=mic, direction="input", role="microphone input")
    open_mic_node = (
        None if open_mic is None
        else select_device(nodes, selector=open_mic, direction="input", role="open microphone input")
    )
    selected: dict[int, str] = {}
    for role, node in (
        ("speaker output", speaker_node),
        ("headset output", headset_node),
        ("microphone input", mic_node),
        ("open microphone input", open_mic_node),
    ):
        if node is None:
            continue
        if node.id in selected:
            raise RuntimeError(
                f"Duplicate selection: {role} and {selected[node.id]} both select "
                f"node {node.name!r} (ID {node.id})"
            )
        selected[node.id] = role
    return Selection(speaker_node, headset_node, mic_node, open_mic_node)


def selection_error(graph: Graph, selection: Selection) -> str | None:
    for role, selected in (
        ("speaker output", selection.speaker),
        ("headset output", selection.headset),
        ("microphone input", selection.mic),
        ("open microphone input", selection.open_mic),
    ):
        if selected is None:
            continue
        matches = [node for node in graph.nodes if node.id == selected.id]
        if not matches:
            return f"Selected {role} node {selected.name!r} (ID {selected.id}) is no longer present"
        if len(matches) != 1:
            return f"Selected {role} node {selected.name!r} (ID {selected.id}) is ambiguous in current graph"
        current = matches[0]
        if (
            current.name != selected.name
            or current.media_class != selected.media_class
            or current.object_serial != selected.object_serial
        ):
            return (
                f"Selected {role} node {selected.name!r} (ID {selected.id}) changed to "
                f"{current.name!r} ({current.media_class!r})"
            )
        name_matches = [node for node in graph.nodes if node.name == selected.name]
        if len(name_matches) != 1:
            return f"Selected {role} node name {selected.name!r} is ambiguous in current graph"
    return None


def require_selection(graph: Graph, selection: Selection) -> None:
    require(selection_error(graph, selection))


def capture_target(node: Node, role: str) -> str:
    if node.object_serial is None:
        raise RuntimeError(
            f"Selected {role} node {node.name!r} (ID {node.id}) has no object.serial"
        )
    return str(node.object_serial)


def find_node(graph: Graph, name: str) -> Node:
    matches = [node for node in graph.nodes if node.name == name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one PipeWire node named {name!r}, found {len(matches)}")
    return matches[0]


def ports_for(graph: Graph, node: Node, direction: str, role: str) -> list[Port]:
    matches = [
        candidate for candidate in graph.nodes
        if candidate.id == node.id and candidate.name == node.name
        and candidate.media_class == node.media_class
    ]
    if len(matches) != 1:
        raise RuntimeError(f"{role} node {node.name!r} (ID {node.id}) is missing or changed")
    ports = [
        port for port in graph.ports
        if port.node_id == node.id and port.direction == direction
    ]
    direction_name = "input" if direction == "in" else "output"
    if not ports:
        raise RuntimeError(f"{role} node {node.name!r} (ID {node.id}) has no {direction_name} ports")
    if len({port.name for port in ports}) != len(ports):
        raise RuntimeError(f"{role} node {node.name!r} (ID {node.id}) has duplicate {direction_name} port names")
    return sorted(ports, key=lambda port: port.name)


def build_plan(graph: Graph, producer_name: str, speaker: Node, speaker_ports: list[Port],
               headset: Node, headset_ports: list[Port]) -> tuple[Node, tuple[PlannedLink, ...]]:
    producer = find_node(graph, producer_name)
    outputs = {p.name: p for p in graph.ports if p.node_id == producer.id and p.direction == "out"}
    if not {"output_FL", "output_FR"} <= outputs.keys():
        raise RuntimeError(f"Producer {producer_name!r} is missing output_FL/output_FR")
    links: list[PlannedLink] = []
    for sink, sink_ports, channel in ((speaker, speaker_ports, "output_FL"), (headset, headset_ports, "output_FR")):
        out_port = outputs[channel]
        for in_port in sink_ports:
            links.append(PlannedLink(
                producer.id, out_port.id, sink.id, in_port.id,
                f"{producer.name}:{out_port.name}", f"{sink.name}:{in_port.name}",
            ))
    return producer, tuple(links)


def playback_link_error(graph: Graph, producer_id: int, links: tuple[PlannedLink, ...], *,
                        require_active: bool) -> str | None:
    expected = {(l.out_node, l.out_port, l.in_node, l.in_port) for l in links}
    actual_links = [l for l in graph.links if l.output_node == producer_id]
    actual = {(l.output_node, l.output_port, l.input_node, l.input_port) for l in actual_links}
    if actual != expected:
        return f"Playback links mismatch: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
    for link in actual_links:
        if link.state == "error" or (require_active and link.state != "active"):
            return f"Playback link {link.output_port}->{link.input_port} is {link.state!r}"
    return None


def capture_link_error(graph: Graph, stream_id: int, *, role: str, require_active: bool,
                       source: Node) -> str | None:
    incoming = [link for link in graph.links if link.input_node == stream_id]
    if not incoming:
        return f"{role} stream is not linked"
    nodes = {node.id: node for node in graph.nodes}
    for link in incoming:
        linked_source = nodes.get(link.output_node)
        if linked_source is None:
            return f"{role} stream is linked to missing node {link.output_node}"
        if (
            linked_source.id != source.id
            or linked_source.name != source.name
            or linked_source.media_class != source.media_class
        ):
            return (
                f"{role} stream is linked to unexpected source {linked_source.name!r} "
                f"(ID {linked_source.id}, {linked_source.media_class!r})"
            )
        if link.state == "error" or (require_active and link.state != "active"):
            return f"{role} link is {link.state!r}"
    return None


def tone_chunk(start_frame: int, frames: int, interval: int) -> np.ndarray:
    phases = (start_frame + np.arange(frames)) % interval / SAMPLE_RATE
    active = phases < TONE_DURATION_SECONDS
    chunk = np.zeros((frames, CHANNELS), dtype=np.float32)
    if np.any(active):
        offset = phases[active]
        envelope = 0.5 - 0.5 * np.cos(2.0 * np.pi * offset / TONE_DURATION_SECONDS)
        chunk[active, 0] = (TONE_AMPLITUDE * envelope * np.sin(2.0 * np.pi * SPEAKER_TONE_HZ * offset)).astype(np.float32)
        chunk[active, 1] = (TONE_AMPLITUDE * envelope * np.sin(2.0 * np.pi * HEADSET_TONE_HZ * offset)).astype(np.float32)
    return chunk


class PlaybackClock:
    def __init__(self, interval: int) -> None:
        self.interval = interval
        self._active_interval = interval
        self.intervals: list[int] = []
        self._phase = 0

    def render(self, frames: int) -> np.ndarray:
        # Finish the old period before applying a change, even across a pipe block boundary.
        if not self.intervals:
            self.intervals.append(self._active_interval)
        chunk = tone_chunk(self._phase, frames, self._active_interval)
        self._phase += frames
        if self._phase >= self._active_interval:
            self._phase %= self._active_interval
            self._active_interval = self.interval
            if self._active_interval != self.intervals[-1]:
                self.intervals.append(self._active_interval)
        return chunk


def playback_loop(process: subprocess.Popen[bytes], errors: list[str],
                  stop: threading.Event, arm: threading.Event, clock: PlaybackClock) -> None:
    stdin = process.stdin
    if stdin is None:
        add_error(errors, "Playback producer has no stdin")
        return
    silence = b"\x00" * (BLOCK_FRAMES * CHANNELS * 4)
    try:
        while not stop.is_set():
            if not arm.is_set():
                stdin.write(silence)
                stdin.flush()
                continue
            chunk = clock.render(BLOCK_FRAMES)
            stdin.write(chunk.astype(np.dtype("<f4"), copy=False).tobytes(order="C"))
            stdin.flush()
    except (BrokenPipeError, OSError) as exc:
        if not stop.is_set():
            add_error(errors, f"Playback stream failed: {exc}")
    finally:
        try:
            stdin.close()
        except OSError:
            pass


class CaptureReader:
    def __init__(self, process: subprocess.Popen[bytes], errors: list[str], stop: threading.Event) -> None:
        self._process = process
        self._errors = errors
        self._stop = stop
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self.frames = 0
        self.last_push = 0.0

    def drain(self) -> list[np.ndarray]:
        with self._lock:
            chunks = list(self._chunks)
            self._chunks.clear()
        return chunks

    def _read_exact(self, stream: Any, size: int) -> bytes:
        pieces: list[bytes] = []
        remaining = size
        while remaining:
            data = stream.read(remaining)
            if not data:
                break
            pieces.append(data)
            remaining -= len(data)
        return b"".join(pieces)

    def run(self) -> None:
        stdout = self._process.stdout
        if stdout is None:
            add_error(self._errors, "Microphone capture has no stdout")
            return
        block_bytes = BLOCK_FRAMES * CHANNELS * 4
        try:
            while not self._stop.is_set():
                raw = self._read_exact(stdout, block_bytes)
                if len(raw) != block_bytes:
                    if not self._stop.is_set():
                        add_error(self._errors, "Microphone capture ended or returned partial frames")
                    break
                samples = np.frombuffer(raw, dtype="<f4").reshape(BLOCK_FRAMES, CHANNELS)
                with self._lock:
                    self._chunks.append(samples.mean(axis=1, dtype=np.float32))
                self.frames += BLOCK_FRAMES
                self.last_push = time.monotonic()
        except (OSError, ValueError) as exc:
            if not self._stop.is_set():
                add_error(self._errors, f"Microphone capture failed: {exc}")


def relative_offsets_milliseconds(positions: list[int], reference: int) -> str:
    return ", ".join(
        f"{(position - reference) / SAMPLE_RATE * 1000.0:+.1f}"
        for position in positions
    )


class CycleProcessor:
    def __init__(self, fixed_interval: float | None = None) -> None:
        self.adaptive = fixed_interval is None
        self.clock = PlaybackClock(round((fixed_interval or 1.0) * SAMPLE_RATE))
        self._calibration: list[float] = []
        self._calibrated_offset: float | None = None
        self._missed_pairs = 0
        self._samples = np.empty(0, dtype=np.float32)
        self._base = 0
        self._origin: int | None = None
        self._cycle_index = 0
        self._values: list[float] = []
        self._rejected_count = 0
        self._reference_offset: float | None = None
        self._pending_offset: float | None = None
        self._expected_speaker: int | None = None
        self._missed_speaker_count = 0
        self._recovering_reference = False
        self._phase_tolerance = int(round(PHASE_TOLERANCE_SECONDS * SAMPLE_RATE))

    @property
    def _max_offset(self) -> int:
        return min(round(MAX_PLAUSIBLE_OFFSET_SECONDS * SAMPLE_RATE), self.clock.interval // 2 - 1)

    def _restart(self, interval: int) -> None:
        # Queued capture still belongs to the old schedule. Acquire a fresh acoustic
        # reference instead of guessing the playback buffer's delay.
        if interval != self.clock.interval:
            self.clock.interval = interval
            print(f"Beep interval: {interval * 1000 / SAMPLE_RATE:.1f} ms", flush=True)
        self._base += self._samples.size
        self._samples = np.empty(0, dtype=np.float32)
        self._expected_speaker = None
        self._recovering_reference = True
        self._missed_speaker_count = self._missed_pairs = 0
        self._discard_pending()
        # A change in spacing invalidates the speaker phase, but the last
        # confirmed relative delay can still distinguish a stray adjacent beep.
        self._calibration.clear()

    def _calibrate(self, offset: float | None) -> bool:
        if not self.adaptive or self._calibrated_offset is not None:
            return False
        if offset is None:
            self._calibration.clear()
            return False
        self._calibration.append(offset)
        while max(self._calibration) - min(self._calibration) > OFFSET_CONSISTENCY_MILLISECONDS:
            self._calibration.pop(0)
        if len(self._calibration) < 3:
            return False
        self._calibrated_offset = statistics.median(self._calibration)
        seconds = max(MIN_INTERVAL_SECONDS, 2 * abs(self._calibrated_offset) / 1000 + 0.1)
        self._restart(round(seconds * SAMPLE_RATE))
        return True

    @property
    def complete(self) -> bool:
        return len(self._values) >= TARGET_MEASUREMENT_COUNT

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(self._values)

    @property
    def rejected_count(self) -> int:
        return self._rejected_count

    def set_origin_frame(self, frame: int) -> None:
        if self._origin is not None or frame < 0:
            raise RuntimeError("Invalid capture origin frame")
        self._origin = frame

    def add_capture(self, samples: np.ndarray) -> None:
        if samples.size:
            self._samples = np.concatenate((self._samples, samples))

    def _recurring_reference(self, positions: list[int]) -> int | None:
        recurring = [
            position for position in positions
            if sum(
                1 for other in positions
                if abs((other - position) - self.clock.interval) <= self._phase_tolerance
            ) == 1
        ]
        if not recurring:
            return None
        reference = recurring[0]
        for position in recurring[1:]:
            difference = abs(position - reference) % self.clock.interval
            if min(difference, self.clock.interval - difference) > self._phase_tolerance:
                return None
        return reference

    def _acquire_reference(self, validator: Callable[[], str | None] | None = None) -> bool:
        while True:
            # The writer may already have queued another calibration beep.
            # Allow the last slow period to finish before looking for repetitions.
            acquisition_frames = 3 * self.clock.interval
            if self._calibrated_offset is not None:
                acquisition_frames += CALIBRATION_FRAMES
            observation_end = self._base + acquisition_frames
            end = self._base + self._samples.size
            if end < observation_end:
                return False
            if validator is not None:
                validation_error = validator()
                if validation_error is not None:
                    raise RuntimeError(validation_error)
            start = acquisition_frames - 3 * self.clock.interval
            slice_samples = self._samples[start:acquisition_frames]
            peaks = find_tone_peaks(
                slice_samples, frequency=SPEAKER_TONE_HZ, tone_duration=TONE_DURATION_SECONDS
            )
            reference = self._recurring_reference([self._base + start + pos for pos, _ in peaks])
            if reference is not None:
                self._expected_speaker = reference
                self._missed_speaker_count = 0
                self._recovering_reference = False
                return True
            if not self._recovering_reference:
                raise RuntimeError("Timed out acquiring recurring speaker reference")
            drop = acquisition_frames
            self._samples = self._samples[drop:]
            self._base += drop
            if self._calibrated_offset is not None:
                self._calibrated_offset = None
                self._restart(CALIBRATION_FRAMES)
                return False

    def _discard_pending(self) -> None:
        if self._pending_offset is not None:
            self._pending_offset = None
            self._rejected_count += 1

    def _confirm_offset(self, offset: float) -> tuple[bool, list[float]]:
        if self._reference_offset is not None and abs(offset - self._reference_offset) <= OFFSET_CONSISTENCY_MILLISECONDS:
            self._discard_pending()
            return False, [offset]
        if self._pending_offset is not None and abs(offset - self._pending_offset) <= OFFSET_CONSISTENCY_MILLISECONDS:
            pending = self._pending_offset
            self._reference_offset = offset
            self._pending_offset = None
            return False, [pending, offset]
        self._discard_pending()
        self._pending_offset = offset
        return True, []

    def process(self, validator: Callable[[], str | None] | None = None) -> list[CycleOutcome]:
        if self.complete or self._origin is None:
            return []
        if self._base < self._origin:
            skip = min(self._origin - self._base, self._samples.size)
            self._samples = self._samples[skip:]
            self._base += skip
            if self._base < self._origin:
                return []
        tone_frames = int(round(TONE_DURATION_SECONDS * SAMPLE_RATE))
        outcomes: list[CycleOutcome] = []

        while True:
            if self._expected_speaker is None and not self._acquire_reference(validator):
                return outcomes
            while self._expected_speaker is not None:
                expected = self._expected_speaker
                window_start = expected - self._max_offset
                window_end = expected + self._max_offset + tone_frames
                end = self._base + self._samples.size
                if window_end > end:
                    break
                slice_start = max(window_start, self._base)
                slice_samples = self._samples[slice_start - self._base : window_end - self._base]
                speaker_positions = [
                    slice_start + pos for pos, _ in find_tone_peaks(
                        slice_samples, frequency=SPEAKER_TONE_HZ, tone_duration=TONE_DURATION_SECONDS,
                        phase_filter=lambda position: abs((slice_start + position) - expected) <= self._phase_tolerance,
                    )
                ]
                headset_positions = [
                    slice_start + pos for pos, _ in find_tone_peaks(
                        slice_samples, frequency=HEADSET_TONE_HZ, tone_duration=TONE_DURATION_SECONDS
                    )
                ]
                cycle = self._cycle_index
                measurement = CycleMeasurement(None, None, None)
                rejection: str | None = None
                confirmed_speaker: int | None = None
                tolerance_milliseconds = self._phase_tolerance / SAMPLE_RATE * 1000.0
                max_offset_milliseconds = self._max_offset / SAMPLE_RATE * 1000.0
                if len(speaker_positions) != 1:
                    if len(speaker_positions) > 1:
                        offsets = relative_offsets_milliseconds(speaker_positions, expected)
                        rejection = (
                            f"ambiguous speaker bursts (candidates {offsets} ms from expected, "
                            f"tolerance ±{tolerance_milliseconds:.1f} ms)"
                        )
                    else:
                        all_speaker_positions = [
                            slice_start + pos for pos, _ in find_tone_peaks(
                                slice_samples, frequency=SPEAKER_TONE_HZ,
                                tone_duration=TONE_DURATION_SECONDS,
                            )
                        ]
                        if all_speaker_positions:
                            offsets = relative_offsets_milliseconds(all_speaker_positions, expected)
                            rejection = (
                                f"speaker reference outside phase tolerance "
                                f"(candidates {offsets} ms from expected, tolerance ±{tolerance_milliseconds:.1f} ms)"
                            )
                        else:
                            rejection = "missing speaker tone"
                else:
                    speaker_pos = speaker_positions[0]
                    confirmed_speaker = speaker_pos
                    reference = self._calibrated_offset
                    if reference is None:
                        reference = self._reference_offset
                    if len(headset_positions) > 1 and reference is not None:
                        consistent = [
                            position for position in headset_positions
                            if abs((position - speaker_pos) * 1000 / SAMPLE_RATE - reference)
                            <= OFFSET_CONSISTENCY_MILLISECONDS
                        ]
                        if len(consistent) == 1:
                            headset_positions = consistent
                    if len(headset_positions) != 1:
                        if len(headset_positions) > 1:
                            offsets = relative_offsets_milliseconds(headset_positions, speaker_pos)
                            rejection = f"ambiguous headset bursts (candidates {offsets} ms from speaker)"
                        else:
                            rejection = "missing headset tone"
                    else:
                        headset_pos = headset_positions[0]
                        measurement = CycleMeasurement(
                            speaker_pos - slice_start,
                            headset_pos - slice_start,
                            (headset_pos - speaker_pos) / SAMPLE_RATE * 1000.0,
                        )
                        if abs(headset_pos - speaker_pos) > self._max_offset:
                            offsets = relative_offsets_milliseconds([headset_pos], speaker_pos)
                            rejection = (
                                f"headset burst outside plausible offset "
                                f"(candidate {offsets} ms from speaker, limit ±{max_offset_milliseconds:.1f} ms)"
                            )
                if validator is not None:
                    validation_error = validator()
                    if validation_error is not None:
                        rejection = validation_error
                median = float(statistics.median(self._values)) if self._values else None
                pending = False
                accepted_values: list[float] = []
                confirmed_prior_reading = False
                if (self._calibrated_offset is not None and measurement.delta_milliseconds is not None
                        and abs(measurement.delta_milliseconds - self._calibrated_offset) > OFFSET_CONSISTENCY_MILLISECONDS):
                    rejection = rejection or "offset outside calibrated range"
                if rejection is None and measurement.delta_milliseconds is not None:
                    pending, accepted_values = self._confirm_offset(measurement.delta_milliseconds)
                elif rejection is None:
                    rejection = "invalid measurement"
                if rejection is not None:
                    self._discard_pending()
                    self._rejected_count += 1
                if rejection is None and not pending:
                    remaining = TARGET_MEASUREMENT_COUNT - len(self._values)
                    retained_values = accepted_values[:remaining]
                    self._values.extend(retained_values)
                    if len(retained_values) < len(accepted_values):
                        measurement = CycleMeasurement(None, None, retained_values[-1])
                        confirmed_prior_reading = True
                    median = float(statistics.median(self._values))
                outcomes.append(CycleOutcome(
                    cycle, measurement, median, len(self._values), rejection, pending,
                    confirmed_prior_reading,
                ))
                self._cycle_index += 1
                if self.complete:
                    return outcomes
                if self._calibrate(measurement.delta_milliseconds if rejection is None else None):
                    return outcomes
                self._missed_pairs = self._missed_pairs + 1 if rejection else 0
                if self._calibrated_offset is not None and self._missed_pairs >= 3:
                    self._calibrated_offset = None
                    self._restart(CALIBRATION_FRAMES)
                    return outcomes
                if confirmed_speaker is not None:
                    self._missed_speaker_count = 0
                    self._expected_speaker = confirmed_speaker + self.clock.interval
                else:
                    self._missed_speaker_count += 1
                    if self._missed_speaker_count >= 3:
                        self._missed_speaker_count = 0
                        self._recovering_reference = True
                        self._expected_speaker = None
                        drop = min(max(0, window_end - self._base), self._samples.size)
                        if drop:
                            self._samples = self._samples[drop:]
                            self._base += drop
                        break
                    self._expected_speaker = expected + self.clock.interval
                next_start = self._expected_speaker - self._max_offset
                drop = min(max(0, next_start - self._base), self._samples.size)
                if drop:
                    self._samples = self._samples[drop:]
                    self._base += drop
            if self._expected_speaker is not None:
                return outcomes


def _valid_correlation(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    total_length = signal.size + kernel.size - 1
    fft_length = 1 << (total_length - 1).bit_length()
    convolution = np.fft.ifft(
        np.fft.fft(signal, fft_length) * np.fft.fft(kernel[::-1], fft_length)
    )[:total_length]
    return convolution[kernel.size - 1 : signal.size]


def find_tone_peaks(
    samples: np.ndarray,
    *,
    frequency: float,
    tone_duration: float,
    threshold: float = BURST_CONTRAST_THRESHOLD,
    sample_rate: int = SAMPLE_RATE,
    phase_filter: Callable[[int], bool] | None = None,
) -> list[tuple[int, float]]:
    window_frames = int(round(tone_duration * sample_rate))
    if samples.size < window_frames:
        return []
    signal = samples.astype(np.float64, copy=False)
    offsets = np.arange(window_frames, dtype=np.float64) / sample_rate
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * offsets / tone_duration)
    kernel = hann * np.exp(-2j * np.pi * frequency * offsets)
    # A simultaneous tone at the other test frequency can dominate the waveform.
    # Compare with nearby frequencies to reject broadband clicks independently.
    neighbors = [kernel * np.exp(-2j * np.pi * shift * offsets) for shift in (-100, 100)]
    amplitude = 2.0 * np.abs(_valid_correlation(signal, kernel)) / float(np.sum(hann))
    background = float(np.median(amplitude))
    min_amplitude = max(MIN_TONE_AMPLITUDE, threshold * background)
    padded = np.concatenate(([-np.inf], amplitude, [-np.inf]))
    local_maxima = np.flatnonzero(
        (padded[1:-1] > padded[:-2])
        & (padded[1:-1] >= padded[2:])
        & (padded[1:-1] >= min_amplitude)
    )
    if local_maxima.size == 0:
        return []
    order = local_maxima[np.argsort(amplitude[local_maxima])[::-1]]
    accepted: list[tuple[int, float]] = []
    for raw_index in order:
        index = int(raw_index)
        if phase_filter is not None and not phase_filter(index):
            continue
        if any(abs(index - existing) < window_frames for existing, _ in accepted):
            continue
        peak_amplitude = float(amplitude[index])
        region = signal[index : index + window_frames]
        if abs(region @ kernel) < 2 * max(abs(region @ neighbor) for neighbor in neighbors):
            continue
        if peak_amplitude / max(background, 1e-12) < threshold:
            continue
        width_threshold = peak_amplitude * BURST_WIDTH_FRACTION
        left_limit = max(0, index - 3 * window_frames)
        right_limit = min(amplitude.size, index + 3 * window_frames)
        left = index
        while left > left_limit and amplitude[left - 1] >= width_threshold:
            left -= 1
        right = index
        while right + 1 < right_limit and amplitude[right + 1] >= width_threshold:
            right += 1
        width_ratio = (right - left + 1) / window_frames
        if MIN_BURST_WIDTH_RATIO <= width_ratio <= MAX_BURST_WIDTH_RATIO:
            accepted.append((index, peak_amplitude))
    accepted.sort()
    return accepted


def find_tone_peak(
    samples: np.ndarray,
    *,
    frequency: float,
    tone_duration: float,
    threshold: float = BURST_CONTRAST_THRESHOLD,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[int, float] | None:
    peaks = find_tone_peaks(
        samples, frequency=frequency, tone_duration=tone_duration,
        threshold=threshold, sample_rate=sample_rate,
    )
    return peaks[0] if len(peaks) == 1 else None


def measure_cycle(samples: np.ndarray, *, threshold: float = BURST_CONTRAST_THRESHOLD) -> CycleMeasurement:
    speaker = find_tone_peak(samples, frequency=SPEAKER_TONE_HZ, tone_duration=TONE_DURATION_SECONDS, threshold=threshold)
    headset = find_tone_peak(samples, frequency=HEADSET_TONE_HZ, tone_duration=TONE_DURATION_SECONDS, threshold=threshold)
    speaker_position = speaker[0] if speaker is not None else None
    headset_position = headset[0] if headset is not None else None
    delta = None
    if speaker_position is not None and headset_position is not None:
        delta = (headset_position - speaker_position) / SAMPLE_RATE * 1000.0
    return CycleMeasurement(speaker_position, headset_position, delta)


def print_outcome(outcome: CycleOutcome) -> None:
    if outcome.pending:
        print(f"cycle {outcome.cycle}: pending, headset offset awaiting consistent confirmation", flush=True)
        return
    if outcome.rejection is not None:
        print(f"cycle {outcome.cycle}: rejected, {outcome.rejection}", flush=True)
        return
    delta = outcome.measurement.delta_milliseconds
    median = outcome.median_milliseconds
    assert delta is not None and median is not None
    if outcome.confirmed_prior_reading:
        print(
            f"cycle {outcome.cycle}: confirmed prior reading, "
            f"headset - speaker = {delta:+.1f} ms, "
            f"median {median:+.1f} ms (n={outcome.accepted_count})",
            flush=True,
        )
        return
    print(
        f"cycle {outcome.cycle}: headset - speaker = {delta:+.1f} ms, "
        f"median {median:+.1f} ms (n={outcome.accepted_count})",
        flush=True,
    )


class MeasurementSummary(NamedTuple):
    median_milliseconds: float | None
    minimum_milliseconds: float | None
    maximum_milliseconds: float | None
    standard_deviation_milliseconds: float | None


def summarize_measurements(values: tuple[float, ...] | list[float]) -> MeasurementSummary:
    if not values:
        return MeasurementSummary(None, None, None, None)
    return MeasurementSummary(
        float(statistics.median(values)),
        float(min(values)),
        float(max(values)),
        float(statistics.pstdev(values)),
    )


def append_report_log(report_text: str) -> None:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    entry = f"{timestamp}\n{report_text}\n\n"
    flags = (
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
        | os.O_NONBLOCK | os.O_CLOEXEC
    )
    fd = os.open(REPORT_LOG_PATH, flags, 0o600)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid():
            raise RuntimeError(f"report log {REPORT_LOG_PATH!r} is not owned by the current user")
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"report log {REPORT_LOG_PATH!r} is not a regular file")
        if info.st_nlink != 1:
            raise RuntimeError(f"report log {REPORT_LOG_PATH!r} has multiple hard links")
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8", closefd=False) as log_file:
            log_file.write(entry)
    finally:
        os.close(fd)


def observe_bluetooth(graph: Graph, headset: Node, history: list[BluetoothMode]) -> None:
    # Opening the microphone can renegotiate the codec, and closing it can undo
    # that switch before the report is printed.
    current = find_node(graph, headset.name)
    if current.id != headset.id or current.object_serial != headset.object_serial:
        return
    mode = current.bluetooth
    if mode is not None and (not history or history[-1] != mode):
        history.append(mode)


def print_report(
    values: tuple[float, ...] | list[float],
    *,
    rejected_count: int,
    elapsed_seconds: float,
    complete: bool,
    selection: Selection | None = None,
    intervals: tuple[int, ...] = (),
    adaptive: bool = True,
    bluetooth_modes: tuple[BluetoothMode, ...] = (),
) -> None:
    summary = summarize_measurements(values)
    lines = ["Final report:" if complete else "Partial report:"]
    if selection is None:
        lines.append("  devices: not resolved")
    else:
        for label, node in (
            ("speaker output", selection.speaker),
            ("headset output", selection.headset),
            ("microphone input", selection.mic),
        ):
            lines.append(f"  {label}: {node.description} [{node.name}]")
        if selection.open_mic is not None:
            lines.append(
                f"  Headset microphone: open ({selection.open_mic.description} [{selection.open_mic.name}])"
            )
        else:
            lines.append("  Headset microphone: closed")
        if bluetooth_modes:
            lines.append("  Bluetooth profile: " + " → ".join(mode.profile for mode in bluetooth_modes))
            lines.append("  Bluetooth codec: " + " → ".join(mode.codec for mode in bluetooth_modes))
        elif selection.headset.bluetooth is not None:
            lines.extend(("  Bluetooth profile: unknown", "  Bluetooth codec: unknown"))
    timing = "adaptive" if adaptive else "fixed"
    spacing = " → ".join(f"{frames * 1000 / SAMPLE_RATE:.1f}" for frames in intervals)
    lines.append(f"  beep intervals ({timing}): {spacing + ' ms' if spacing else 'not started'}")
    lines.append(f"  accepted: {len(values)}")
    lines.append(f"  rejected: {rejected_count}")
    lines.append(f"  elapsed: {elapsed_seconds:.1f} s")
    rows = (
        ("median", summary.median_milliseconds, True),
        ("min", summary.minimum_milliseconds, True),
        ("max", summary.maximum_milliseconds, True),
        ("population standard deviation", summary.standard_deviation_milliseconds, False),
    )
    for label, value, signed in rows:
        if value is None:
            text = "n/a"
        elif signed:
            text = f"{value:+.1f} ms"
        else:
            text = f"{value:.1f} ms"
        lines.append(f"  {label}: {text}")
    report_text = "\n".join(lines)
    print(report_text, flush=True)
    try:
        append_report_log(report_text)
    except Exception as exc:
        print(f"warning: could not append report log: {exc}", file=sys.stderr, flush=True)


def spawn_record(node_name: str, target: str, channels: int, *, discard: bool) -> subprocess.Popen[bytes]:
    command = ["pw-record", "--target", target, "--rate", str(SAMPLE_RATE), "--channels", str(channels)]
    if channels == CHANNELS:
        command += ["--channel-map", "stereo"]
    command += [
        "--format", "f32", "--latency", "100ms", "--properties",
        json.dumps({
            "node.name": node_name,
            "node.description": node_name,
            "node.dont-fallback": "true",
            "node.dont-reconnect": "true",
        }),
        "-",
    ]
    return subprocess.Popen(
        command, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL if discard else subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


def spawn_producer(node_name: str) -> subprocess.Popen[bytes]:
    command = [
        "pw-cat", "--playback", "--target", "0", "--rate", str(SAMPLE_RATE),
        "--channels", str(CHANNELS), "--channel-map", "stereo", "--format", "f32",
        "--latency", "100ms", "--properties",
        json.dumps({"node.name": node_name, "node.description": node_name}), "-",
    ]
    return subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def create_link(link: PlannedLink) -> None:
    result = subprocess.run(
        ["pw-link", link.out_endpoint, link.in_endpoint], check=False, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"pw-link failed for {link.out_endpoint} -> {link.in_endpoint}: {result.stderr.strip()}")


def disconnect_link(link: PlannedLink) -> None:
    subprocess.run(
        ["pw-link", "-d", link.out_endpoint, link.in_endpoint], check=False, capture_output=True, text=True
    )


def wait_for_graph(
    description: str,
    process: subprocess.Popen[bytes],
    errors: list[str],
    check: Callable[[Graph], str | None],
    timeout: float = LINK_WAIT_SECONDS,
) -> Graph:
    deadline = time.monotonic() + timeout
    detail = "not found"
    while time.monotonic() < deadline:
        check_errors(errors)
        if process.poll() is not None:
            raise RuntimeError(f"{description} process exited with code {process.returncode}")
        graph = load_graph()
        error = check(graph)
        if error is None:
            return graph
        detail = error
        time.sleep(POLL_SECONDS)
    raise RuntimeError(f"Timed out waiting for {description}: {detail}")


def stream_node_error(
    graph: Graph, name: str, required_ports: tuple[tuple[str, str], ...] | None
) -> str | None:
    matches = [node for node in graph.nodes if node.name == name]
    if len(matches) > 1:
        return f"Multiple PipeWire nodes named {name!r}"
    if len(matches) != 1:
        return f"Node {name!r} not found"
    node = matches[0]
    ports = [p for p in graph.ports if p.node_id == node.id]
    if required_ports is None:
        return None if ports else f"Node {name!r} has no ports"
    present = {(p.direction, p.name) for p in ports}
    return None if all(requirement in present for requirement in required_ports) else f"Node {name!r} ports incomplete"


def wait_for_preroll(reader: CaptureReader, errors: list[str]) -> None:
    target = int(round(PREROLL_SECONDS * SAMPLE_RATE))
    deadline = time.monotonic() + PREROLL_SECONDS + 4.0
    while time.monotonic() < deadline:
        check_errors(errors)
        if reader._process.poll() is not None:
            raise RuntimeError(f"Microphone capture process exited with code {reader._process.returncode}")
        if reader.frames >= target:
            return
        time.sleep(POLL_SECONDS)
    raise RuntimeError("Timed out waiting for microphone pre-roll")


def parse_pw_top_error_counts(text: str, names: set[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 9 or parts[-1] not in names:
            continue
        try:
            counts[parts[-1]] = int(parts[8])
        except ValueError:
            continue
    return counts


def read_xrun_counts(names: set[str]) -> dict[str, int] | None:
    if shutil.which("pw-top") is None:
        return None
    try:
        result = subprocess.run(
            ["pw-top", "-b", "-n", "1"], capture_output=True, text=True, timeout=2.0
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return parse_pw_top_error_counts(result.stdout, names)


def parse_pw_top_xruns(text: str, names: set[str]) -> list[tuple[str, int]]:
    counts = parse_pw_top_error_counts(text, names)
    return [(name, count) for name, count in counts.items() if count > 0]


def xrun_counter_changes(previous: dict[str, int], current: dict[str, int]) -> dict[str, tuple[int, int]]:
    return {
        name: (previous[name], count)
        for name, count in current.items()
        if name in previous and count != previous[name]
    }


def xrun_monitor_warning(names: set[str], counts: dict[str, int] | None) -> str | None:
    if counts is None:
        return "xrun monitoring unavailable; measurements are not marked xrun-clean"
    missing = sorted(names - set(counts))
    if missing:
        return f"xrun monitoring incomplete for {missing}; measurements are not marked xrun-clean"
    return None


def check_devices(graph: Graph, selection: Selection) -> None:
    require_selection(graph, selection)
    print("Selected PipeWire audio devices:")
    for label, node in (
        ("speaker output", selection.speaker),
        ("headset output", selection.headset),
        ("microphone input", selection.mic),
        ("open microphone input", selection.open_mic),
    ):
        if node is not None:
            print(f"  {label}: {node.description} [{node.name}] (ID {node.id})")
    speaker_ports = ports_for(graph, selection.speaker, "in", "speaker output")
    headset_ports = ports_for(graph, selection.headset, "in", "headset output")
    mic_ports = ports_for(graph, selection.mic, "out", "microphone input")
    print(f"  producer left -> {selection.speaker.name}: {', '.join(p.name for p in speaker_ports)}")
    print(f"  producer right -> {selection.headset.name}: {', '.join(p.name for p in headset_ports)}")
    print(f"  measurement capture <- {selection.mic.name}: {', '.join(p.name for p in mic_ports)}")
    if selection.open_mic is not None:
        open_mic_ports = ports_for(graph, selection.open_mic, "out", "open microphone input")
        print(f"  discard capture <- {selection.open_mic.name}: {', '.join(p.name for p in open_mic_ports)}")


def run_measurement(selection: Selection, fixed_interval: float | None = None) -> None:
    started = time.monotonic()
    pid = os.getpid()
    producer_name = f"latency-tone-producer-{pid}"
    capture_name = f"latency-measurement-mic-{pid}"
    open_mic_name = f"latency-open-mic-{pid}"
    errors: list[str] = []
    stop = threading.Event()
    arm = threading.Event()
    processes: list[subprocess.Popen[bytes]] = []
    threads: list[threading.Thread] = []
    created_links: list[PlannedLink] = []
    processor = CycleProcessor(fixed_interval)
    bluetooth_modes: list[BluetoothMode] = []
    interrupted = False
    measurement_error: Exception | None = None
    previous_sigint: Any = None

    def handle_sigint(signum: int, frame: Any) -> None:
        nonlocal interrupted
        interrupted = True

    def check_interrupted() -> None:
        if interrupted:
            raise MeasurementStopped

    def stream_failure(message: str) -> str:
        problem = selection_error(load_graph(), selection)
        if problem is None:
            return message
        return f"{message}; device disconnected: {problem}"

    def wait_for_startup_graph(
        description: str,
        process: subprocess.Popen[bytes],
        check: Callable[[Graph], str | None],
        *,
        timeout: float = LINK_WAIT_SECONDS,
    ) -> Graph:
        try:
            return wait_for_graph(description, process, errors, check, timeout=timeout)
        except RuntimeError as exc:
            raise RuntimeError(stream_failure(str(exc))) from exc

    def wait_for_startup_preroll(reader: CaptureReader) -> None:
        try:
            wait_for_preroll(reader, errors)
        except RuntimeError as exc:
            raise RuntimeError(stream_failure(str(exc))) from exc

    try:
        try:
            previous_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, handle_sigint)
        except (ValueError, OSError):
            previous_sigint = None

        try:
            check_interrupted()
            print(f"speaker: {selection.speaker.description} [{selection.speaker.name}]", flush=True)
            print(f"headset: {selection.headset.description} [{selection.headset.name}]", flush=True)
            print(f"mic: {selection.mic.description} [{selection.mic.name}]", flush=True)
            print(
                "One stereo PipeWire producer drives both outputs on the shared graph frame clock. "
                "Signed value is headset arrival minus speaker arrival; Ctrl+C stops.",
                flush=True,
            )
            check_interrupted()

            graph = load_graph()
            check_interrupted()
            require_selection(graph, selection)
            speaker_ports = ports_for(graph, selection.speaker, "in", "speaker output")
            check_interrupted()
            headset_ports = ports_for(graph, selection.headset, "in", "headset output")
            check_interrupted()
            mic_target = capture_target(selection.mic, "microphone input")
            check_interrupted()

            mic_process = spawn_record(capture_name, mic_target, CHANNELS, discard=False)
            processes.append(mic_process)
            check_interrupted()
            reader = CaptureReader(mic_process, errors, stop)
            thread = threading.Thread(target=reader.run, name="latency-capture", daemon=True)
            thread.start()
            threads.append(thread)
            check_interrupted()
            graph = wait_for_startup_graph("microphone stream", mic_process,
                lambda g: stream_node_error(g, capture_name, None), timeout=NODE_WAIT_SECONDS)
            check_interrupted()
            mic_stream = find_node(graph, capture_name)

            def mic_route(active: bool) -> Callable[[Graph], str | None]:
                return lambda g: capture_link_error(
                    g, mic_stream.id, role="Microphone capture",
                    require_active=active, source=selection.mic,
                )

            wait_for_startup_graph("microphone capture route", mic_process, mic_route(False))
            check_interrupted()
            wait_for_startup_preroll(reader)
            check_interrupted()
            wait_for_startup_graph("active microphone capture route", mic_process, mic_route(True))
            check_interrupted()

            open_mic_stream: Node | None = None
            open_mic_process: subprocess.Popen[bytes] | None = None
            if selection.open_mic is not None:
                check_interrupted()
                open_mic = selection.open_mic
                open_mic_target = capture_target(open_mic, "open microphone input")
                open_mic_process = spawn_record(open_mic_name, open_mic_target, 1, discard=True)
                processes.append(open_mic_process)
                check_interrupted()
                graph = wait_for_startup_graph("open microphone stream", open_mic_process,
                    lambda g: stream_node_error(g, open_mic_name, None), timeout=NODE_WAIT_SECONDS)
                check_interrupted()
                open_mic_stream = find_node(graph, open_mic_name)
                wait_for_startup_graph("active open microphone route", open_mic_process,
                    lambda g: capture_link_error(
                        g, open_mic_stream.id, role="Open microphone capture",
                        require_active=True, source=open_mic,
                    ))
                check_interrupted()
                print(f"open mic: {open_mic.description} "
                      f"[{open_mic.name}] active, input discarded", flush=True)

            check_interrupted()
            producer_process = spawn_producer(producer_name)
            processes.append(producer_process)
            check_interrupted()
            writer_thread = threading.Thread(
                target=playback_loop, args=(producer_process, errors, stop, arm, processor.clock),
                name="latency-playback", daemon=True,
            )
            writer_thread.start()
            threads.append(writer_thread)
            check_interrupted()
            graph = wait_for_startup_graph("tone producer stream", producer_process,
                lambda g: stream_node_error(g, producer_name, (("out", "output_FL"), ("out", "output_FR"))),
                timeout=NODE_WAIT_SECONDS)
            check_interrupted()
            producer_node, plan = build_plan(
                graph, producer_name, selection.speaker, speaker_ports, selection.headset, headset_ports
            )
            check_interrupted()
            for link in plan:
                check_interrupted()
                create_link(link)
                created_links.append(link)
            check_interrupted()

            def playback_route(active: bool) -> Callable[[Graph], str | None]:
                return lambda g: playback_link_error(g, producer_node.id, plan, require_active=active)

            wait_for_startup_graph("playback routes", producer_process, playback_route(False))
            check_interrupted()
            active_graph = wait_for_startup_graph("active playback routes", producer_process, playback_route(True))
            observe_bluetooth(active_graph, selection.headset, bluetooth_modes)
            check_interrupted()

            xrun_names = {
                producer_name, capture_name, selection.speaker.name,
                selection.headset.name, selection.mic.name,
            }
            if selection.open_mic is not None:
                xrun_names.update({open_mic_name, selection.open_mic.name})
            previous_xruns: dict[str, int] | None = None
            xrun_warnings: set[str] = set()

            def warn_xrun(message: str) -> None:
                if message not in xrun_warnings:
                    print(f"warning: {message}", flush=True)
                    xrun_warnings.add(message)

            initial_counts = read_xrun_counts(xrun_names)
            check_interrupted()
            baseline_warning = xrun_monitor_warning(xrun_names, initial_counts)
            if baseline_warning is not None:
                warn_xrun(baseline_warning)
            if initial_counts is not None:
                previous_xruns = dict(initial_counts)

            def validate_window() -> str | None:
                nonlocal previous_xruns
                graph_now = load_graph()
                require_selection(graph_now, selection)
                checks = [
                    playback_route(True)(graph_now),
                    mic_route(True)(graph_now),
                ]
                if open_mic_stream is not None:
                    open_mic = selection.open_mic
                    assert open_mic is not None
                    checks.append(capture_link_error(
                        graph_now, open_mic_stream.id, role="Open microphone capture",
                        require_active=True, source=open_mic,
                    ))
                for error in checks:
                    if error is not None:
                        return error
                observe_bluetooth(graph_now, selection.headset, bluetooth_modes)
                counts = read_xrun_counts(xrun_names)
                warning = xrun_monitor_warning(xrun_names, counts)
                if warning is not None:
                    warn_xrun(warning)
                if counts is not None:
                    if previous_xruns is None:
                        previous_xruns = dict(counts)
                    else:
                        changed = xrun_counter_changes(previous_xruns, counts)
                        previous_xruns.update(counts)
                        if changed:
                            raise RuntimeError(f"aborting: reported xrun counter changed: {changed}")
                return None

            check_interrupted()
            for chunk in reader.drain():
                check_interrupted()
                processor.add_capture(chunk)
            check_interrupted()
            processor.set_origin_frame(reader.frames)
            check_interrupted()
            arm.set()

            while not interrupted:
                time.sleep(POLL_SECONDS)
                if interrupted:
                    break
                if errors:
                    raise RuntimeError(stream_failure(errors[0]))
                for process, label in ((producer_process, "Playback producer"), (mic_process, "Microphone capture")):
                    if process.poll() is not None:
                        raise RuntimeError(stream_failure(f"{label} exited with code {process.returncode}"))
                if selection.open_mic is not None and (open_mic_process is None or open_mic_process.poll() is not None):
                    raise RuntimeError(stream_failure("Open microphone capture exited"))
                now = time.monotonic()
                if now - reader.last_push > MAX_CAPTURE_STALL_SECONDS:
                    raise RuntimeError(stream_failure("Capture stream stalled"))
                for chunk in reader.drain():
                    processor.add_capture(chunk)
                if interrupted:
                    break
                outcomes = processor.process(validate_window)
                if interrupted:
                    break
                for outcome in outcomes:
                    print_outcome(outcome)
                if processor.complete:
                    break
        except (KeyboardInterrupt, MeasurementStopped):
            interrupted = True
        except Exception as exc:
            if not interrupted:
                measurement_error = exc
        finally:
            elapsed_seconds = time.monotonic() - started

            def cleanup_warning(step: str, exc: Exception) -> None:
                print(f"warning: cleanup failed during {step}: {exc}", file=sys.stderr, flush=True)

            def attempt(step: str, action: Callable[..., Any], *args: Any) -> None:
                try:
                    action(*args)
                except Exception as exc:
                    cleanup_warning(step, exc)
            stop.set()
            for link in created_links:
                try:
                    disconnect_link(link)
                except Exception as exc:
                    print(
                        f"warning: could not disconnect {link.out_endpoint} -> {link.in_endpoint}: {exc}",
                        file=sys.stderr, flush=True,
                    )
            for process in processes:
                try:
                    running = process.poll() is None
                except Exception as exc:
                    cleanup_warning("poll", exc)
                    running = True
                if running:
                    attempt("terminate", process.terminate)
            for process in processes:
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    attempt("kill", process.kill)
                    attempt("wait after kill", process.wait, 2.0)
                except Exception as exc:
                    cleanup_warning("wait", exc)
            for thread in threads:
                attempt("join", thread.join, 2.0)
            for process in processes:
                for stream in (process.stdin, process.stdout):
                    if stream is not None:
                        attempt("close", stream.close)
        print_report(
            processor.values,
            rejected_count=processor.rejected_count,
            elapsed_seconds=elapsed_seconds,
            complete=processor.complete and not interrupted and measurement_error is None,
            selection=selection,
            intervals=tuple(processor.clock.intervals),
            adaptive=processor.adaptive,
            bluetooth_modes=tuple(bluetooth_modes),
        )
        if measurement_error is not None:
            print(f"error: {measurement_error}", file=sys.stderr, flush=True)
            raise measurement_error
    finally:
        if previous_sigint is not None:
            try:
                signal.signal(signal.SIGINT, previous_sigint)
            except (ValueError, OSError):
                pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure acoustic arrival difference between two audio outputs using a microphone."
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List PipeWire audio outputs and inputs with IDs, node names and descriptions",
    )
    parser.add_argument("--speaker", metavar="OUTPUT", help="Speaker output device by numeric ID or exact node name")
    parser.add_argument("--headset", metavar="OUTPUT", help="Headset output device by numeric ID or exact node name")
    parser.add_argument("--mic", metavar="INPUT", help="Microphone input device by numeric ID or exact node name")
    parser.add_argument(
        "--open-mic", metavar="INPUT",
        help="Optional microphone input to keep open and discard without saving",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Resolve selected devices and planned routes without opening streams",
    )
    parser.add_argument("--interval", type=float, metavar="SECONDS",
                        help="Fixed seconds between beeps (0.25 to 10); default: adaptive")
    args = parser.parse_args()
    if args.interval is not None and not MIN_INTERVAL_SECONDS <= args.interval <= 10:
        parser.error("--interval must be between 0.25 and 10 seconds")
    if args.list:
        print_audio_nodes(load_graph().nodes)
        return
    missing = [
        f"--{name}" for name in ("speaker", "headset", "mic")
        if getattr(args, name) is None
    ]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    if args.check:
        graph = load_graph()
        selection = resolve_devices(
            graph.nodes, speaker=args.speaker, headset=args.headset,
            mic=args.mic, open_mic=args.open_mic,
        )
        check_devices(graph, selection)
        return
    started = time.monotonic()
    try:
        graph = load_graph()
        selection = resolve_devices(
            graph.nodes, speaker=args.speaker, headset=args.headset,
            mic=args.mic, open_mic=args.open_mic,
        )
    except KeyboardInterrupt:
        print_report(
            (),
            rejected_count=0,
            elapsed_seconds=time.monotonic() - started,
            complete=False,
            adaptive=args.interval is None,
        )
        return
    run_measurement(selection, args.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
