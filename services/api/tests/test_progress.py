# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The progress of a computation: from the engine, through a pipe, to closed metrics."""

import asyncio
import io
import json
import pathlib
import re
import sys
from typing import Any

from prometheus_client import generate_latest

import make_fixtures
from civiqhub_selene.observe import Event, Recorder, observing
from selene_api.adapters import InstanceLimits
from selene_api.adapters.coclustering_single import CoclusteringSingleV1
from selene_api.metrics import Metrics
from selene_api.progress import (
    MAX_LINE_BYTES,
    QUANTITIES,
    STAGES,
    ProgressMetrics,
    ProgressWriter,
    shape_class,
    size_class,
)
from selene_api.runner import ProcessRunner

WIDE = InstanceLimits(max_voters=20_000, max_items=5_000, max_cells=2_000_000, max_work=10**13)


def reference_task() -> dict[str, Any]:
    submission = make_fixtures.reference_submission()
    return CoclusteringSingleV1().prepare(json.dumps(submission).encode(), WIDE).worker_input()


def text_of(metrics: Metrics) -> str:
    return generate_latest(metrics.registry).decode()


def sample(text: str, name: str, **labels: str) -> float:
    """Return the value of one sample, or 0 when it is absent."""
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        head, _, value = line.rpartition(" ")
        if head.split("{")[0] != name:
            continue
        found = dict(re.findall(r'(\w+)="([^"]*)"', head))
        if all(found.get(key) == wanted for key, wanted in labels.items()):
            return float(value)
    return 0.0


def engine_lines() -> list[bytes]:
    """The progress lines the computation process writes for the reference task."""
    task = reference_task()
    recorder = Recorder()
    with observing(recorder):
        CoclusteringSingleV1().compute(task["payload"])
    stream = io.BytesIO()
    writer = ProgressWriter(stream)
    for event in recorder.events:
        writer(event)
    return [line for line in stream.getvalue().split(b"\n") if line]


def test_classes_of_shape_and_size_are_closed() -> None:
    assert shape_class(1, 1) == "1-2x1-2"
    assert shape_class(3, 9) == "3-4x9+"
    assert shape_class(8, 5) == "5-8x5-8"
    assert [size_class(n) for n in (0, 999, 1000, 10**5, 10**6, 10**9)] == [
        "<1k",
        "<1k",
        "1k-10k",
        "100k-1M",
        ">=1M",
        ">=1M",
    ]
    shapes = {shape_class(q, b) for q in range(1, 40) for b in range(1, 40)}
    assert len(shapes) == 16


def test_the_events_of_a_computation_fill_the_metrics() -> None:
    metrics = Metrics()
    progress = ProgressMetrics(metrics, clock=lambda: 1_700_000_000.0)
    progress.begin("coclustering.single")
    lines = engine_lines()
    run_started = json.loads(lines[0])
    for line in lines[: len(lines) // 2]:
        progress.line(line)
    text = text_of(metrics)
    assert (
        sample(text, "selene_compute_current", quantity="n_groups")
        == run_started["facts"]["n_groups"]
    )
    assert sample(text, "selene_compute_current", quantity="n_cells") > 0
    assert sample(text, "selene_compute_current", quantity="started_at_seconds") == 1.7e9
    assert sum(sample(text, "selene_compute_current_stage", stage=s) for s in STAGES) == 1
    for line in lines[len(lines) // 2 :]:
        progress.line(line)
    progress.end()
    text = text_of(metrics)
    model = "latent_block_model"
    shape = shape_class(run_started["facts"]["n_groups"], run_started["facts"]["n_blocks"])
    size = size_class(run_started["facts"]["n_cells"])
    assert sample(text, "selene_compute_runs_total", model=model, shape=shape, size=size) == 1
    iterations = sum(1 for line in lines if json.loads(line)["kind"] == "iteration")
    assert sample(text, "selene_compute_iterations_total", model=model) == iterations
    assert (
        sample(text, "selene_compute_iteration_seconds_count", model=model, shape=shape, size=size)
        == iterations
    )
    starts = run_started["facts"]["n_starts"]
    assert (
        sum(
            sample(text, "selene_compute_starts_total", model=model, converged=flag)
            for flag in ("true", "false")
        )
        == starts
    )
    for stage in ("run", "initialization", "finish"):
        assert sample(text, "selene_compute_stage_seconds_count", model=model, stage=stage) >= 1
    assert sample(text, "selene_compute_inner_loop_iterations_count", loop="latent_normal_em") > 0
    for quantity in QUANTITIES:
        assert sample(text, "selene_compute_current", quantity=quantity) == 0
    assert sum(sample(text, "selene_compute_current_stage", stage=s) for s in STAGES) == 0
    assert progress.dropped == 0


def test_each_stage_names_its_function_and_its_cost() -> None:
    metrics = Metrics()
    progress = ProgressMetrics(metrics)
    progress.begin("coclustering.single")
    for line in engine_lines():
        progress.line(line)
    infos = [
        dict(re.findall(r'(\w+)="([^"]*)"', line))
        for line in text_of(metrics).splitlines()
        if line.startswith("selene_compute_stage_info{")
    ]
    by_stage = {info["stage"]: info for info in infos}
    assert by_stage["iteration"]["function"] == (
        "civiqhub_selene.blocks.single.LatentBlockModel._step"
    )
    assert by_stage["iteration"]["complexity"].startswith("O(M·P·S·Q·L)")
    assert by_stage["latent_normal_em"]["model"] == "any"
    assert len(infos) == len({(info["model"], info["stage"]) for info in infos})


def test_progress_lines_are_not_trusted() -> None:
    metrics = Metrics()
    progress = ProgressMetrics(metrics)
    progress.begin("coclustering.single")
    hostile = [
        b"not json",
        b"[1, 2]",
        b'{"kind": "boom"}',
        b"{" + b" " * MAX_LINE_BYTES + b"}",
        json.dumps(
            {"kind": "run_started", "facts": {"method": "voter-alice", "n_groups": "x"}}
        ).encode(),
        json.dumps(
            {
                "kind": "stage_ended",
                "stage": "job_abc",
                "function": "os.system",
                "elapsed_seconds": -1,
                "facts": {},
            }
        ).encode(),
        json.dumps(
            {
                "kind": "iteration",
                "stage": "iteration",
                "function": "os.system",
                "complexity": "rm -rf",
                "iteration": "x",
                "elapsed_seconds": "slow",
            }
        ).encode(),
    ]
    for line in hostile:
        progress.line(line)
    text = text_of(metrics)
    assert progress.dropped == 4
    for forbidden in ("voter-alice", "job_abc", "os.system", "rm -rf", "boom"):
        assert forbidden not in text
    assert sample(text, "selene_compute_runs_total", model="other") == 1


def test_the_writer_drops_a_long_event_and_survives_a_broken_pipe() -> None:
    stream = io.BytesIO()
    writer = ProgressWriter(stream)
    writer(Event("run_started", "run", "f", facts={"big": "x" * MAX_LINE_BYTES}))
    writer(Event("run_ended", "run", "f"))
    assert stream.getvalue().count(b"\n") == 1

    class Broken(io.RawIOBase):
        def writable(self) -> bool:
            return True

        def write(self, data: Any) -> int:
            raise BrokenPipeError

    broken = ProgressWriter(Broken())  # type: ignore[arg-type]
    broken(Event("run_ended", "run", "f"))
    broken(Event("run_ended", "run", "f"))


def test_without_a_pipe_the_process_writes_no_progress() -> None:
    assert ProgressWriter.from_environment({}) is None
    assert ProgressWriter.from_environment({"SELENE_WORKER_PROGRESS_FD": "x"}) is None


def test_the_runner_reads_the_progress_and_returns_the_same_result() -> None:
    task = reference_task()
    alone = asyncio.run(ProcessRunner(max_result_bytes=10**7).run(task, timeout=120))
    metrics = Metrics()
    runner = ProcessRunner(max_result_bytes=10**7)
    runner.progress = ProgressMetrics(metrics)
    watched = asyncio.run(runner.run(task, timeout=120))
    assert watched.error_code is None
    assert watched.result == alone.result
    text = text_of(metrics)
    assert sample(text, "selene_compute_runs_total", model="latent_block_model") == 1
    assert sample(text, "selene_compute_iterations_total", model="latent_block_model") > 0
    assert sample(text, "selene_compute_current", quantity="n_groups") == 0
    assert runner.progress.dropped == 0


class Lines:
    """A sink that keeps what the runner hands it."""

    def __init__(self) -> None:
        self.kinds: list[str] = []
        self.lines: list[bytes] = []
        self.ended = 0

    def begin(self, kind: str) -> None:
        self.kinds.append(kind)

    def line(self, raw: bytes) -> None:
        self.lines.append(raw)
        if raw == b"raise":
            raise RuntimeError("a broken sink")

    def end(self) -> None:
        self.ended += 1


def script(tmp_path: pathlib.Path, body: str) -> list[str]:
    path = tmp_path / "fake_worker.py"
    path.write_text(body, encoding="utf-8")
    return [sys.executable, str(path)]


def test_an_overlong_or_failing_line_never_changes_the_outcome(tmp_path: pathlib.Path) -> None:
    body = (
        "import json, os, sys\n"
        "pipe = os.fdopen(int(os.environ['SELENE_WORKER_PROGRESS_FD']), 'wb')\n"
        f"pipe.write(b'first\\n' + b'y' * {MAX_LINE_BYTES * 40} + b'\\nraise\\nlast\\n')\n"
        "pipe.close()\n"
        "sys.stdin.read()\n"
        "sys.stdout.write(json.dumps({'outcome': 'result', 'result': {'ok': True}}))\n"
    )
    runner = ProcessRunner(max_result_bytes=1000, command=script(tmp_path, body))
    sink = Lines()
    runner.progress = sink
    outcome = asyncio.run(runner.run({"kind": "k"}, timeout=30))
    assert outcome.result == {"ok": True}
    assert sink.kinds == ["k"]
    assert sink.lines == [b"first", b"raise", b"last"]
    assert sink.ended == 1


def test_a_stopped_process_still_ends_its_progress(tmp_path: pathlib.Path) -> None:
    body = (
        "import os, time\n"
        "pipe = os.fdopen(int(os.environ['SELENE_WORKER_PROGRESS_FD']), 'wb', buffering=0)\n"
        "pipe.write(b'step\\n')\n"
        "time.sleep(600)\n"
    )
    runner = ProcessRunner(
        max_result_bytes=1000, kill_grace_seconds=0.5, command=script(tmp_path, body)
    )
    sink = Lines()
    runner.progress = sink
    outcome = asyncio.run(runner.run({"kind": "k"}, timeout=2))
    assert outcome.error_code == "timeout"
    assert sink.lines == [b"step"]
    assert sink.ended == 1
