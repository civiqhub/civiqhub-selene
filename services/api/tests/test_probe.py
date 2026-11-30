# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The active probe replays contract v1 and says it in metrics with closed labels."""

import ast
import hashlib
import json
import pathlib
import subprocess
import sys
import threading
import urllib.request
from typing import Any

import pytest
from prometheus_client import generate_latest

import selene_contract
import selene_probe
from servicetest import TOKEN, free_port, running_server

PROBE = pathlib.Path(selene_probe.__file__)


def passed(*names: str) -> list[dict[str, Any]]:
    return [{"name": name, "passed": True} for name in names]


def exposition(metrics: selene_probe.ProbeMetrics) -> str:
    return generate_latest(metrics.registry).decode()


def sample(text: str, name: str) -> float:
    """The value of the one sample ``name`` (with its labels) of an exposition."""
    values = [line.rsplit(" ", 1)[1] for line in text.splitlines() if line.startswith(name + " ")]
    assert len(values) == 1, (name, values)
    return float(values[0])


class FakeClient:
    """Answers ``GET /v1/service`` with a given capacity, or not at all."""

    def __init__(self, accepting: bool | None) -> None:
        self.accepting = accepting

    def service(self) -> selene_contract.HTTPResult:
        if self.accepting is None:
            raise ConnectionRefusedError
        return selene_contract.HTTPResult(200, {}, {"capacity": {"accepting": self.accepting}})


def probe_with(
    accepting: bool | None, checks: list[dict[str, Any]]
) -> tuple[selene_probe.Probe, selene_probe.ProbeMetrics, list[int]]:
    calls: list[int] = []

    def check(_client: object, *, wait_timeout: float) -> list[dict[str, Any]]:
        calls.append(1)
        return checks

    metrics = selene_probe.ProbeMetrics({"coclustering-single-1": "sha256:" + "0" * 64})
    probe = selene_probe.Probe(
        FakeClient(accepting),  # type: ignore[arg-type]
        metrics,
        check=check,
        clock=lambda: 1_700_000_000.0,
    )
    return probe, metrics, calls


def test_the_probe_imports_the_standard_library_the_client_and_prometheus_only() -> None:
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert imported - sys.stdlib_module_names == {"prometheus_client", "selene_contract"}


def test_the_checks_are_the_checks_of_the_suite() -> None:
    source = pathlib.Path(selene_contract.__file__).read_text(encoding="utf-8")
    steps = {
        node.args[0].value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "step"
        and isinstance(node.args[0], ast.Constant)
    }
    assert set(selene_probe.CHECKS) == steps
    assert set(selene_probe.REFERENCES.values()) <= steps


class TestReferenceFingerprints:
    def test_the_manifest_pins_every_reference(self) -> None:
        lines = selene_probe.REFERENCE_MANIFEST.read_text(encoding="ascii").splitlines()
        pinned = {path.split("/")[0]: "sha256:" + digest for digest, path in map(str.split, lines)}
        assert pinned == selene_probe.reference_fingerprints(), (
            "a reference result changed: if the change is wanted, update "
            "services/api/contract/fixtures/v1/references.sha256 with sha256sum"
        )

    def test_a_fingerprint_is_the_sha256_of_the_expected_file(self, tmp_path: pathlib.Path) -> None:
        for name in selene_probe.REFERENCES:
            (tmp_path / name).mkdir()
            (tmp_path / name / "reference.expected.json").write_bytes(name.encode())
        found = selene_probe.reference_fingerprints(tmp_path)
        assert found == {
            name: "sha256:" + hashlib.sha256(name.encode()).hexdigest()
            for name in selene_probe.REFERENCES
        }


class TestClassify:
    def test_every_check_passed(self) -> None:
        assert selene_probe.classify(passed("probes", "computation")) == "passed"

    def test_a_refusal_as_busy_is_not_a_failure(self) -> None:
        checks = [
            *passed("probes"),
            {"name": "computation", "passed": False, "problem": "submission answered 503 (busy)"},
        ]
        assert selene_probe.classify(checks) == "busy"

    def test_busy_with_a_deletion_left_behind_is_still_busy(self) -> None:
        checks = [
            {"name": "computation", "passed": False, "problem": "submission answered 503 (busy)"},
            {"name": "deletion", "passed": False, "problem": "DELETE answered 404"},
        ]
        assert selene_probe.classify(checks) == "busy"

    def test_another_failure_is_a_failure(self) -> None:
        checks = [
            {"name": "computation", "passed": False, "problem": "submission answered 503 (busy)"},
            {"name": "service-info", "passed": False, "problem": "not contract v1"},
        ]
        assert selene_probe.classify(checks) == "failed"
        assert selene_probe.classify([{"name": "deletion", "passed": False}]) == "failed"


class TestRun:
    def test_a_passed_run_sets_every_signal(self) -> None:
        probe, metrics, calls = probe_with(True, passed(*selene_probe.CHECKS))
        assert probe.run_once().outcome == "passed"
        assert calls == [1]
        text = exposition(metrics)
        assert sample(text, "selene_probe_contract_ok") == 1
        assert sample(text, 'selene_probe_runs_total{outcome="passed"}') == 1
        assert sample(text, 'selene_probe_check_passed{check="computation"}') == 1
        assert sample(text, 'selene_probe_reference_match{reference="coclustering-single-2"}') == 1
        assert sample(text, "selene_probe_last_success_timestamp_seconds") == 1_700_000_000
        assert sample(text, "selene_probe_last_completed_timestamp_seconds") == 1_700_000_000

    def test_a_failed_reference_is_said_by_its_name(self) -> None:
        checks = [
            *passed("probes", "computation"),
            {"name": "computation-scales", "passed": False, "problem": "group_index differs"},
        ]
        probe, metrics, _ = probe_with(True, checks)
        assert probe.run_once().outcome == "failed"
        text = exposition(metrics)
        assert sample(text, "selene_probe_contract_ok") == 0
        assert sample(text, 'selene_probe_reference_match{reference="coclustering-single-1"}') == 1
        assert sample(text, 'selene_probe_reference_match{reference="coclustering-single-2"}') == 0
        assert sample(text, "selene_probe_last_success_timestamp_seconds") == 0

    @pytest.mark.parametrize(("accepting", "outcome"), [(False, "busy"), (None, "unreachable")])
    def test_no_suite_when_busy_or_unreachable(self, accepting: bool | None, outcome: str) -> None:
        probe, metrics, calls = probe_with(accepting, passed("probes"))
        assert probe.run_once().outcome == outcome
        assert calls == []
        text = exposition(metrics)
        assert sample(text, f'selene_probe_runs_total{{outcome="{outcome}"}}') == 1
        assert sample(text, "selene_probe_last_run_timestamp_seconds") == 1_700_000_000
        assert sample(text, "selene_probe_last_completed_timestamp_seconds") == 0
        assert "selene_probe_contract_ok 0.0" in text

    def test_every_label_value_is_closed(self) -> None:
        probe, metrics, _ = probe_with(True, passed(*selene_probe.CHECKS))
        probe.run_once()
        allowed = (
            set(selene_probe.CHECKS) | set(selene_probe.REFERENCES) | set(selene_probe.OUTCOMES)
        )
        for line in exposition(metrics).splitlines():
            if line.startswith("selene_probe_") and "{" in line and "_info{" not in line:
                labels = line[line.index("{") + 1 : line.index("}")]
                for pair in labels.split(","):
                    assert pair.split("=", 1)[1].strip('"') in allowed, line

    def test_the_log_names_failed_checks_only(self, caplog: pytest.LogCaptureFixture) -> None:
        checks = [
            *passed("probes"),
            {"name": "computation", "passed": False, "problem": "group_index differs"},
        ]
        probe, _, _ = probe_with(True, checks)
        with caplog.at_level("INFO", logger="selene_probe"):
            probe.run_once()
        record = json.loads(caplog.records[-1].getMessage())
        assert record["outcome"] == "failed"
        assert record["failed"] == [{"check": "computation", "problem": "group_index differs"}]

    def test_run_forever_retries_sooner_when_busy_and_stops(self) -> None:
        probe, metrics, _ = probe_with(False, [])
        stop = threading.Event()
        waits: list[float] = []

        class Recording(threading.Event):
            def wait(self, timeout: float | None = None) -> bool:
                waits.append(timeout or 0.0)
                stop.set()
                return True

            def is_set(self) -> bool:
                return stop.is_set()

        probe.run_forever(Recording(), interval=900, busy_retry=60)
        assert waits == [60]
        assert sample(exposition(metrics), "selene_probe_interval_seconds") == 900


def test_the_probe_passes_against_a_real_server(tmp_path: pathlib.Path) -> None:
    with running_server(tmp_path) as server:
        metrics = selene_probe.ProbeMetrics(selene_probe.reference_fingerprints())
        probe = selene_probe.Probe(server.client(), metrics, wait_timeout=120)
        report = probe.run_once()
        assert report.outcome == "passed", report.as_log()
        text = exposition(metrics)
        assert sample(text, "selene_probe_contract_ok") == 1
        for reference in selene_probe.REFERENCES:
            name = f'selene_probe_reference_match{{reference="{reference}"}}'
            assert sample(text, name) == 1
        assert server.client().service().body["capacity"]["running"] == 0


def test_the_command_serves_its_metrics_and_stops_on_sigterm(tmp_path: pathlib.Path) -> None:
    with running_server(tmp_path) as server:
        token = tmp_path / "probe-token"
        token.write_text(TOKEN + "\n", encoding="ascii")
        port = free_port()
        process = subprocess.Popen(
            [
                sys.executable,
                str(PROBE),
                "--url",
                server.url,
                "--allow-insecure-http",
                "--token-file",
                str(token),
                "--metrics-host",
                "127.0.0.1",
                "--metrics-port",
                str(port),
                "--timeout",
                "120",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            assert process.stdout is not None
            events = []
            for line in process.stdout:
                events.append(json.loads(line))
                if events[-1]["event"] == "probe_run":
                    break
            assert events[0]["event"] == "probe_started"
            assert events[0]["references"] == selene_probe.reference_fingerprints()
            assert events[-1]["outcome"] == "passed", events[-1]
            address = f"http://127.0.0.1:{port}/metrics"
            with urllib.request.urlopen(address, timeout=10) as answer:
                text = answer.read().decode()
            assert sample(text, "selene_probe_contract_ok") == 1
            assert TOKEN not in text
            process.terminate()
            assert process.wait(timeout=30) == 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdout is not None:
                process.stdout.close()


def test_once_prints_the_report_and_says_it_in_its_status(tmp_path: pathlib.Path) -> None:
    with running_server(tmp_path) as server:
        token = tmp_path / "probe-token"
        token.write_text(TOKEN + "\n", encoding="ascii")
        command = [
            sys.executable,
            str(PROBE),
            "--url",
            server.url,
            "--allow-insecure-http",
            "--token-file",
            str(token),
            "--once",
        ]
        answer = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
        assert answer.returncode == 0, answer.stdout + answer.stderr
        report = json.loads(answer.stdout[answer.stdout.index("{\n") :])
        assert report["outcome"] == "passed"
        token.write_text("wrong-token-" + "x" * 40 + "\n", encoding="ascii")
        answer = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
        assert answer.returncode == 1
