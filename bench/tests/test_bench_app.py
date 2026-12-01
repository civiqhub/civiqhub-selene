# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The application serves one shared snapshot, its stream and the UI, with strict headers."""

import json
import pathlib
import threading
import time
import urllib.error
import urllib.request

import anyio
import pytest
import uvicorn

from benchdata import DEV, NOW, STAGING, healthy, merge
from selene_bench.anatomy import ANATOMY_QUERIES, RANGES
from selene_bench.app import SECURITY_HEADERS, STATIC, Hub, create_app
from selene_bench.checks import QUERIES
from selene_bench.prometheus import PrometheusError, Sample, Series
from selene_bench.snapshot import Auditor


class FakeClient:
    def __init__(self, results: dict[str, list[Sample]], fail: bool = False) -> None:
        self.results = results
        self.fail = fail
        self.calls: list[str] = []
        self.ranges: dict[str, list[Series]] | None = None

    def query(self, expression: str, *, at: float | None = None) -> list[Sample]:
        self.calls.append(expression)
        if self.fail:
            raise PrometheusError("Prometheus unreachable: URLError")
        name = next(k for k, v in {**ANATOMY_QUERIES, **QUERIES}.items() if v == expression)
        return self.results.get(name, [])

    def query_range(
        self, expression: str, *, start: float, end: float, step: float
    ) -> list[Series]:
        self.calls.append(expression)
        if self.fail or self.ranges is None:
            raise PrometheusError("Prometheus answered 404")
        name = next(k for k, v in RANGES.items() if v == expression)
        return self.ranges.get(name, [])


def auditor(fail: bool = False) -> tuple[Auditor, FakeClient]:
    client = FakeClient(merge(healthy(DEV), healthy(STAGING)), fail)
    return Auditor(client, [DEV, STAGING], clock=lambda: NOW), client


def test_the_auditor_sends_each_query_once() -> None:
    audit, client = auditor()
    report = audit.run()
    assert len(client.calls) == len(QUERIES) + len(ANATOMY_QUERIES) + len(RANGES)
    assert report["status"] == "pass"
    assert report["prometheus"] == "up"
    assert [e["name"] for e in report["environments"]] == ["dev", "staging"]


def test_an_unreachable_prometheus_is_unknown_not_pass() -> None:
    report = auditor(fail=True)[0].run()
    assert report["prometheus"] == "unreachable"
    assert report["status"] == "unknown"
    assert len(report["failed_queries"]) == len(QUERIES)


class Running:
    """The application under a real Uvicorn on a free loopback port, lifespan included."""

    def __init__(self, fail: bool = False) -> None:
        audit, self.client = auditor(fail)
        config = uvicorn.Config(
            create_app(audit, refresh_seconds=3600),
            host="127.0.0.1",
            port=0,
            log_config=None,
            access_log=False,
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "Running":
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            assert time.monotonic() < deadline, "the server did not start"
            time.sleep(0.01)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        while self.status("/readyz") != 200:
            assert time.monotonic() < deadline, "no snapshot"
            time.sleep(0.01)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)

    def status(self, path: str) -> int:
        try:
            with urllib.request.urlopen(self.url + path, timeout=5) as answer:
                return int(answer.status)
        except urllib.error.HTTPError as error:
            with error:
                return int(error.code)

    def get(self, path: str) -> tuple[dict[str, str], bytes]:
        with urllib.request.urlopen(self.url + path, timeout=5) as answer:
            return {k.lower(): v for k, v in answer.headers.items()}, answer.read()


def test_snapshot_ui_and_headers() -> None:
    with Running() as app:
        headers, body = app.get("/api/snapshot")
        assert json.loads(body)["status"] == "pass"
        assert headers["cache-control"] == "no-store"
        for name, value in SECURITY_HEADERS.items():
            assert headers[name] == value
        headers, body = app.get("/")
        assert b"SELENE bench" in body
        assert headers["content-security-policy"].startswith("default-src 'none'")
        assert app.status("/static/app.js") == 200
        assert app.status("/static/../app.py") == 404
        assert json.loads(app.get("/healthz")[1]) == {"status": "ok"}


def test_the_poller_survives_an_unreachable_prometheus() -> None:
    with Running(fail=True) as app:
        assert json.loads(app.get("/api/snapshot")[1])["prometheus"] == "unreachable"
    assert app.client.calls


def test_the_hub_wakes_waiters() -> None:
    async def scenario() -> list[int]:
        hub = Hub()
        seen: list[int] = []

        async def wait() -> None:
            seen.append(await hub.next(0, 5))

        async with anyio.create_task_group() as group:
            group.start_soon(wait)
            await anyio.sleep(0.01)
            hub.publish({"status": "pass"})
        seen.append(await hub.next(0, 0.01))
        seen.append(await hub.next(1, 0.01))
        return seen

    assert anyio.run(scenario) == [1, 1, 1]


def test_the_stream_sends_the_snapshot() -> None:
    with Running() as app, urllib.request.urlopen(app.url + "/api/stream", timeout=10) as answer:
        assert answer.headers["content-type"].startswith("text/event-stream")
        for raw in answer:
            line = raw.decode().rstrip("\n")
            if line.startswith("data: "):
                assert json.loads(line[6:])["status"] == "pass"
                break
        else:
            pytest.fail("no snapshot event")


@pytest.mark.parametrize("name", ["index.html", "app.js", "style.css"])
def test_the_ui_loads_nothing_from_elsewhere(name: str) -> None:
    # The namespace of SVG elements is a name, not a resource: nothing is fetched from it.
    text = (STATIC / name).read_text(encoding="utf-8").replace('"http://www.w3.org/2000/svg"', "")
    assert "http://" not in text
    assert "https://" not in text
    assert "innerHTML" not in text
    assert "eval(" not in text


def test_the_static_folder_holds_the_ui_only() -> None:
    assert sorted(p.name for p in pathlib.Path(STATIC).iterdir()) == [
        "app.js",
        "index.html",
        "style.css",
    ]
