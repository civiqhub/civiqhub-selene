# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The Prometheus client sends instant queries with Basic auth and never names a secret."""

import base64
import http.server
import json
import pathlib
import ssl
import threading
import urllib.error
import urllib.parse
from collections.abc import Iterator
from typing import Any, ClassVar

import pytest

from selene_bench.prometheus import PrometheusClient, PrometheusError, Sample, Series, _cause

SECRET = "s3cret-password-never-shown"


class Fake(http.server.BaseHTTPRequestHandler):
    answer: ClassVar[tuple[int, Any]] = (200, {})
    seen: ClassVar[list[tuple[str, dict[str, str]]]] = []

    def do_GET(self) -> None:
        Fake.seen.append((self.path, dict(self.headers.items())))
        code, body = Fake.answer
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    Fake.seen = []
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def vector(*items: tuple[dict[str, str], str]) -> dict[str, Any]:
    return {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [{"metric": m, "value": [1.0, v]} for m, v in items],
        },
    }


def test_a_vector_with_basic_auth(server: str, tmp_path: pathlib.Path) -> None:
    password = tmp_path / "password"
    password.write_text(SECRET + "\n")
    Fake.answer = (200, vector(({"cluster": "c", "namespace": "selene-dev"}, "1")))
    client = PrometheusClient(server + "/", user="selene-bench", password_file=password)
    assert client.query("selene_ready", at=12.5) == [
        Sample({"cluster": "c", "namespace": "selene-dev"}, 1.0)
    ]
    path, headers = Fake.seen[0]
    url = urllib.parse.urlsplit(path)
    assert url.path == "/api/v1/query"
    assert urllib.parse.parse_qs(url.query) == {"query": ["selene_ready"], "time": ["12.500"]}
    expected = base64.b64encode(f"selene-bench:{SECRET}".encode()).decode()
    assert headers["Authorization"] == f"Basic {expected}"


def test_a_rotated_password_is_read_again(server: str, tmp_path: pathlib.Path) -> None:
    password = tmp_path / "password"
    password.write_text("first")
    Fake.answer = (200, vector())
    client = PrometheusClient(server, user="u", password_file=password)
    client.query("up")
    password.write_text("second")
    client.query("up")
    tokens = [base64.b64decode(h["Authorization"][6:]).decode() for _, h in Fake.seen]
    assert tokens == ["u:first", "u:second"]


def test_a_scalar_is_one_sample(server: str) -> None:
    Fake.answer = (200, {"status": "success", "data": {"resultType": "scalar", "result": [1, "3"]}})
    assert PrometheusClient(server).query("3") == [Sample({}, 3.0)]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ((401, {"status": "error"}), "answered 401"),
        ((200, b"not json"), "unreachable: JSONDecodeError"),
        ((200, {"status": "error"}), "refused"),
        ((200, {"status": "success", "data": {"resultType": "matrix", "result": []}}), "matrix"),
    ],
)
def test_errors_name_no_secret(
    server: str, tmp_path: pathlib.Path, answer: tuple[int, Any], message: str
) -> None:
    password = tmp_path / "password"
    password.write_text(SECRET)
    Fake.answer = answer
    with pytest.raises(PrometheusError, match=message) as caught:
        PrometheusClient(server, user="u", password_file=password).query("up")
    assert SECRET not in str(caught.value)


def test_unreachable() -> None:
    with pytest.raises(PrometheusError, match="unreachable: URLError/ConnectionRefusedError"):
        PrometheusClient("http://127.0.0.1:9", timeout=2).query("up")


def test_the_cause_names_a_tls_failure_without_its_message() -> None:
    failure = ssl.SSLCertVerificationError(1, "certificate verify failed: secret detail")
    failure.reason = "CERTIFICATE_VERIFY_FAILED"
    cause = _cause(urllib.error.URLError(failure))
    assert cause == "URLError/SSLCertVerificationError/CERTIFICATE_VERIFY_FAILED"
    assert _cause(urllib.error.URLError(TimeoutError())) == "URLError/TimeoutError"
    assert _cause(urllib.error.URLError("no address")) == "URLError"


def test_https_verifies_certificates() -> None:
    client = PrometheusClient("https://prometheus-query.par.internal")
    assert client._context is not None
    assert client._context.verify_mode.name == "CERT_REQUIRED"
    assert client._context.check_hostname
    assert not client._context.verify_flags & ssl.VERIFY_X509_STRICT


def test_a_range_query(server: str) -> None:
    Fake.answer = (
        200,
        {
            "status": "success",
            "data": {
                "resultType": "matrix",
                "result": [{"metric": {"state": "failed"}, "values": [[10.0, "1"], [70.0, "2"]]}],
            },
        },
    )
    series = PrometheusClient(server).query_range("up", start=10, end=70, step=60)
    assert series == [Series({"state": "failed"}, ((10.0, 1.0), (70.0, 2.0)))]
    url = urllib.parse.urlsplit(Fake.seen[0][0])
    assert url.path == "/api/v1/query_range"
    assert urllib.parse.parse_qs(url.query) == {
        "query": ["up"],
        "start": ["10.000"],
        "end": ["70.000"],
        "step": ["60"],
    }


def test_a_range_query_refuses_an_instant_answer(server: str) -> None:
    Fake.answer = (200, vector(({}, "1")))
    with pytest.raises(PrometheusError, match="unexpected result type"):
        PrometheusClient(server).query_range("up", start=0, end=1, step=1)
