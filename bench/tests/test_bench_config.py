# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The settings come from SELENE_BENCH_* only, and refuse anything doubtful."""

import pathlib

import pytest

from selene_bench.config import ConfigError, Environment, Settings

ENVS = "nonprod-mks/selene-dev=dev,nonprod-mks/selene-staging=staging"


def env(**values: str) -> dict[str, str]:
    base = {
        "SELENE_BENCH_PROMETHEUS_URL": "https://prometheus-query.par.internal/",
        "SELENE_BENCH_ENVIRONMENTS": ENVS,
    }
    base.update({f"SELENE_BENCH_{k}": v for k, v in values.items()})
    return base


def test_defaults() -> None:
    settings = Settings.from_environment(env())
    assert settings.prometheus_url == "https://prometheus-query.par.internal"
    assert settings.environments == (
        Environment("nonprod-mks", "selene-dev", "dev"),
        Environment("nonprod-mks", "selene-staging", "staging"),
    )
    assert settings.environments[0].key == "nonprod-mks/selene-dev"
    assert (settings.refresh_seconds, settings.port, settings.prometheus_user) == (30, 8080, None)


def test_credentials_go_together(tmp_path: pathlib.Path) -> None:
    password = tmp_path / "password"
    password.write_text("x\n")
    settings = Settings.from_environment(
        env(PROMETHEUS_USER="selene-bench", PROMETHEUS_PASSWORD_FILE=str(password))
    )
    assert settings.prometheus_password_file == password
    with pytest.raises(ConfigError, match="go together"):
        Settings.from_environment(env(PROMETHEUS_USER="selene-bench"))
    with pytest.raises(ConfigError, match="readable file"):
        Settings.from_environment(
            env(PROMETHEUS_USER="u", PROMETHEUS_PASSWORD_FILE=str(tmp_path / "missing"))
        )


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"PROMETHEUS_URL": "http://prometheus:9090"}, "https"),
        ({"ENVIRONMENTS": ""}, "names no environment"),
        ({"ENVIRONMENTS": "nonprod-mks/default=dev"}, "selene-"),
        ({"ENVIRONMENTS": "a/selene-dev=x,a/selene-dev=y"}, "twice"),
        ({"REFRESH_SECONDS": "1"}, "REFRESH_SECONDS"),
        ({"PORT": "http"}, "not a number"),
        ({"TOKEN": "x"}, "unknown variables: SELENE_BENCH_TOKEN"),
    ],
)
def test_refusals(values: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_environment(env(**values))


def test_url_is_required() -> None:
    with pytest.raises(ConfigError, match="required"):
        Settings.from_environment({"SELENE_BENCH_ENVIRONMENTS": ENVS})
