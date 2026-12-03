# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""The lock of the image follows the dependencies the package declares."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _requirements(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_the_locked_inputs_are_the_dependencies_of_the_package_but_the_engine() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = sorted(d for d in project["dependencies"] if not d.startswith("civiqhub-selene"))
    assert sorted(_requirements(ROOT / "requirements.in")) == declared


def test_every_locked_package_is_pinned_with_its_hashes() -> None:
    text = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==(\S+) \\$", text, flags=re.MULTILINE)
    assert ("mcp", "2.3.0") in pins
    blocks = re.split(r"^(?=[A-Za-z0-9_.-]+==)", text, flags=re.MULTILINE)[1:]
    assert len(blocks) == len(pins)
    assert all("--hash=sha256:" in block for block in blocks)
    assert not any(name == "civiqhub-selene" for name, _ in pins)
