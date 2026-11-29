"""#235: the compatibility image builds natively for linux/arm64 (or amd64)
from one pinned multi-arch ROS 2 Foxy base, with the same pip versions on both,
and the SDK server and the panel (whose motion worker inherits its
environment) run numpy with one OpenBLAS thread."""

import configparser
import os
import re

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _read(name):
    with open(os.path.join(_REPO, name)) as f:
        return f.read()


def test_base_is_the_pinned_multi_arch_index_without_a_forced_platform():
    froms = [l for l in _read("Dockerfile").splitlines() if l.startswith("FROM ")]
    assert froms == ["FROM ros:foxy@sha256:"
                     "34fbe32f5b1cd3eb25f6becaaa1d293bad754d64c31d96e638e4b30ed82f9f8e"]


def test_pip_installs_against_the_lock():
    df = _read("Dockerfile")
    assert "COPY requirements.container.lock /tmp/requirements.container.lock" in df
    # amd64: the requirements against the lock; arm64: the lock exactly (see the Dockerfile).
    assert "pip3 install --no-cache-dir -c /tmp/requirements.container.lock -r /tmp/requirements.txt" in df
    assert "python3 -m pip install --no-cache-dir --no-deps --ignore-installed -r /tmp/requirements.container.lock" in df


def test_lock_pins_every_line_exactly():
    lines = [l for l in _read("requirements.container.lock").splitlines()
             if l.strip() and not l.startswith("#")]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9._-]+==[A-Za-z0-9.+-]+", l) for l in lines)
    pins = dict(l.lower().split("==") for l in lines)
    # The versions the planner and the v1 SDK were measured with (#233/#234).
    assert pins["numpy"] == "1.24.4" and pins["scipy"] == "1.10.1"
    assert pins["reachy-sdk"] == "0.7.0" and pins["grpcio"] == "1.70.0"
    # Every requirement is covered by a pin.
    for req in _read("requirements.txt").splitlines():
        name = re.split(r"[<>=!~\[ ]", req.strip(), 1)[0].lower()
        if name and not name.startswith("#"):
            assert name in pins, name


def test_compose_platform_defaults_to_arm64_and_is_overridable():
    assert "platform: ${REACHY_SIM_PLATFORM:-linux/arm64}" in _read("docker-compose.yml")


def test_sdk_server_and_panel_run_one_blas_thread():
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.read_string(_read("supervisord.conf"))
    for prog in ("program:reachy-sdk-server", "program:camera-web-server"):
        assert cp.get(prog, "environment") == 'OPENBLAS_NUM_THREADS="1"', prog
