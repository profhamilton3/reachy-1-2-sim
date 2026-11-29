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
    # #224: both platforms install the lock exactly (no per-architecture branch), then `pip check`.
    assert "python3 -m pip install --no-cache-dir --no-deps --ignore-installed -r /tmp/requirements.container.lock" in df
    assert "pip3 install" not in df and "dpkg --print-architecture" not in df
    assert "RUN python3 -m pip check" in df


def test_lock_pins_every_line_exactly():
    lines = [l for l in _read("requirements.container.lock").splitlines()
             if l.strip() and not l.startswith("#")]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9._-]+==[A-Za-z0-9.+-]+", l) for l in lines)
    pins = dict(l.lower().split("==") for l in lines)
    # The versions the planner and the v1 SDK were measured with (#233/#234).
    assert pins["numpy"] == "1.24.4" and pins["scipy"] == "1.10.1"
    assert pins["reachy-sdk"] == "0.7.0"
    # Every requirement is covered by a pin.
    for req in _read("requirements.txt").splitlines():
        name = re.split(r"[<>=!~\[ ]", req.strip(), maxsplit=1)[0].lower()
        if name and not name.startswith("#"):
            assert name in pins, name


def _lock_pins():
    lines = [l for l in _read("requirements.container.lock").splitlines()
             if l.strip() and not l.startswith("#")]
    return dict(l.lower().split("==") for l in lines)


def _v(s):
    return tuple(int(x) for x in s.split(".")[:3])


def test_lock_meets_mobile_base_sdk_and_grpcio_tools():
    """#224: mobile-base-sdk 1.0.2 (imported by reachy-sdk 0.7.0) asks grpcio>=1.59.0,<=1.62.2 and
    protobuf>=4.25.0,<=4.25.3; grpcio-tools asks grpcio>= its own version and protobuf<5.  The
    build's `pip check` is the full check; this catches an edit to the lock before a build."""
    pins = _lock_pins()
    assert pins["mobile-base-sdk"] == "1.0.2"
    assert _v("1.59.0") <= _v(pins["grpcio"]) <= _v("1.62.2")
    assert _v("4.25.0") <= _v(pins["protobuf"]) <= _v("4.25.3")
    assert pins["grpcio-tools"] == pins["grpcio"]


def test_lock_pins_a_pytest_that_runs_the_suite_on_python_3_8():
    """#224: the apt pytest 4.6.9 has no pytest.MonkeyPatch; pytest 8.3 is the last 3.8 series."""
    pins = _lock_pins()
    assert pins["pytest"] == "8.3.5"
    for dep in ("pluggy", "iniconfig", "packaging", "exceptiongroup", "tomli"):
        assert dep in pins, dep
    assert _v(pins["pluggy"]) >= _v("1.5.0")


def test_compose_platform_defaults_to_arm64_and_is_overridable():
    assert "platform: ${REACHY_SIM_PLATFORM:-linux/arm64}" in _read("docker-compose.yml")


def test_sdk_server_and_panel_run_one_blas_thread():
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.read_string(_read("supervisord.conf"))
    for prog in ("program:reachy-sdk-server", "program:camera-web-server"):
        assert cp.get(prog, "environment") == 'OPENBLAS_NUM_THREADS="1"', prog


def test_compose_passes_the_head_follow_switch_through():
    """#215: the head-follow switch's start value (0 or 1) reaches the panel, so
    the normal-mode regression (#213 N3) can run with it off.  Empty means the
    default (on in the simulator)."""
    assert ("- REACHY_PANEL_HEAD_FOLLOW=${REACHY_PANEL_HEAD_FOLLOW:-}"
            in _read("docker-compose.yml"))
