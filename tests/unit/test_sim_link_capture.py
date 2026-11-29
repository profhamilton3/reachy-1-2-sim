"""#215: `SimLink.capture_stereo`, against a fake socket.

No simulator and no network: a real asyncio loop on a thread, and a fake
websocket whose `send` plays the server.  What matters here is that a capture
request never blocks the loop, never holds the link's state lock while it
waits, answers a missing server with a failure dict rather than a hang, and
sends nothing but the read-only request.  Python 3.8 compatible.
"""

import asyncio
import json
import os
import sys
import threading
import time

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../web"))

from panel_sim_link import SimLink  # noqa: E402


class _Ws:
    """Plays the server.  ``mode``: reply | error | silent | raise."""

    def __init__(self, link, mode="reply"):
        self.link, self.mode, self.sent = link, mode, []

    async def send(self, text):
        msg = json.loads(text)
        self.sent.append(msg)
        if self.mode == "raise":
            raise ConnectionError("socket closed")
        if self.mode == "silent":
            return
        rid = msg["request_id"]
        reply = {"type": "stereo_capture", "request_id": rid, "sim_step": 42,
                 "sim_time_s": 0.084, "scene_revision": "r", "zoom_level": "out",
                 "fov_y_deg": 98.1, "distortion": False, "input_source": "sim_truth",
                 "cameras": {"left_camera": {"points": []}}, "error": ""}
        if self.mode == "error":
            reply["error"] = "too many captures pending on this connection"
            reply["cameras"] = {}
        waiter = self.link._pending.pop(rid, None)
        if waiter is not None:
            waiter.put(reply)


@pytest.fixture
def link():
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    lk = SimLink("ws://unused")
    lk._loop = loop
    lk._server_capabilities = {"stereo_capture": True}
    yield lk
    loop.call_soon_threadsafe(loop.stop)
    t.join(timeout=2.0)
    loop.close()


POINTS = [{"name": "tip", "xyz": [0.6, -0.3, 1.3]}]


def _capture(link, **kw):
    return link.capture_stereo(POINTS, own_bodies=["r_wrist2hand"], window_m=0.015,
                               depth_tol_m=0.04, timeout_s=kw.pop("timeout_s", 2.0))


def test_a_capture_returns_the_servers_reply(link):
    link._ws = _Ws(link)
    out = _capture(link)
    assert out["ok"] is True and out["sim_step"] == 42
    assert out["input_source"] == "sim_truth"
    (sent,) = link._ws.sent
    assert sent["type"] == "capture_stereo"
    assert sent["points"] == POINTS and sent["own_bodies"] == ["r_wrist2hand"]
    assert sent["window_m"] == 0.015 and sent["depth_tol_m"] == 0.04
    assert link._pending == {}


def test_a_refusal_from_the_server_is_a_failure_dict(link):
    link._ws = _Ws(link, "error")
    out = _capture(link)
    assert out["ok"] is False and "too many captures" in out["error"]


def test_a_silent_server_times_out_with_a_failure_and_never_hangs(link):
    link._ws = _Ws(link, "silent")
    t0 = time.monotonic()
    out = _capture(link, timeout_s=0.3)
    assert time.monotonic() - t0 < 1.0
    assert out["ok"] is False and "did not answer in time" in out["error"]
    assert link._pending == {}                       # the waiter is not leaked


def test_the_timeout_is_one_deadline_for_sending_and_waiting(link):
    class Slow(_Ws):
        async def send(self, text):
            await asyncio.sleep(0.25)
            await super().send(text)
    link._ws = Slow(link, "silent")
    t0 = time.monotonic()
    out = _capture(link, timeout_s=0.4)
    assert time.monotonic() - t0 < 0.9
    assert out["ok"] is False


def test_a_dead_socket_is_a_failure_not_an_exception(link):
    link._ws = _Ws(link, "raise")
    out = _capture(link)
    assert out["ok"] is False and "ConnectionError" in out["error"]


def test_not_connected_is_a_failure(link):
    link._ws = None
    assert _capture(link)["ok"] is False


def test_an_older_server_is_refused_without_sending(link):
    link._ws = _Ws(link)
    link._server_capabilities = {}
    out = _capture(link)
    assert out["ok"] is False and "does not advertise" in out["error"]
    assert link._ws.sent == []


@pytest.mark.parametrize("points", [[], [{"name": "a"}], "tip",
                                    [{"name": "p%d" % i, "xyz": [0, 0, 1]}
                                     for i in range(17)]])
def test_bad_points_never_reach_the_wire(link, points):
    link._ws = _Ws(link)
    out = link.capture_stereo(points, own_bodies=["x"], window_m=0.015,
                              depth_tol_m=0.04, timeout_s=0.2)
    assert out["ok"] is False and link._ws.sent == []


def test_the_event_loop_keeps_running_while_a_capture_waits(link):
    link._ws = _Ws(link, "silent")
    ticks = []

    async def tick():
        for _ in range(10):
            ticks.append(time.monotonic())
            await asyncio.sleep(0.02)
    fut = asyncio.run_coroutine_threadsafe(tick(), link._loop)
    _capture(link, timeout_s=0.3)
    fut.result(2.0)
    assert len(ticks) == 10


def test_the_state_lock_is_free_while_a_capture_waits(link):
    link._ws = _Ws(link, "silent")
    got = {}

    def reader():
        time.sleep(0.1)
        t0 = time.monotonic()
        link.snapshot()
        link.status                                    # noqa: B018 - takes the lock
        got["elapsed"] = time.monotonic() - t0
    th = threading.Thread(target=reader)
    th.start()
    _capture(link, timeout_s=0.5)
    th.join(2.0)
    assert got["elapsed"] < 0.1


def test_a_dropped_link_fails_the_waiting_capture_at_once(link):
    link._ws = _Ws(link, "silent")
    threading.Timer(0.1, lambda: link._fail_pending("the link to the simulator dropped")).start()
    t0 = time.monotonic()
    out = _capture(link, timeout_s=3.0)
    assert time.monotonic() - t0 < 1.0
    assert out["ok"] is False and "dropped" in out["error"]


def test_the_links_allowed_messages_are_documented():
    import panel_sim_link
    doc = panel_sim_link.__doc__
    assert "capture_stereo" in doc and "read-only" in doc
