"""The clients of the live stack: the panel's HTTP, the simulator's websocket and
the container's SDK (through `docker exec`).  Each is small and takes what it needs
as a constructor argument so the runner can be tested with fakes."""

import asyncio
import http.cookiejar
import json
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = __file__.rsplit("/", 1)[0]


class PanelClient:
    """The command panel, as the page talks to it: session cookie, same Origin."""

    def __init__(self, base: str = "http://127.0.0.1:8080", timeout_s: float = 60.0) -> None:
        self.base = base.rstrip("/")
        self.timeout_s = timeout_s
        self._jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self._jar))
        self._opened = False

    def call(self, method: str, path: str, body: Optional[dict] = None
             ) -> Tuple[int, Dict[str, Any]]:
        if not self._opened:
            self._opener.open(self.base + "/", timeout=self.timeout_s).read()
            self._opened = True
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Origin": self.base, "Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout_s) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read() or b"{}")
            except ValueError:
                return exc.code, {"error": "unreadable body"}

    def get(self, path: str):
        return self.call("GET", path)

    def post(self, path: str, body: Optional[dict] = None):
        return self.call("POST", path, body or {})


class SimWs:
    """The simulator's websocket, one short-lived session per call."""

    def __init__(self, url: str = "ws://127.0.0.1:8765") -> None:
        self.url = url

    async def _session(self, fn):
        import websockets
        async with websockets.connect(self.url, ping_interval=None,
                                      max_size=8 * 1024 * 1024) as ws:
            await ws.send(json.dumps({"type": "hello", "protocol_version": 1,
                                      "client_id": "recovery-scenarios"}))
            ack = json.loads(await ws.recv())
            if ack.get("type") != "hello_ack":
                raise RuntimeError("the simulator refused the hello: %r" % (ack,))
            return await fn(ws)

    def state(self) -> Dict[str, Any]:
        async def go(ws):
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 10))
                if m["type"] == "heartbeat":
                    await ws.send(json.dumps({"type": "heartbeat_ack",
                                              "echo_ns": m.get("sent_ns", 0)}))
                elif m["type"] == "state":
                    return m
        return asyncio.run(self._session(go))

    def place(self, object_id: str, cell: str) -> Dict[str, Any]:
        rid = "rs-%s" % uuid.uuid4().hex[:8]
        msg = {"type": "place_object", "object_id": object_id, "cell": cell,
               "yaw_deg": 0.0, "allow_unreachable": False, "allow_occupied": False,
               "reshape": None, "request_id": rid}

        async def go(ws):
            await ws.send(json.dumps(msg))
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 10))
                if m["type"] == "heartbeat":
                    await ws.send(json.dumps({"type": "heartbeat_ack",
                                              "echo_ns": m.get("sent_ns", 0)}))
                elif m["type"] == "place_ack" and m.get("request_id") == rid:
                    return m
        return asyncio.run(self._session(go))


    def rollout(self, request: Dict[str, Any], timeout_s: float = 60.0) -> Dict[str, Any]:
        """One read-only ``rollout`` (#248; the simulator copies its state and steps the
        copy): its ``rollout_result``, or ``{"ok": False, "error": ...}``."""
        rid = "rs-%s" % uuid.uuid4().hex[:8]
        msg = dict(request, type="rollout", request_id=rid)

        async def go(ws):
            await ws.send(json.dumps(msg))
            end = time.monotonic() + float(timeout_s)
            while time.monotonic() < end:
                m = json.loads(await asyncio.wait_for(ws.recv(), max(0.1, end - time.monotonic())))
                if m.get("type") == "heartbeat":
                    await ws.send(json.dumps({"type": "heartbeat_ack",
                                              "echo_ns": m.get("sent_ns", 0)}))
                elif m.get("type") == "rollout_result" and m.get("request_id") == rid:
                    return m
            return {"ok": False, "error": "no rollout_result in %.0f s" % timeout_s}
        try:
            return asyncio.run(self._session(go))
        except Exception as exc:                         # noqa: BLE001 - recorded
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}

    def contacts(self, seconds: float = 1.0) -> Dict[str, Any]:
        """The simulator's contact monitor over ``seconds`` (start, wait, read,
        stop on one connection): the arm's contacts with the support and with
        objects in that window, sim truth.  Read-only.  ``{"ok": False, ...}``
        if the monitor refused or did not answer."""
        ids = {a: "rs-%s-%s" % (a, uuid.uuid4().hex[:6]) for a in ("start", "read", "stop")}

        async def ask(ws, action):
            await ws.send(json.dumps({"type": "monitor_contacts", "action": action,
                                      "request_id": ids[action]}))
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 10))
                if m["type"] == "heartbeat":
                    await ws.send(json.dumps({"type": "heartbeat_ack",
                                              "echo_ns": m.get("sent_ns", 0)}))
                elif m.get("request_id") == ids[action]:
                    return m

        async def go(ws):
            got = await ask(ws, "start")
            if got.get("ok") is False:
                return got
            end = time.monotonic() + float(seconds)
            while time.monotonic() < end:
                try:
                    m = json.loads(await asyncio.wait_for(ws.recv(), max(0.01, end - time.monotonic())))
                except asyncio.TimeoutError:
                    break
                if m.get("type") == "heartbeat":
                    await ws.send(json.dumps({"type": "heartbeat_ack",
                                              "echo_ns": m.get("sent_ns", 0)}))
            out = await ask(ws, "read")
            await ask(ws, "stop")
            return out
        try:
            return asyncio.run(self._session(go))
        except Exception as exc:                         # noqa: BLE001 - recorded
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}


def arm_from_state(state: Dict[str, Any]) -> Dict[str, float]:
    """The right arm's joints in SDK degrees, from a `state` message."""
    from joint_map import by_name
    out: Dict[str, float] = {}
    for j in state.get("joints") or []:
        name = j.get("name")
        if isinstance(name, str) and name.startswith("r_") and "position_rad" in j:
            entry = by_name(name)
            if entry is None:
                continue
            out[name] = float(entry.mjcf_rad_to_sdk_deg(float(j["position_rad"])))
    return out


def object_from_state(state: Dict[str, Any], object_id: str):
    for o in state.get("objects") or []:
        if o.get("object_id") == object_id:
            return tuple(o["pos_xyz"]), tuple(o.get("quat_wxyz") or (1.0, 0.0, 0.0, 0.0))
    return None


class DockerSeeder:
    """Puts the arm at a pose through the SDK inside the container."""

    def __init__(self, container: str = "reachy-1-2-sim", docker: str = "docker",
                 port: int = 50051, run=subprocess.run) -> None:
        self.container, self.docker, self.port, self._run = container, docker, port, run
        self._installed = False

    def install(self) -> None:
        self._run([self.docker, "cp", HERE + "/container_seed.py",
                   "%s:/tmp/rs_seed.py" % self.container], check=True,
                  capture_output=True, text=True)
        self._installed = True

    def seed(self, waypoints: Sequence[Dict[str, Any]], hold_s: float = 1.0,
             timeout_s: float = 240.0) -> Dict[str, float]:
        if not self._installed:
            self.install()
        spec = json.dumps({"waypoints": list(waypoints), "port": self.port,
                           "hold_s": hold_s})
        r = self._run([self.docker, "exec", "-e", "PYTHONPATH=/opt/src", self.container,
                       "python3", "/tmp/rs_seed.py", spec],
                      capture_output=True, text=True, timeout=timeout_s)
        if r.returncode != 0:
            raise RuntimeError("seeding the arm failed: %s" % (r.stderr or r.stdout)[-400:])
        last = [ln for ln in r.stdout.splitlines() if ln.startswith("{")][-1]
        return dict(json.loads(last)["measured"])

    def copy_out(self, container_path: str, dest: str) -> bool:
        r = self._run([self.docker, "cp", "%s:%s" % (self.container, container_path), dest],
                      capture_output=True, text=True)
        return r.returncode == 0


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
