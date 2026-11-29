import asyncio, json, sys, uuid
import websockets
URL = "ws://127.0.0.1:8765"

async def _session(fn):
    async with websockets.connect(URL, ping_interval=None, max_size=8*1024*1024) as ws:
        await ws.send(json.dumps({"type": "hello", "protocol_version": 1, "client_id": "live-check"}))
        ack = json.loads(await ws.recv())
        assert ack["type"] == "hello_ack", ack
        return await fn(ws)

async def _state(ws):
    while True:
        m = json.loads(await asyncio.wait_for(ws.recv(), 10))
        if m["type"] == "heartbeat":
            await ws.send(json.dumps({"type": "heartbeat_ack", "echo_ns": m.get("sent_ns", 0)}))
        elif m["type"] == "state":
            return m

def get_state():
    return asyncio.run(_session(_state))

def place(obj, cell):
    rid = "live-setup-%s" % uuid.uuid4().hex[:8]
    msg = {"type": "place_object", "object_id": obj, "cell": cell, "yaw_deg": 0.0,
           "allow_unreachable": False, "allow_occupied": False, "reshape": None, "request_id": rid}
    async def go(ws):
        await ws.send(json.dumps(msg))
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), 10))
            if m["type"] == "heartbeat":
                await ws.send(json.dumps({"type": "heartbeat_ack", "echo_ns": m.get("sent_ns", 0)}))
            elif m["type"] == "place_ack" and m.get("request_id") == rid:
                return m
    return asyncio.run(_session(go))

if __name__ == "__main__":
    if sys.argv[1] == "state":
        s = get_state(); print(json.dumps({k: (v if k != "objects" else v) for k, v in s.items()}, indent=1)[:3500])
