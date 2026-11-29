"""Drive one typed panel task end to end: submit, confirm the proposal, poll to the end.

usage: live_task.py OUT_PREFIX "text" [timeout_s]
Writes OUT_PREFIX.submit.json, .proposal.json, .confirm.json, .final.json, .times.json.
Talks only to the panel on 127.0.0.1:8080 (session cookie + Origin, as the page does).
"""
import http.cookiejar, json, sys, time, urllib.request

BASE = "http://127.0.0.1:8080"
jar = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def call(method, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Origin": BASE, "Content-Type": "application/json"})
    try:
        with op.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


prefix, text = sys.argv[1], sys.argv[2]
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 420.0
times = {"start_utc": utc()}
op.open(BASE + "/", timeout=30).read()                      # issues the session cookie
code, task = call("POST", "/tasks", {"text": text, "client_request_id": prefix.split("/")[-1][:60]})
dump(prefix + ".submit.json", {"http": code, "body": task})
tid = task["task_id"]
t0 = time.monotonic()
while task.get("state") == "planning":
    if time.monotonic() - t0 > 120:
        break
    time.sleep(1.0)
    _, task = call("GET", "/tasks/" + tid)
dump(prefix + ".proposal.json", task)
if task.get("state") != "awaiting_confirmation":
    print("no proposal:", task.get("state"), task.get("detail"))
    sys.exit(2)
p = task["proposal"]
times["confirm_utc"] = utc()
code, task = call("POST", "/tasks/%s/confirm" % tid, {"plan_id": p["plan_id"], "plan_version": p["plan_version"]})
dump(prefix + ".confirm.json", {"http": code, "body": task})
t0 = time.monotonic()
while task.get("state") in ("awaiting_confirmation", "executing"):
    if time.monotonic() - t0 > limit:
        break
    time.sleep(2.0)
    _, task = call("GET", "/tasks/" + tid)
times["end_utc"] = utc()
times["confirm_to_end_s"] = round(time.monotonic() - t0, 1)
dump(prefix + ".final.json", task)
dump(prefix + ".times.json", times)
print(task.get("state"), "|", (task.get("detail") or "")[:300])
