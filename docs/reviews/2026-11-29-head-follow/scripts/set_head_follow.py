"""usage: set_head_follow.py 0|1 OUT.json -- POST /head-follow as the page does (cookie + Origin)."""
import http.cookiejar, json, sys, urllib.request
BASE = "http://127.0.0.1:8080"
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
op.open(BASE + "/", timeout=30).read()
req = urllib.request.Request(BASE + "/head-follow", data=json.dumps({"enabled": sys.argv[1] == "1"}).encode(),
                             method="POST", headers={"Origin": BASE, "Content-Type": "application/json"})
with op.open(req, timeout=30) as r:
    body = json.loads(r.read())
json.dump({"http": r.status, "body": body}, open(sys.argv[2], "w"), indent=1, sort_keys=True)
print(r.status, body)
