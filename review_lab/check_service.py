"""Black-box smoke tests against a freshly started disposable demo."""
import json
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def request(path, body=None, code=200, header="simulate"):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if header:
        headers["X-Lab-Action"] = header
    req = Request(base + "/api/" + path, data=data, headers=headers)
    try:
        with urlopen(req, timeout=5) as res:
            assert res.status == code
            return json.load(res)
    except HTTPError as exc:
        assert exc.code == code, (exc.code, code)
        return None


for attempt in range(50):
    try:
        initial = request("queue")
        break
    except (URLError, ConnectionError):
        time.sleep(0.3)
else:
    raise RuntimeError("API did not start")

assert len(initial["jobs"]) == 40
assert not initial["receipts"], "Run against a fresh simulator"
assert request("report")["runs"]["selective"]["summary"]["exact"] == 26
request("dispatch", {}, 422, None)
request("dispatch", {}, 403, "invalid")
request("dispatch", {"fault": "unknown"}, 422)
request("dispatch", {"extra": "never"}, 422)
request("review/DOC-009", {"approve": "true", "version": 1}, 422)
request("review/DOC-029", {"approve": True, "version": 1}, 409)
request("review/DOC-009", {"approve": True, "version": 1})
request("review/DOC-009", {"approve": False, "version": 1}, 409)
for _ in range(3):
    request("dispatch", {"fault": "lost_ack"})
d = request("reconcile/DOC-001", {})
assert d["receipts"] == ["DOC-001"] and d["jobs"][0]["state"] == "posted"
request("reconcile/DOC-001", {}, 409)
print("HTTP review, invalid input, lost replies and reconciliation verified.")
