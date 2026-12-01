"""A tiny OpenTelemetry receiver: where the arena's Claude Code sessions report cost.

Claude Code exports metrics and log events over OTLP when
``CLAUDE_CODE_ENABLE_TELEMETRY=1``.  We point every session at this receiver
(OTLP/HTTP with JSON bodies, on 127.0.0.1 and a random port, so nothing is
exposed), tag each session with ``OTEL_RESOURCE_ATTRIBUTES`` (run, config, role,
task), and append every log record and metric data point to ``otel.jsonl``.

Cost comes from the ``claude_code.api_request`` events (one per API request,
with ``cost_usd``), summed per resource attribute.
"""
from __future__ import annotations

import gzip
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _value(v: dict):
    """Decode an OTLP AnyValue."""
    for k in ("stringValue", "boolValue", "doubleValue"):
        if k in v:
            return v[k]
    if "intValue" in v:
        return int(v["intValue"])
    if "arrayValue" in v:
        return [_value(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return _attrs(v["kvlistValue"].get("values", []))
    return None


def _attrs(kvs: list) -> dict:
    return {kv["key"]: _value(kv.get("value", {})) for kv in kvs or []}


def flatten(path: str, body: dict) -> list[dict]:
    """OTLP JSON export request -> flat records."""
    out = []
    if path.endswith("/v1/logs"):
        for rl in body.get("resourceLogs", []):
            res = _attrs(rl.get("resource", {}).get("attributes"))
            for sl in rl.get("scopeLogs", []):
                for lr in sl.get("logRecords", []):
                    attrs = _attrs(lr.get("attributes"))
                    out.append({"signal": "log", "resource": res, "attrs": attrs,
                                "body": _value(lr.get("body", {})) if lr.get("body") else None,
                                "event": attrs.get("event.name")})
    elif path.endswith("/v1/metrics"):
        for rm in body.get("resourceMetrics", []):
            res = _attrs(rm.get("resource", {}).get("attributes"))
            for sm in rm.get("scopeMetrics", []):
                for m in sm.get("metrics", []):
                    data = m.get("sum") or m.get("gauge") or {}
                    for dp in data.get("dataPoints", []):
                        out.append({"signal": "metric", "resource": res, "name": m.get("name"),
                                    "unit": m.get("unit"), "temporality": data.get("aggregationTemporality"),
                                    "attrs": _attrs(dp.get("attributes")),
                                    "value": dp.get("asDouble", dp.get("asInt"))})
    return out


class Receiver:
    """Run with ``with Receiver(path) as r:``; ``r.env(...)`` gives a session's OTel env."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server API
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                try:
                    records = flatten(self.path, json.loads(raw or b"{}"))
                except (ValueError, KeyError):
                    records = [{"signal": "unparsed", "path": self.path, "bytes": len(raw)}]
                receiver.write(records)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):  # keep stderr quiet
                pass

        self.cost = sum(float(r["attrs"].get("cost_usd") or 0.0) for r in api_requests(path))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def write(self, records: list[dict]) -> None:
        keep = []
        for r in records:
            if r.get("signal") == "metric" and r.get("name") not in KEEP_METRICS:
                continue  # the other metrics (sessions, lines of code, ...) are noise here
            for part in ("resource", "attrs"):
                for k in PRIVATE_KEYS:
                    (r.get(part) or {}).pop(k, None)
            keep.append(r)
        if not keep:
            return
        now = time.time()
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps({"t": now, **r}) + "\n")
                if _is_api_request(r):
                    self.cost += float(r["attrs"].get("cost_usd") or 0.0)

    def total(self) -> float:
        """USD reported by every session that exported here (this run, across resumes)."""
        with self._lock:
            return self.cost

    def __enter__(self) -> "Receiver":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()

    def env(self, **tags: str) -> dict:
        """Environment that makes a Claude Code session export to this receiver."""
        base = f"http://127.0.0.1:{self.port}"
        clean = {k: "".join(c if c.isalnum() or c in "-_.:/" else "_" for c in str(v)) for k, v in tags.items()}
        return {
            "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
            "OTEL_METRICS_EXPORTER": "otlp",
            "OTEL_LOGS_EXPORTER": "otlp",
            "OTEL_EXPORTER_OTLP_PROTOCOL": "http/json",
            "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT": f"{base}/v1/metrics",
            "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT": f"{base}/v1/logs",
            "OTEL_METRIC_EXPORT_INTERVAL": "2000",
            "OTEL_LOGS_EXPORT_INTERVAL": "1000",
            "OTEL_RESOURCE_ATTRIBUTES": ",".join(f"arena.{k}={v}" for k, v in clean.items()),
        }


KEEP_METRICS = {"claude_code.cost.usage", "claude_code.token.usage"}
# Account identifiers Claude Code attaches to every record; the arena never needs them.
PRIVATE_KEYS = ("user.email", "user.id", "user.account_uuid", "user.account_id", "organization.id")


def _is_api_request(r: dict) -> bool:
    return r.get("signal") == "log" and (r.get("event") in ("api_request", "claude_code.api_request")
                                         or r.get("body") == "claude_code.api_request")


def api_requests(path: str) -> list[dict]:
    """Every api_request event recorded in ``otel.jsonl``."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if _is_api_request(r):
                    out.append(r)
    except FileNotFoundError:
        pass
    return out


def cost_by(path: str, key: str = "arena.role") -> dict[str, float]:
    """Summed ``cost_usd`` of api_request events, grouped by a resource attribute."""
    totals: dict[str, float] = {}
    for r in api_requests(path):
        k = str(r["resource"].get(key, "?"))
        totals[k] = totals.get(k, 0.0) + float(r["attrs"].get("cost_usd") or 0.0)
    return totals
