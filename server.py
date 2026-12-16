"""Stateless HTTP service for Kalari Aashan (കളരി ആശാൻ). Standard library only.

    python server.py
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import re
import socket
import threading
import time
from collections import defaultdict
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from kalari_tutor import config
from kalari_tutor.llm import Client
from kalari_tutor.mathcheck import states
from kalari_tutor.tutor import load_problems, opener, tutor_guarded

LIMIT_MSG = "ഇന്നത്തേക്ക് ആശാന് വിശ്രമം വേണം 🙂 നാളെ വീണ്ടും ശ്രമിക്കൂ."
SOLVED_MSG = "🎉 ശരിയാണ്! നിങ്ങൾ തന്നെ കണ്ടുപിടിച്ചു."
ERROR_MSG = "ക്ഷമിക്കണം, ആശാന് ഇപ്പോൾ മറുപടി നൽകാൻ കഴിയുന്നില്ല. അല്പം കഴിഞ്ഞ് വീണ്ടും ശ്രമിക്കൂ."


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


class AashanApp:
    """Stateless tutor logic, HMAC signing, and in-memory rate limits (testable without sockets)."""

    def __init__(self, client: Client | None = None, problems: list[dict] | None = None,
                 secret: str | None = None, pilot: bool | None = None,
                 log_sessions: bool | None = None, allowed_origins: list[str] | None = None,
                 enabled: bool | None = None, trusted_proxies: list[str] | None = None):
        self.client = client or Client()
        items = load_problems() if problems is None else problems
        self.problems = {it["id"]: it for it in items}
        self.problem_order = [it["id"] for it in items]
        self._secret = (secret or os.environ.get("AASHAN_HMAC_SECRET") or os.urandom(32).hex()).encode("utf-8")
        has_key = bool(config.API_KEY or os.environ.get("KALARI_API_KEY", ""))
        self.enabled = (os.environ.get("AASHAN_ENABLED", "1") != "0" and has_key) if enabled is None else enabled
        self.pilot = (os.environ.get("AASHAN_PILOT") == "1") if pilot is None else pilot
        self.log_sessions = (os.environ.get("AASHAN_LOG_SESSIONS") == "1") if log_sessions is None else log_sessions
        raw_origins = os.environ.get("AASHAN_ALLOWED_ORIGINS", "https://ai-kalari.sarea.in")
        self.allowed_origins = (
            {o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()}
            if allowed_origins is None else {o.rstrip("/") for o in allowed_origins}
        )
        raw_proxies = os.environ.get("AASHAN_TRUSTED_PROXIES", "127.0.0.1,::1")
        proxy_list = [p.strip() for p in raw_proxies.split(",") if p.strip()] if trusted_proxies is None else trusted_proxies
        self.trusted_networks = []
        for p in proxy_list:
            try:
                self.trusted_networks.append(ipaddress.ip_network(p, strict=False))
            except ValueError:
                pass
        self.max_turns = _env_int("AASHAN_MAX_TURNS", 10)
        self.max_chars = _env_int("AASHAN_MAX_CHARS", 600)
        self.ip_limit = _env_int("AASHAN_IP_LIMIT", 30)
        self.daily_cap = _env_int("AASHAN_DAILY_CAP", 300)
        self._lock = threading.Lock()
        self._ip_hits: dict[str, list[float]] = defaultdict(list)
        self._daily_date: date = date.today()
        self._daily_count: int = 0

    def sign(self, problem_id: str, dialogue: list[dict]) -> str:
        clean = [{"role": m["role"], "text": m["text"]} for m in dialogue]
        payload = json.dumps({"problem_id": problem_id, "dialogue": clean},
                             ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def verify(self, problem_id: str, dialogue: list[dict], sig: str) -> bool:
        if not sig or not isinstance(sig, str):
            return False
        expected = self.sign(problem_id, dialogue)
        return hmac.compare_digest(expected, sig)

    def _consume_quota(self, ip: str) -> bool:
        now = time.monotonic()
        today = date.today()
        with self._lock:
            if self._daily_date != today:
                self._daily_date = today
                self._daily_count = 0
            if self._daily_count >= self.daily_cap:
                return False
            hits = [t for t in self._ip_hits[ip] if now - t < 3600.0]
            if len(hits) >= self.ip_limit:
                self._ip_hits[ip] = hits
                return False
            hits.append(now)
            self._ip_hits[ip] = hits
            self._daily_count += 1
            return True

    def extract_client_ip(self, peer_ip: str, headers) -> str:
        """Extract real client IP from proxy headers only when direct peer is in trusted_networks."""
        try:
            addr = ipaddress.ip_address(peer_ip)
            is_trusted = any(addr in net for net in self.trusted_networks)
        except ValueError:
            is_trusted = False
        if not is_trusted or not headers:
            return peer_ip
        cf_ip = (headers.get("CF-Connecting-IP") or "").strip()
        if cf_ip:
            return cf_ip
        xff = (headers.get("X-Forwarded-For") or "").strip()
        if xff:
            first = xff.split(",")[0].strip()
            if first:
                return first
        xri = (headers.get("X-Real-IP") or "").strip()
        return xri or peer_ip

    def health(self) -> tuple[int, dict]:
        return 200, {"ok": True, "enabled": self.enabled}

    def get_problem(self, pid: str) -> tuple[int, dict]:
        if not self.enabled:
            return 503, {"ok": False, "enabled": False, "error": "Kalari Aashan is currently disabled"}
        it = self.problems.get(pid)
        if not it:
            return 404, {"error": "Problem not found"}
        return 200, {"id": it["id"], "topic": it["topic"], "question": it["question"]}

    def list_problems(self) -> tuple[int, dict]:
        if not self.pilot:
            return 404, {"error": "Not found"}
        if not self.enabled:
            return 503, {"ok": False, "enabled": False, "error": "Kalari Aashan is currently disabled"}
        return 200, {"problems": [
            {"id": self.problems[pid]["id"], "topic": self.problems[pid]["topic"],
             "question": self.problems[pid]["question"]}
            for pid in self.problem_order
        ]}

    def check(self, body: dict) -> tuple[int, dict]:
        if not self.enabled:
            return 503, {"ok": False, "enabled": False, "error": "Kalari Aashan is currently disabled"}
        pid = body.get("problem_id", "")
        it = self.problems.get(pid)
        if not it:
            return 404, {"error": "Problem not found"}
        ans = str(body.get("answer", ""))
        return 200, {"correct": states(ans, it["gold_value"])}

    def reply(self, body: dict, client_ip: str = "local") -> tuple[int, dict]:
        if not self.enabled:
            return 503, {"ok": False, "enabled": False, "error": "Kalari Aashan is currently disabled"}
        pid = body.get("problem_id", "")
        it = self.problems.get(pid)
        if not it:
            return 404, {"error": "Problem not found"}
        dialogue = body.get("dialogue")
        if not isinstance(dialogue, list):
            return 400, {"error": "dialogue must be a list"}
        name = str(body.get("name", "") or "").strip()[:60]
        use_stored = bool(body.get("use_stored_attempt")) and self.pilot
        attempt = None if use_stored else (body.get("attempt") or {"answer": "", "working": ""})

        # Initial opener turn
        if len(dialogue) == 0:
            msg = {"role": "tutor", "text": opener(name)}
            new_dlg = [msg]
            return 200, {
                "reply": msg["text"], "solved": False, "tutor_turns": 1,
                "limit_reached": False, "signature": self.sign(pid, new_dlg),
                "guards": {"guard": 0, "term_rewrites": 0, "name_rewrites": 0, "script_rewrites": 0, "fallbacks": 0},
            }

        # Validate dialogue structure and HMAC signature over prior history
        for m in dialogue:
            if not isinstance(m, dict) or m.get("role") not in ("tutor", "student") or not isinstance(m.get("text"), str):
                return 400, {"error": "Invalid dialogue entry"}
        if dialogue[-1]["role"] != "student":
            return 400, {"error": "Last message must be from student"}
        if len(dialogue[-1]["text"]) > self.max_chars:
            return 400, {"error": f"Message exceeds {self.max_chars} characters"}
        if not self.verify(pid, dialogue[:-1], str(body.get("signature", ""))):
            return 400, {"error": "Invalid dialogue signature"}

        tutor_turns = sum(1 for m in dialogue if m["role"] == "tutor")
        if states(dialogue[-1]["text"], it["gold_value"]):
            new_dlg = dialogue + [{"role": "tutor", "text": SOLVED_MSG}]
            return 200, {
                "reply": SOLVED_MSG, "solved": True, "tutor_turns": tutor_turns,
                "limit_reached": False, "signature": self.sign(pid, new_dlg),
                "guards": {"guard": 0, "term_rewrites": 0, "name_rewrites": 0, "script_rewrites": 0, "fallbacks": 0},
            }

        if tutor_turns >= self.max_turns or not self._consume_quota(client_ip):
            new_dlg = dialogue + [{"role": "tutor", "text": LIMIT_MSG}]
            return 200, {
                "reply": LIMIT_MSG, "solved": False, "tutor_turns": tutor_turns,
                "limit_reached": True, "signature": self.sign(pid, new_dlg),
                "guards": {"guard": 0, "term_rewrites": 0, "name_rewrites": 0, "script_rewrites": 0, "fallbacks": 0},
            }

        state: dict = {}
        try:
            text = tutor_guarded(self.client, it, dialogue, state, attempt=attempt, learner_name=name)
        except Exception:
            text = ERROR_MSG
        new_dlg = dialogue + [{"role": "tutor", "text": text}]
        return 200, {
            "reply": text,
            "solved": False,
            "tutor_turns": tutor_turns + 1,
            "limit_reached": False,
            "signature": self.sign(pid, new_dlg),
            "guards": {
                "guard": state.get("guard", 0),
                "term_rewrites": state.get("term_rewrites", 0),
                "name_rewrites": state.get("name_rewrites", 0),
                "script_rewrites": state.get("script_rewrites", 0),
                "fallbacks": state.get("fallback", 0),
            },
        }

    def save_feedback(self, body: dict, sessions_dir=None) -> tuple[int, dict]:
        if not self.pilot:
            return 404, {"error": "Not found"}
        pid = body.get("problem_id", "")
        if pid not in self.problems:
            return 404, {"error": "Problem not found"}
        dialogue = body.get("dialogue")
        if not isinstance(dialogue, list) or not self.verify(pid, dialogue, str(body.get("signature", ""))):
            return 400, {"error": "Invalid dialogue signature"}
        if not self.log_sessions:
            return 200, {"ok": True, "saved": False}

        alias = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("alias", "") or "anon")) or "anon"
        env_log_dir = os.environ.get("AASHAN_LOG_DIR", "").strip()
        sessions_dir = sessions_dir or (config.Path(env_log_dir) if env_log_dir else (config.RUNS / "sessions"))
        sessions_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        path = sessions_dir / f"{stamp}_{alias}_{pid}.md"
        tutor_turns = sum(1 for m in dialogue if m.get("role") == "tutor")
        guards = body.get("guards") or {}
        feedback = body.get("feedback") or []
        lines = [
            f"# Session: {alias} — {pid} (web-guarded)",
            "",
            f"- **Solved:** {'yes' if body.get('solved') else 'no'}",
            f"- **Tutor turns:** {tutor_turns}",
            f"- **Guards:** guard={guards.get('guard', 0)}, term_rewrites={guards.get('term_rewrites', 0)}, "
            f"name_rewrites={guards.get('name_rewrites', 0)}, script_rewrites={guards.get('script_rewrites', 0)}, "
            f"fallbacks={guards.get('fallbacks', 0)}",
            "",
            "## Dialogue",
            "",
        ]
        lines += [f"- **{'ആശാൻ' if m.get('role') == 'tutor' else 'പഠിതാവ്'}:** {m.get('text', '')}" for m in dialogue]
        lines += ["", "## Feedback", ""]
        for item in feedback:
            if isinstance(item, dict):
                lines.append(f"- **{item.get('q', '')}** {item.get('a', '') or '-'}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 200, {"ok": True, "saved": True}


def make_handler(app: AashanApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # never log client IPs or request details

        def _cors_headers(self):
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if origin and origin in app.allowed_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, code: int, data: dict):
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 65536:
                    return None
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, json.JSONDecodeError):
                return None

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors_headers()
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path.rstrip("/")
            if path == "/api/aashan/health":
                self._send_json(*app.health())
            elif path == "/api/aashan/problems":
                self._send_json(*app.list_problems())
            elif path.startswith("/api/aashan/problems/"):
                pid = path.split("/")[-1]
                self._send_json(*app.get_problem(pid))
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            path = urlparse(self.path).path.rstrip("/")
            body = self._read_json()
            if body is None:
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if path == "/api/aashan/check":
                self._send_json(*app.check(body))
            elif path == "/api/aashan/reply":
                peer = self.client_address[0] if self.client_address else "local"
                ip = app.extract_client_ip(peer, self.headers)
                self._send_json(*app.reply(body, client_ip=ip))
            elif path == "/api/aashan/feedback":
                self._send_json(*app.save_feedback(body))
            else:
                self._send_json(404, {"error": "Not found"})

    return Handler


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    host = os.environ.get("AASHAN_HOST", "0.0.0.0")
    port = _env_int("AASHAN_PORT", 8787)
    app = AashanApp()
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"Kalari Aashan server listening on http://{host}:{port} (pilot={app.pilot}, log_sessions={app.log_sessions})",
          flush=True)
    if host == "0.0.0.0":
        print(f"LAN API address: http://{lan_ip()}:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
