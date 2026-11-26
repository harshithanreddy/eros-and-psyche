"""Local web server for the two-human study (standard library only).

  python -m human_study.server --pair-id P01
  # then on two devices on the same network (or two browser windows on one laptop):
  #   Psyche: http://<host-ip>:8000/?role=psyche        Eros: http://<host-ip>:8000/?role=eros

Players must NOT see each other's screen. One session runs at a time; restart the server for a new pair.
"""
import argparse, json, os, socket, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from human_study.session import Session, ROLES

STATIC = os.path.join(os.path.dirname(__file__), "static", "index.html")
DEFAULT_LEVELS = ["dark_palace_clean", "plates_clean", "box_clean"]


def make_handler(session, lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):          # keep the console readable
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                with open(STATIC, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if url.path == "/state":
                role = parse_qs(url.query).get("role", [""])[0]
                if role not in ROLES:
                    return self._send(400, {"error": "role must be psyche or eros"})
                with lock:
                    return self._send(200, session.view(role))
            self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            role, path = body.get("role"), urlparse(self.path).path
            if role not in ROLES:
                return self._send(400, {"error": "role must be psyche or eros"})
            with lock:
                if path == "/join":
                    session.join(role); ok = True
                elif path == "/action":
                    ok = session.submit(role, body.get("move", -1))
                elif path == "/signal":
                    ok = session.set_signal(role, body.get("signal", -1))
                elif path == "/ready":
                    ok = session.ready_next(role)
                elif path == "/comment":
                    ok = session.comment(role, str(body.get("text", ""))[:2000])
                else:
                    return self._send(404, {"error": "not found"})
            self._send(200, {"ok": bool(ok)})
    return Handler


def lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair-id", default="P00")
    ap.add_argument("--levels", nargs="+", default=DEFAULT_LEVELS)
    ap.add_argument("--episodes", type=int, default=4, help="episodes per level (the first --practice are practice)")
    ap.add_argument("--practice", type=int, default=1)
    ap.add_argument("--briefing-seconds", type=int, default=120, help="talk-it-over time before silent play (0 = none)")
    ap.add_argument("--max-steps", type=int, default=None, help="override the step limit (agents use the level default)")
    ap.add_argument("--no-exit-glow", action="store_true", help="do NOT show Psyche a glow when she stands on an exit")
    ap.add_argument("--example-code", action="store_true", help="show an example lamp code on screen (practice runs only)")
    ap.add_argument("--box-warning", action="store_true", help="tell players that opening the box ends the round (protocol choice)")
    ap.add_argument("--append", action="store_true", help="allow adding to an existing pair log (default: refuse)")
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-dir", default="human_study/logs")
    a = ap.parse_args()
    session = Session(a.levels, a.episodes, a.practice, a.pair_id, a.log_dir, a.briefing_seconds, a.max_steps,
                      not a.no_exit_glow, a.seed_base, example_code=a.example_code, box_warning=a.box_warning, allow_append=a.append)
    server = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(session, threading.Lock()))
    ip = lan_ip()
    print(f"\nPair {a.pair_id}: {len(a.levels)} levels x {a.episodes} episodes. Logs -> {a.log_dir}")
    print(f"  Psyche (blind): http://{ip}:{a.port}/?role=psyche")
    print(f"  Eros (sees all): http://{ip}:{a.port}/?role=eros")
    print("Players must not see each other's screen. Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
