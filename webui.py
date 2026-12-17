"""A small web page to drive the cat bot from any browser on the same network.

    from webui import WebUI
    web = WebUI(bot, image_widget, port=8080)
    web.start()          # then open http://<bot address>:8080 on a laptop or phone
    web.stop()

It runs inside the notebook's kernel (that is the process that owns the camera) as a few threads of the standard
library's HTTP server: no extra packages, almost no memory. The camera picture is NOT encoded again: the page
re-uses the JPEG that the notebook already makes for its own preview (it listens to `image_widget.value`).
The look comes from Tailwind (`web/tailwind.js`, served from the `web/` folder so it works without internet);
the page logic is `web/app.js`.

There is no password: anyone on the same network can use the page. The red STOP always works.
Python 3.6 compatible.
"""
import json
import os
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2

from catbot import set_light_mode

# (key, label, which config, attribute, min, max, step, group)   group "main" is shown, "more" is folded away
PARAMS = [
    ("min_brightness", "Minimální jas světla", "eyes", "min_brightness", 100, 255, 1, "main"),
    ("red_min", "Červený okraj (laser)", "eyes", "red_min", 0, 120, 1, "main"),
    ("stalk_speed", "Rychlost číhání", "cat", "stalk_speed", 0.05, 0.3, 0.01, "main"),
    ("pounce_speed", "Rychlost skoku", "cat", "pounce_speed", 0.1, 0.5, 0.01, "main"),
    ("wander_speed", "Rychlost bloumání", "cat", "wander_speed", 0.05, 0.3, 0.01, "main"),
    ("interest_decay", "Nudění (úbytek zájmu / s)", "cat", "interest_decay", 0.0, 0.3, 0.01, "main"),
    ("net_threshold", "Opatrnost sítě", "eyes", "net_threshold", 0.1, 0.9, 0.05, "main"),
    ("net_confirm_frames", "Síť: snímků za sebou", "eyes", "net_confirm_frames", 1, 15, 1, "main"),
    ("stall_confirm_checks", "Zaseknutí: kontrol za sebou", "eyes", "stall_confirm_checks", 2, 15, 1, "main"),
    ("horizon_fraction", "Horizont (nad ním se nevidí)", "eyes", "horizon_fraction", 0.0, 0.6, 0.01, "more"),
    ("look_speed", "Rychlost rozhlížení", "cat", "look_speed", 0.05, 0.3, 0.01, "more"),
    ("pounce_near", "Vzdálenost skoku", "cat", "pounce_near", 0.2, 0.85, 0.01, "more"),
    ("zoomies_speed", "Rychlost pobíhání", "cat", "zoomies_speed", 0.1, 0.5, 0.01, "more"),
    ("avoid_speed", "Rychlost vyhýbání", "cat", "avoid_speed", 0.08, 0.3, 0.01, "more"),
    ("avoid_giveup_time", "Vyhýbání: vzdát po [s]", "cat", "avoid_giveup_time", 3.0, 20.0, 0.5, "more"),
]
_PARAM = dict((p[0], p) for p in PARAMS)


class PhotoCollector(object):
    """Take a photo, then label it "free" or "blocked" (same folders and file names as photo_collector.ipynb).
    A photo stays pending (not saved) until it is labelled or discarded."""
    LABELS = ("free", "blocked")

    def __init__(self, get_frame, dataset_dir):
        self.get_frame, self.dir = get_frame, dataset_dir
        self.pending, self.last, self.message = None, None, ""
        self._lock = threading.Lock()

    def count(self, label):
        folder = os.path.join(self.dir, label)
        return len([f for f in os.listdir(folder) if f.endswith(".png")]) if os.path.isdir(folder) else 0

    def state(self):
        return {"pending": self.pending is not None, "free": self.count("free"), "blocked": self.count("blocked"),
                "can_undo": bool(self.last and os.path.exists(self.last)), "message": self.message}

    def pending_png(self):
        with self._lock:
            frame = self.pending
        if frame is None:
            return b""
        return cv2.imencode(".png", frame)[1].tobytes()

    def command(self, cmd):
        """Returns an error text or None."""
        with self._lock:
            if cmd == "take":
                frame = self.get_frame()
                if frame is None:
                    return "no camera picture yet"
                self.pending, self.message = frame.copy(), "Fotka pořízena, vyber štítek."
            elif cmd in self.LABELS:
                if self.pending is None:
                    return "no photo taken"
                folder = os.path.join(self.dir, cmd)
                os.makedirs(folder, exist_ok=True)
                path = os.path.join(folder, time.strftime("%Y%m%d_%H%M%S") + "_%03d.png" % (int(time.time() * 1000) % 1000))
                cv2.imwrite(path, self.pending)
                self.last, self.pending = path, None
                self.message = "Uloženo jako " + ("překážka." if cmd == "blocked" else "volno.")
            elif cmd == "drop":
                self.pending, self.message = None, "Zahozeno."
            elif cmd == "undo":
                if self.last and os.path.exists(self.last):
                    os.remove(self.last)
                    self.message, self.last = "Poslední uložená fotka smazána.", None
                else:
                    return "nothing to delete"
            else:
                return "unknown command"
        return None


class _Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WebUI(object):
    def __init__(self, bot, image_widget, port=8080, web_dir=None, dataset_dir=None):
        self.bot, self.widget, self.port = bot, image_widget, port
        here = os.path.dirname(os.path.abspath(__file__))
        self.photos = PhotoCollector(lambda: bot.camera.value, dataset_dir or os.path.join(here, "dataset"))
        self.web_dir = web_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
        self._jpeg, self._seq = b"", 0
        self._cond = threading.Condition()
        self._server = None
        self._idle_weights = dict((k, getattr(bot.cat_cfg, k)) for k in ("w_wander", "w_nap", "w_zoomies"))
        self._fps_t, self._fps_seq, self.fps = time.time(), 0, 0.0

    # -- life cycle --------------------------------------------------------
    @property
    def url(self):
        return "http://<adresa-bota>:%d" % self.port

    def start(self):
        if self._server is not None:
            return self
        self.widget.observe(self._on_image, names="value")
        ui = self
        self._server = _Server(("0.0.0.0", self.port), type("Handler", (_Handler,), {"ui": ui}))
        self.port = self._server.server_address[1]          # port 0 = pick a free one (tests)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        try:
            self.widget.unobserve(self._on_image, names="value")
        except Exception:
            pass
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def _on_image(self, change):
        with self._cond:
            self._jpeg, self._seq = bytes(change["new"]), self._seq + 1
            self._cond.notify_all()

    def wait_frame(self, last_seq, timeout=1.0):
        """Block until a newer picture exists; returns (seq, jpeg)."""
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._seq, self._jpeg

    # -- data for the page -------------------------------------------------
    def _cfg(self, which):
        return self.bot.eyes_cfg if which == "eyes" else self.bot.cat_cfg

    def params(self):
        return [{"key": k, "label": lab, "min": lo, "max": hi, "step": st, "group": g,
                 "value": getattr(self._cfg(which), attr)}
                for (k, lab, which, attr, lo, hi, st, g) in PARAMS]

    def state(self):
        bot, now = self.bot, time.time()
        if now - self._fps_t >= 2.0:
            self.fps = (self._seq - self._fps_seq) / (now - self._fps_t)
            self._fps_t, self._fps_seq = now, self._seq
        a, s = bot.last_action, bot.last_sight
        return {
            "enabled": bool(bot.enabled), "state": a.state, "status": a.status, "blocked": a.blocked,
            "energy": a.energy, "interest": a.interest, "stuck": bool(bot.stuck),
            "spot": bool(s.spot.found), "spot_x": s.spot.x, "spot_near": s.spot.near,
            "obstacle_share": s.blocked, "net_p": bot.net_p, "net_available": bot.net is not None,
            "obstacle_mode": bot.obstacle_mode,
            "light_mode": "laser" if bot.eyes_cfg.red_min > 0 else "flashlight",
            "idle_life": self.bot.cat_cfg.w_wander > 0 or self.bot.cat_cfg.w_nap > 0,
            "stall_enabled": bool(bot.eyes_cfg.stall_enabled),
            "fps": round(self.fps, 1),
            "values": dict((k, getattr(self._cfg(which), attr)) for (k, _l, which, attr, _a, _b, _c, _g) in PARAMS),
        }

    def command(self, msg):
        """Run one command from the page. Returns an error text or None."""
        bot, cmd, val = self.bot, msg.get("cmd"), msg.get("value")
        if cmd == "start":
            bot.enable()
        elif cmd == "stop":
            bot.disable()
        elif cmd == "estop":
            bot.emergency_stop()
        elif cmd == "light":
            set_light_mode(bot.eyes_cfg, val)
        elif cmd == "obstacle":
            bot.set_obstacle_mode(val)
        elif cmd == "idle_life":
            for k, v in self._idle_weights.items():
                setattr(bot.cat_cfg, k, v if val else 0.0)
        elif cmd == "stall":
            bot.eyes_cfg.stall_enabled = bool(val)
        elif cmd == "param":
            p = _PARAM.get(msg.get("key"))
            if p is None:
                return "unknown setting"
            _k, _l, which, attr, lo, hi, _s, _g = p
            v = min(hi, max(lo, float(val)))
            if isinstance(getattr(self._cfg(which), attr), int):
                v = int(round(v))
            setattr(self._cfg(which), attr, v)
        else:
            return "unknown command"
        return None


class _Handler(BaseHTTPRequestHandler):
    ui = None
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):          # keep the notebook output quiet
        pass

    def _send(self, code, ctype, body, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, name, ctype):
        try:
            with open(os.path.join(self.ui.web_dir, name), "rb") as f:
                self._send(200, ctype, f.read())
        except IOError:
            self._send(404, "text/plain", b"missing " + name.encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._file("index.html", "text/html; charset=utf-8")
        elif path == "/photos":
            self._file("photos.html", "text/html; charset=utf-8")
        elif path == "/api/photo/state":
            st = self.ui.photos.state()
            st["cat_enabled"] = bool(self.ui.bot.enabled)
            self._send(200, "application/json", json.dumps(st).encode())
        elif path == "/api/photo/pending.png":
            self._send(200, "image/png", self.ui.photos.pending_png())
        elif path == "/app.js":
            self._file("app.js", "application/javascript; charset=utf-8")
        elif path == "/tailwind.js":
            self._file("tailwind.js", "application/javascript; charset=utf-8")
        elif path == "/api/state":
            self._send(200, "application/json", json.dumps(self.ui.state()).encode())
        elif path == "/api/params":
            self._send(200, "application/json", json.dumps(self.ui.params()).encode())
        elif path == "/stream.mjpg":
            self._stream()
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        path = self.path.split("?")[0]
        if path not in ("/api/cmd", "/api/photo"):
            return self._send(404, "text/plain", b"not found")
        try:
            msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            err = self.ui.photos.command(msg.get("cmd")) if path == "/api/photo" else self.ui.command(msg)
        except Exception as e:
            err = str(e)
        if err:
            self._send(400, "application/json", json.dumps({"error": err}).encode())
        else:
            self._send(200, "application/json", b'{"ok": true}')

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = -1
        try:
            while self.ui._server is not None:
                new, jpeg = self.ui.wait_frame(seq)
                if new == seq or not jpeg:
                    continue
                seq = new
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        except (IOError, OSError):
            pass                              # the browser went away
