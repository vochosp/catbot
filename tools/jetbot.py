#!/usr/bin/env python3
"""Talk to the JetBot's Jupyter server from your laptop.

    python tools/jetbot.py status                 # is the bot reachable, which files differ
    python tools/jetbot.py upload [files...]      # copy project files to the bot (default: all code)
    python tools/jetbot.py upload --notebook      # ... including catbot.ipynb
    python tools/jetbot.py tests                  # run the unit tests ON the bot
    python tools/jetbot.py run script.py          # run a script on the bot in a throw-away kernel
    python tools/jetbot.py grab NAME [N]          # save N raw camera frames (default 20) from the
                                                  # notebook's running kernel to tools/grabs/NAME.npz

Settings come from environment variables, or from a `.env` file in the project folder (git-ignored,
so nothing secret is stored in the repo; copy `.env.example` to `.env` and fill it in):
    JETBOT_HOST      bot address, e.g. 10.67.222.167 (port 8888 is added) - changes between networks
    JETBOT_PASSWORD  the Jupyter password of the bot

Only `run`, `tests` and `grab` need the package `websocket-client` (pip install websocket-client).
The project lives in /workspace/catbot on the bot (Jupyter path `catbot/`).
"""
import base64
import http.cookiejar
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE = "catbot"                       # folder on the bot, relative to the Jupyter root
CODE = ["cat_brain.py", "catbot.py", "webui.py", "web/index.html", "web/photos.html", "web/app.js", "web/tailwind.js", "obstacle_net.py", "train_obstacle.py", "camera_fix.py", "beacon_tracker.py", "test_catbot.py",
        "fixtures/laser_frames.npz", "fixtures/stall_clips.npz", "fixtures/wall_frames.npz"]
NOTEBOOK = "catbot.ipynb"


def _load_env():
    """Read KEY=VALUE lines from the project's .env file; real environment variables win."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class Bot(object):
    def __init__(self):
        _load_env()
        host = os.environ.get("JETBOT_HOST")
        self.password = os.environ.get("JETBOT_PASSWORD")
        if not host or not self.password:
            sys.exit("Set JETBOT_HOST (bot IP) and JETBOT_PASSWORD (Jupyter password) first.")
        self.host = host if ":" in host else host + ":8888"
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))
        try:
            self.opener.open("http://%s/login" % self.host, timeout=10).read()
        except OSError as e:
            sys.exit("Cannot reach the bot at %s (%s).\nIs it switched on, on the same network, and is "
                     "JETBOT_HOST its current IP?" % (self.host, e))
        form = "_xsrf=%s&password=%s" % (self.xsrf(), urllib.request.quote(self.password, safe=""))
        try:
            self.opener.open(urllib.request.Request("http://%s/login" % self.host, data=form.encode()),
                             timeout=15).read()
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303):      # a redirect is the normal answer to a login
                raise
        try:
            self.api("GET", "/api/kernels")        # proves we are logged in
        except urllib.error.HTTPError:
            sys.exit("Login failed: wrong JETBOT_PASSWORD?")

    def xsrf(self):
        return [c.value for c in self.jar if c.name == "_xsrf"][0]

    def cookie(self):
        return "; ".join("%s=%s" % (c.name, c.value) for c in self.jar)

    def api(self, method, path, body=None):
        req = urllib.request.Request(
            "http://%s%s" % (self.host, path), method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"X-XSRFToken": self.xsrf(), "Content-Type": "application/json"})
        data = self.opener.open(req, timeout=60).read()
        return json.loads(data) if data else None

    # -- files -------------------------------------------------------------
    def get_text(self, path):
        try:
            return self.api("GET", "/api/contents/%s/%s?content=1" % (REMOTE, path))["content"]
        except Exception:
            return None

    def put(self, path, local):
        if path.endswith(".ipynb"):
            body = {"type": "notebook", "content": json.load(open(local))}
        elif path.endswith(".npz") or path.endswith(".png"):
            body = {"type": "file", "format": "base64",
                    "content": base64.b64encode(open(local, "rb").read()).decode()}
        else:
            body = {"type": "file", "format": "text", "content": open(local, encoding="utf-8").read()}
        if "/" in path:                              # make sure the sub-folder (e.g. web/) exists
            folder = path.rsplit("/", 1)[0]
            try:
                self.api("GET", "/api/contents/%s/%s?content=0" % (REMOTE, folder))
            except urllib.error.HTTPError:
                self.api("PUT", "/api/contents/%s/%s" % (REMOTE, folder), {"type": "directory"})
        self.api("PUT", "/api/contents/%s/%s" % (REMOTE, path), body)

    def get_bytes(self, path):
        d = self.api("GET", "/api/contents/%s/%s?content=1" % (REMOTE, path))
        return base64.b64decode(d["content"])

    # -- code execution ------------------------------------------------------
    def execute(self, code, kernel_id=None):
        """Run code in a kernel (a throw-away one unless kernel_id is given), print its output."""
        import websocket
        own = kernel_id is None
        kernel = {"id": kernel_id} if kernel_id else self.api("POST", "/api/kernels", {"name": "python3"})
        try:
            ws = websocket.create_connection(
                "ws://%s/api/kernels/%s/channels" % (self.host, kernel["id"]),
                header=["Cookie: " + self.cookie()], timeout=600)
            mid = uuid.uuid4().hex
            ws.send(json.dumps({
                "header": {"msg_id": mid, "msg_type": "execute_request", "username": "",
                           "session": uuid.uuid4().hex, "version": "5.3"},
                "parent_header": {}, "metadata": {}, "channel": "shell",
                "content": {"code": code, "silent": False, "store_history": False,
                            "user_expressions": {}, "allow_stdin": False}}))
            while True:
                raw = ws.recv()
                if not isinstance(raw, str):        # the notebook streams binary image updates
                    continue
                m = json.loads(raw)
                if m.get("parent_header", {}).get("msg_id") != mid:
                    continue
                kind, c = m["msg_type"], m["content"]
                if kind == "stream":
                    sys.stdout.write(c["text"])
                elif kind == "error":
                    print("\n".join(re.sub(r"\x1b\[[0-9;]*m", "", l) for l in c["traceback"]))
                elif kind == "execute_result":
                    print(c["data"].get("text/plain"))
                elif kind == "status" and c["execution_state"] == "idle":
                    break
        finally:
            if own:
                self.api("DELETE", "/api/kernels/" + kernel["id"])


def cmd_status(bot):
    print("bot reachable at", bot.host)
    for name in CODE + [NOTEBOOK]:
        remote = bot.get_text(name) if not name.endswith(".npz") else None
        if name.endswith(".npz"):
            state = "(binary, not compared)"
        elif remote is None:
            state = "MISSING on bot"
        elif name.endswith(".ipynb"):
            state = "present (notebook not compared)"
        else:
            state = "same" if remote == open(os.path.join(ROOT, name)).read() else "DIFFERS"
        print("  %-28s %s" % (name, state))


def cmd_upload(bot, args):
    with_nb = "--notebook" in args
    files = [a for a in args if not a.startswith("--")] or CODE + ([NOTEBOOK] if with_nb else [])
    for name in files:
        bot.put(name, os.path.join(ROOT, name))
        print("uploaded", name)
    if NOTEBOOK in files:
        print("Now in Jupyter: File > Reload Notebook from Disk (an open tab would overwrite it),\n"
              "then restart the kernel and run all cells.")
    elif files:
        print("Restart the notebook kernel and run all cells to load the new code.")


def cmd_run(bot, script):
    bot.execute(open(script).read())


def cmd_tests(bot):
    bot.execute("import subprocess\nprint(subprocess.run('cd /workspace/catbot && timeout -s INT 300 "
                "python3 -u -m unittest test_catbot 2>&1 | tail -25', shell=True, "
                "stdout=subprocess.PIPE, universal_newlines=True).stdout)")


def cmd_grab(bot, name, count):
    """Frames come from the notebook's own kernel, because it holds the camera."""
    kernels = bot.api("GET", "/api/kernels")
    if not kernels:
        sys.exit("No running notebook kernel: open catbot.ipynb and run the cells first.")
    remote = "snaps/%s.npz" % name
    bot.execute(
        "import os, time, numpy as np\nos.makedirs('/workspace/catbot/snaps', exist_ok=True)\n"
        "fr = []\nfor _ in range(%d):\n    fr.append(camera.value.copy()); time.sleep(0.1)\n"
        "np.savez_compressed('/workspace/catbot/%s', raw=np.stack(fr)); print('saved', len(fr), 'frames')\n"
        % (count, remote), kernel_id=kernels[0]["id"])
    out = os.path.join(ROOT, "tools", "grabs")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name + ".npz")
    open(path, "wb").write(bot.get_bytes(remote))
    print("downloaded", path, "(raw camera frames, apply CameraFix before analysing)")


def main(argv):
    if not argv or argv[0] not in ("status", "upload", "run", "tests", "grab"):
        print(__doc__)
        return 1
    bot, cmd, rest = Bot(), argv[0], argv[1:]
    if cmd == "status":
        cmd_status(bot)
    elif cmd == "upload":
        cmd_upload(bot, rest)
    elif cmd == "run":
        cmd_run(bot, rest[0])
    elif cmd == "tests":
        cmd_tests(bot)
    else:
        cmd_grab(bot, rest[0], int(rest[1]) if len(rest) > 1 else 20)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
