#!/usr/bin/env python3
"""
PC emulator of the SeedSigner MicroPython application of the Waveshare ESP32-P4-WIFI6-Touch-LCD-4.3 board, with the
reading of handwritten seeds: supervisor and command line client. Build the binary with build.sh first.

    emulator.py start --binary BIN [--image PAGE] [--session DIR]   start in the background, wait for the first screen
    emulator.py tap X Y [X Y ...] [--then KIND]                     taps on the 800 x 480 touch screen
    emulator.py swipe X0 Y0 X1 Y1 [--ms 300]
    emulator.py image [PAGE]                                        image in front of the camera (none: test pattern)
    emulator.py wait (--view NAME | --event KIND) [--timeout 120]
    emulator.py screenshot OUT.png [--scale 1]
    emulator.py state
    emulator.py stop

Every command takes --session DIR (default: $ESP32_EMULATOR_SESSION, else ~/.cache/seedsigner-esp32-emulator/session).
In the session directory: flash/ (internal file system of the board), sd/ (microSD card: settings.json of
SeedSigner), camera.rgb565 (the image in front of the camera), screen.png, state.json, events.jsonl (views, camera,
readings: status and checks, never the words), console.log (output of MicroPython), ctl.sock (commands of this
client, JSON lines) and emu.sock (socket of the MicroPython process). Requirements: Python 3.10 or later, Pillow and
numpy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SESSION = Path(os.environ.get("ESP32_EMULATOR_SESSION",
                                      Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                                      / "seedsigner-esp32-emulator" / "session"))
W, H = 800, 480                 # landscape screen
CAM_W, CAM_H = 960, 1280        # whole field of the sensor in the orientation of the screen (still of the reader)
# /main.py of the board: the launcher of the SeedSigner application (tools/_launcher.py of the builder)
MAIN_PY = ("import sys\nsys.path.insert(0, '/overlay')\n"
           "try:\n    from seedsigner.controller import Controller\n    _c = Controller.get_instance()\n"
           "    _c.start()\nexcept Exception as e:\n    sys.print_exception(e)\n"
           "    print('[main] Controller exited via exception; dropping to REPL.')\n")
CHECK_STATES = ("absent", "unreadable", "match", "mismatch")


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def photo_rgb565(path: str | None) -> bytes | None:
    """
    Photo in front of the camera in the format the reader gets from the sensor of the board: 960 x 1280 RGB565
    (little-endian), EXIF orientation applied, enlarged or reduced to fit the field (the page fills the frame, as the
    user is asked to do), padded with its mean color. RGB565 by truncation, as the output of the ISP.
    """
    if not path:
        return None
    import numpy as np
    from PIL import Image, ImageOps, ImageStat
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    s = min(CAM_W / img.width, CAM_H / img.height)
    size = (max(1, round(img.width * s)), max(1, round(img.height * s)))
    img = img.resize(size, Image.LANCZOS)
    mean = tuple(int(v) for v in ImageStat.Stat(img).mean)
    canvas = Image.new("RGB", (CAM_W, CAM_H), mean)
    canvas.paste(img, ((CAM_W - size[0]) // 2, (CAM_H - size[1]) // 2))
    a = np.asarray(canvas, dtype=np.uint16)
    v = ((a[..., 0] >> 3) << 11) | ((a[..., 1] >> 2) << 5) | (a[..., 2] >> 3)
    return v.astype("<u2").tobytes()


# --- supervisor (background process) -----------------------------------------------------------

class Supervisor:
    def __init__(self, directory: Path, binary: Path, idle: int):
        self.dir = directory
        self.binary = binary
        self.idle = idle
        self.lock = threading.Lock()
        self.last_command = time.monotonic()
        self.proc: subprocess.Popen | None = None
        self.stopping = False
        self.state = {"pid": os.getpid(), "binary": str(binary), "status": "starting", "started": now_iso(),
                      "frame": 0, "frame_at": None, "view": None, "last_input": None, "image": None, "idle_s": idle,
                      "reading": None, "psram": None, "screen": [W, H]}
        self.save_state()

    def save_state(self, **changes) -> None:
        with self.lock:
            self.state.update(changes)
            write_atomic(self.dir / "state.json", json.dumps(self.state).encode())

    def event(self, kind: str, text: str, **extra) -> None:
        line = json.dumps({"t": now_iso(), "kind": kind, "text": text, **extra})
        with self.lock:
            with open(self.dir / "events.jsonl", "a", encoding="utf-8") as f:
                f.write(line + "\n")

    # MicroPython process
    def prepare(self) -> None:
        flash, sd = self.dir / "flash", self.dir / "sd"
        flash.mkdir(exist_ok=True)
        sd.mkdir(exist_ok=True)
        (flash / "main.py").write_text(MAIN_PY)
        settings = sd / "settings.json"
        if not settings.exists():
            # settings kept on the microSD card, handwritten seeds enabled (an advanced setting, off by default)
            settings.write_text(json.dumps({"persistent_settings": "E", "handwritten_seeds": "E"}))

    def start_process(self) -> None:
        env = {"PATH": "/usr/bin:/bin", "EMU_DIR": str(self.dir), "HOME": str(self.dir), "LANG": "C.UTF-8"}
        for k in ("EMU_PSRAM_BYTES", "EMU_PY_HEAP_SCALE", "EMU_CAM_PSRAM_BYTES", "EMU_LOG"):
            if k in os.environ:
                env[k] = os.environ[k]
        log = open(self.dir / "console.log", "ab")
        log.write(f"\n=== start {now_iso()} ===\n".encode())
        log.flush()
        self.proc = subprocess.Popen(
            [str(self.binary), "-X", "heapsize=64K", str(HERE / "emu_boot.py"), str(self.dir / "flash"),
             str(self.dir / "sd")],
            cwd=self.dir, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)

    def emu(self, line: str, timeout: float = 10) -> str:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(self.dir / "emu.sock"))
            s.sendall((line + "\n").encode())
            data = b""
            while not data.endswith(b"\n"):
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
        reply = data.decode().strip()
        if not reply.startswith("ok"):
            raise RuntimeError(reply or "no reply")
        return reply[2:].strip()

    def set_photo(self, path: str | None) -> None:
        data = photo_rgb565(path)
        target = self.dir / "camera.rgb565"
        if data is None:
            target.unlink(missing_ok=True)
        else:
            write_atomic(target, data)
        self.save_state(image=os.path.basename(path) if path else None)
        self.event("image", f"in front of the camera: {os.path.basename(path)}" if path else "no image (test pattern)")

    # follow the log of the process, the screen and the PSRAM
    def follow(self) -> None:
        raw = self.dir / "emu_events.jsonl"
        pos = raw.stat().st_size if raw.exists() else 0
        screen = self.dir / "screen.png"
        last_mtime = last_mem = 0.0
        while not self.stopping:
            changes = {}
            try:
                m = screen.stat().st_mtime
                if m != last_mtime:
                    last_mtime = m
                    changes.update(frame=self.state["frame"] + 1, frame_at=now_iso())
            except OSError:
                pass
            if raw.exists() and raw.stat().st_size > pos:
                with open(raw, encoding="utf-8") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
                for line in chunk.splitlines():
                    try:
                        changes.update(self.translate(json.loads(line)))
                    except ValueError:
                        continue
            # after a reading, the PSRAM is read at once: its peak goes into the state with the reading
            if time.monotonic() - last_mem > 5 or "reading" in changes:
                last_mem = time.monotonic()
                try:
                    t, u, p = (int(v) for v in self.emu("mem", timeout=2).split())
                    changes["psram"] = {"total": t, "used": u, "peak": p}
                except (OSError, RuntimeError, ValueError):
                    pass
            if changes:
                self.save_state(**changes)
            time.sleep(0.2)

    def translate(self, ev: dict) -> dict:
        kind = ev.get("ev")
        if kind == "view":
            self.event("view", ev.get("view", "?"))
            return {"view": ev.get("view")}
        if kind == "reading":
            fp, code = ev.get("fingerprint", 0), ev.get("check_code", 0)
            # the same keys as the state of the Raspberry Pi emulator (tools/emulator)
            status, failure = ev.get("status"), ev.get("failure")
            status = status.lower() if isinstance(status, str) else status
            reading = {"status": status, "verified": status == "verified",
                       "failure": failure.lower() if isinstance(failure, str) else failure, "count": ev.get("count"),
                       "checksum_valid": ev.get("checksum_valid"),
                       "fingerprint": CHECK_STATES[fp] if 0 <= fp < 4 else fp,
                       "check_code": CHECK_STATES[code] if 0 <= code < 4 else code,
                       "review_optional": ev.get("review_optional"), "to_review": ev.get("to_review"),
                       "seconds": round(ev.get("ms", 0) / 1000, 2)}
            self.event("reading", f"{reading['status']}, {reading['count']} words, fingerprint "
                       f"{reading['fingerprint']}, Word Check Code {reading['check_code']}, "
                       f"{reading['seconds']} s on this machine")
            return {"reading": reading}
        if kind in ("camera_start", "camera_capture", "camera_stop", "camera_photo"):
            self.event("camera", kind[len("camera_"):])
        elif kind == "psram":
            self.event("psram", f"simulated PSRAM at start: {ev.get('used', 0) / 1e6:.1f} MB used of "
                       f"{ev.get('total', 0) / 1e6:.1f} MB")
        elif kind == "reset":
            self.event("reset", "reset asked by the application")
        return {}

    # commands of the client (ctl.sock, JSON lines)
    def handle(self, msg: dict) -> dict:
        self.last_command = time.monotonic()
        cmd = msg.get("cmd")
        if cmd == "tap":
            x, y = int(msg["x"]), int(msg["y"])
            if not (0 <= x < W and 0 <= y < H):
                return {"ok": False, "error": "point outside the screen"}
            self.emu(f"tap {x} {y}")
            self.save_state(last_input=f"tap {x},{y}")
            return {"ok": True}
        if cmd == "swipe":
            a = [int(msg[k]) for k in ("x0", "y0", "x1", "y1")]
            self.emu("swipe %d %d %d %d %d" % (*a, int(msg.get("ms", 300))), timeout=15)
            self.save_state(last_input="swipe")
            return {"ok": True}
        if cmd in ("image", "photo"):
            path = msg.get("path")
            if path and not Path(path).is_file():
                return {"ok": False, "error": f"image not found: {path}"}
            self.set_photo(path)
            return {"ok": True}
        if cmd in ("state", "ping"):
            return {"ok": True, "state": self.state}
        if cmd == "quit":
            threading.Thread(target=self.shutdown, args=("quit command", 0, 0.3), daemon=True).start()
            return {"ok": True}
        return {"ok": False, "error": f"unknown command: {cmd}"}

    def serve(self) -> None:
        path = self.dir / "ctl.sock"
        path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(path))
        os.chmod(path, 0o600)
        srv.listen(8)
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn: socket.socket) -> None:
        with conn:
            f = conn.makefile("rwb")
            for line in f:
                try:
                    reply = self.handle(json.loads(line))
                except Exception as e:   # error reply to the client; the supervisor goes on
                    reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                f.write((json.dumps(reply) + "\n").encode())
                f.flush()

    def shutdown(self, reason: str, code: int = 0, delay: float = 0) -> None:
        time.sleep(delay)   # lets the reply of a quit command go out
        self.stopping = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.event("stop", reason)
        self.save_state(status="stopped", stopped=now_iso())
        (self.dir / "ctl.sock").unlink(missing_ok=True)
        os._exit(code)

    def run(self, photo: str | None) -> None:
        self.prepare()
        self.set_photo(photo)
        signal.signal(signal.SIGTERM, lambda *_: self.shutdown("SIGTERM"))
        threading.Thread(target=self.serve, daemon=True).start()
        self.start_process()
        threading.Thread(target=self.follow, daemon=True).start()
        self.save_state(status="running")
        while True:
            time.sleep(1)
            if self.proc.poll() is not None:
                code = self.proc.returncode
                self.event("exit", f"MicroPython process ended (code {code}): see console.log")
                self.stopping = True
                self.save_state(status="crashed" if code else "stopped", stopped=now_iso(), exit_code=code)
                os._exit(1 if code else 0)
            if time.monotonic() - self.last_command > self.idle:
                self.shutdown(f"no command for {self.idle} s")


# --- client ------------------------------------------------------------------------------------------

class NotRunning(ConnectionError):
    pass


def send(session: Path, msg: dict, timeout: float = 20) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            s.connect(str(session / "ctl.sock"))
        except (FileNotFoundError, ConnectionRefusedError) as e:
            raise NotRunning(f"no emulator running in {session} (start it first)") from e
        s.sendall((json.dumps(msg) + "\n").encode())
        data = b""
        while not data.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data.decode() or "{}")


def state(session: Path) -> dict:
    try:
        return json.loads((session / "state.json").read_text())
    except (OSError, ValueError):
        return {}


def alive(session: Path) -> bool:
    try:
        return send(session, {"cmd": "ping"}, timeout=2).get("ok", False)
    except (OSError, ValueError):
        return False


def stop(session: Path, timeout: float = 10) -> None:
    pid = state(session).get("pid")
    if alive(session):
        try:
            send(session, {"cmd": "quit"})
        except (OSError, ValueError):
            pass
    elif pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    deadline = time.monotonic() + timeout
    while pid and time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.2)


def tail(path: Path, lines: int = 15) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def start(session: Path, binary: Path, photo: str | None, idle: int, timeout: float = 120) -> int:
    if photo and not Path(photo).is_file():
        print(f"image not found: {Path(photo).resolve()}", file=sys.stderr)
        return 1
    missing = [m for m in ("numpy", "PIL") if importlib.util.find_spec(m) is None]
    if missing:
        print(f"missing Python modules: {', '.join('Pillow' if m == 'PIL' else m for m in missing)} "
              f"(pip install Pillow numpy)", file=sys.stderr)
        return 1
    if not binary.is_file():
        print(f"{binary}: no emulator binary (build it with tools/esp32p4/emulator/build.sh)", file=sys.stderr)
        return 1
    stop(session)
    session.mkdir(parents=True, exist_ok=True)
    for name in ("state.json", "events.jsonl", "emu_events.jsonl", "screen.png"):
        (session / name).unlink(missing_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--session", str(session), "serve", "--binary", str(binary),
           "--idle", str(idle)]
    if photo:
        cmd += ["--image", str(Path(photo).resolve())]
    with open(session / "supervisor.log", "ab") as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = state(session)
        if current.get("status") == "running" and current.get("view") and alive(session):
            print(json.dumps({"pid": proc.pid, "view": current["view"]}))
            return 0
        if proc.poll() is not None or current.get("status") in ("crashed", "stopped"):
            break
        time.sleep(0.3)
    print(f"the emulator did not start", file=sys.stderr)
    for name in ("supervisor.log", "console.log"):
        text = tail(session / name)
        if text:
            print(f"--- end of {session / name}\n{text}", file=sys.stderr)
    return 1


def events_size(session: Path) -> int:
    path = session / "events.jsonl"
    return path.stat().st_size if path.exists() else 0


def wait(session: Path, view: str | None, kind: str | None, timeout: float, start_at: int) -> int:
    """Waits for the view `view`, or for an event `kind` written after byte `start_at` of the log."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = state(session)
        if view and current.get("view") == view:
            print(json.dumps(current))
            return 0
        if kind and (session / "events.jsonl").exists():
            with open(session / "events.jsonl", encoding="utf-8") as f:
                f.seek(start_at)
                if any(json.loads(l).get("kind") == kind for l in f.read().splitlines() if l.strip()):
                    print(json.dumps(current))
                    return 0
        if current.get("status") in ("crashed", "stopped"):
            print(f"emulator {current.get('status')}", file=sys.stderr)
            return 1
        time.sleep(0.3)
    print(f"timeout: the view is {state(session).get('view')}", file=sys.stderr)
    return 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", type=Path, default=DEFAULT_SESSION)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("start", "serve"):
        sp = sub.add_parser(name)
        sp.add_argument("--binary", type=Path, required=True, help="micropython-esp32 built by build.sh")
        sp.add_argument("--image", "--photo", dest="image", help="image in front of the camera (--photo: former name)")
        sp.add_argument("--idle", type=int, default=1200, help="stop after N seconds without a command")
    sub.add_parser("stop")
    sp = sub.add_parser("tap")
    sp.add_argument("points", nargs="+", type=int)
    sp.add_argument("--gap", type=float, default=0.3, help="seconds between two taps")
    sp.add_argument("--then", help="then wait for an event of this kind (for example reading)")
    sp.add_argument("--timeout", type=float, default=120)
    sp = sub.add_parser("swipe")
    sp.add_argument("points", nargs=4, type=int)
    sp.add_argument("--ms", type=int, default=300)
    sp = sub.add_parser("image", aliases=["photo"])
    sp.add_argument("path", nargs="?", help="no path: the test pattern")
    sp = sub.add_parser("wait")
    sp.add_argument("--view")
    sp.add_argument("--event")
    sp.add_argument("--timeout", type=float, default=120)
    sp = sub.add_parser("screenshot")
    sp.add_argument("out")
    sp.add_argument("--scale", type=int, default=1)
    sub.add_parser("state")
    a = p.parse_args(argv)
    session = a.session.resolve()

    if a.action == "serve":
        Supervisor(session, a.binary.resolve(), a.idle).run(a.image)
        return 0
    if a.action == "start":
        return start(session, a.binary.resolve(), a.image, a.idle)
    if a.action == "stop":
        stop(session)
        return 0
    if a.action in ("tap", "swipe", "image", "photo"):
        start_at = events_size(session)
        if a.action == "tap":
            if len(a.points) % 2:
                print("coordinates go by pairs: X Y", file=sys.stderr)
                return 2
            msgs = [{"cmd": "tap", "x": x, "y": y} for x, y in zip(a.points[::2], a.points[1::2])]
        elif a.action == "swipe":
            msgs = [dict(zip(("x0", "y0", "x1", "y1"), a.points), cmd="swipe", ms=a.ms)]
        else:
            msgs = [{"cmd": "image", "path": str(Path(a.path).resolve()) if a.path else None}]
        for msg in msgs:
            reply = send(session, msg, timeout=60)
            if not reply.get("ok"):
                print(reply.get("error"), file=sys.stderr)
                return 1
            if a.action == "tap":
                time.sleep(a.gap)
        if a.action == "tap" and a.then:
            return wait(session, None, a.then, a.timeout, start_at)
        return 0
    if a.action == "wait":
        if not (a.view or a.event):
            print("--view or --event", file=sys.stderr)
            return 2
        return wait(session, a.view, a.event, a.timeout, 0 if a.view else events_size(session))
    if a.action == "screenshot":
        from PIL import Image
        if not (session / "screen.png").exists():
            print(f"no screen in {session}: is the emulator running? (state, start)", file=sys.stderr)
            return 1
        with Image.open(session / "screen.png") as im:
            im = im.convert("RGB")
            if a.scale > 1:
                im = im.resize((im.width * a.scale, im.height * a.scale), Image.NEAREST)
            im.save(a.out)
        print(a.out)
        return 0
    if a.action == "state":
        print(json.dumps(state(session), indent=1))
        return 0
    return 2


def run(argv=None) -> int:
    try:
        return main(argv)
    except NotRunning as e:
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run())
