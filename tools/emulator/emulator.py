#!/usr/bin/env python3
"""
Headless SeedSigner emulator for a development machine.

Runs the unchanged SeedSigner code of a source tree (this checkout, another checkout, or any branch or commit of the
repository) with virtual hardware in place of the Raspberry Pi modules:

- display: every frame sent to the 240 x 240 ST7789 screen is written to `<session>/screen.png` (when it changes,
  20 frames per second at most); `--record DIR` also keeps each distinct frame as a numbered PNG;
- buttons: RPi.GPIO is replaced by a table of pin levels; a `press` command holds a pin low for 150 ms (a click);
- camera: the preview and the still come from the image given by the `image` command, fitted to the 4:3 field of the
  OV5647 sensor (padded with its mean color); the still keeps the resolution of the image, reduced only above
  2592 x 1944;
- QR decoding (pyzbar), microSD detection and the screensaver are switched off.

Commands: one JSON line per connection on the Unix socket `<session>/ctl.sock`, one JSON line in reply:
{"cmd": "press", "key": "down"}, {"cmd": "image", "path": "page.jpg"} (former name: "photo"), {"cmd": "state"}, {"cmd": "quit"}.
`drive.py` sends them from the command line.

State: `<session>/state.json` (current view, last reading); log: `<session>/events.jsonl` (views, images, readings:
status and time, never the words). SeedSigner keeps its settings in `<session>/settings.json`; handwritten seeds are
enabled in a new session. The process stops after `--idle` seconds without a command.

    python tools/emulator/emulator.py --session DIR [--source TREE | --ref REF] [--image PAGE] [--record DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "seedsigner-emulator" / "trees"
NATIVE = "src/seedsigner/helpers/haller/native"
LIBRARY = "libhaller.so"

# Pins of the 40-pin header (HardwareButtonsConstants, board numbering, P1_REVISION 3)
KEYS = {"up": 31, "down": 35, "left": 29, "right": 37, "press": 33, "key1": 40, "key2": 38, "key3": 36}
SENSOR_RESOLUTION = (2592, 1944)
NO_PHOTO_COLOR = (60, 60, 60)

log = logging.getLogger("emulator")


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# --- source tree -------------------------------------------------------------------

def build_library(tree: Path) -> None:
    """Builds the engine library of `tree` when it is missing."""
    if not (tree / NATIVE / LIBRARY).exists():
        subprocess.run(["make", "-s", "-C", str(tree / NATIVE), LIBRARY], check=True)


def extract(ref: str, repo: Path = ROOT, cache: Path = CACHE) -> tuple[str, Path]:
    """
    Commit of `ref` in `repo` and a tree holding its `src/`, engine library built. The tree is extracted once per
    commit by `git archive` into `cache`; the work tree of the repository is not touched.
    """
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()
    try:
        sha = git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    except subprocess.CalledProcessError as e:
        raise ValueError(f"unknown branch or commit: {ref}") from e
    dest = cache / sha
    if (dest / NATIVE / LIBRARY).exists():
        return sha, dest
    if not git("ls-tree", "--name-only", sha, f"{NATIVE}/Makefile"):
        raise ValueError(f"{ref} ({sha[:12]}) has no engine under {NATIVE}")
    cache.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{sha[:12]}-", dir=cache))
    try:
        archive = subprocess.Popen(["git", "-C", str(repo), "archive", sha, "src"], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(tmp)], stdin=archive.stdout, check=True)
        if archive.wait() != 0:
            raise RuntimeError("git archive failed")
        build_library(tmp)
        if dest.exists():
            shutil.rmtree(tmp)
        else:
            tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return sha, dest


def describe(tree: Path) -> str | None:
    """Commit of a git work tree, or None."""
    done = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


# --- session -------------------------------------------------------------------------

class Session:
    """Shared state of the emulator: screen, pins, photo, log."""

    def __init__(self, directory: Path, source: str, idle: int, record: Path | None = None):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.pins = {pin: 1 for pin in KEYS.values()}
        self.idle = idle
        self.last_command = time.monotonic()
        self.photo_path: str | None = None
        self.photo = None            # upright RGB image
        self._raw_cache: dict = {}
        self._frame_bytes = None
        self._pending = None
        self._frame_event = threading.Event()
        self.record = record
        if record:
            record.mkdir(parents=True, exist_ok=True)
        self.state = {
            "pid": os.getpid(), "source": source, "commit": None, "status": "starting", "started": now_iso(),
            "frame": 0, "frame_at": None, "view": None, "last_input": None, "image": None, "idle_s": idle,
            "reading": None,
        }
        self.save_state()
        threading.Thread(target=self._frame_writer, daemon=True, name="emu-frames").start()

    # state and log
    def save_state(self, **changes) -> None:
        with self.lock:
            self.state.update(changes)
            write_atomic(self.dir / "state.json", json.dumps(self.state).encode())

    def event(self, kind: str, text: str, **extra) -> None:
        line = json.dumps({"t": now_iso(), "kind": kind, "text": text, **extra})
        with self.lock:
            with open(self.dir / "events.jsonl", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        log.info("%s: %s", kind, text)

    # screen
    def show(self, image) -> None:
        image = image.convert("RGB")
        data = image.tobytes()
        if data == self._frame_bytes:
            return
        self._frame_bytes = data
        self._pending = image.copy()
        self._frame_event.set()

    def _frame_writer(self) -> None:
        while True:
            self._frame_event.wait()
            self._frame_event.clear()
            image = self._pending
            if image is None:
                continue
            buf = io.BytesIO()
            image.save(buf, "PNG")
            png = buf.getvalue()
            write_atomic(self.dir / "screen.png", png)
            frame = self.state["frame"] + 1
            if self.record:
                write_atomic(self.record / f"{frame:04d}-{self.state.get('view') or 'start'}.png", png)
            self.save_state(frame=frame, frame_at=now_iso())
            time.sleep(0.05)

    # buttons
    def press(self, key: str, hold_ms: int = 150) -> None:
        pin = KEYS[key]
        self.pins[pin] = 0
        time.sleep(hold_ms / 1000)
        self.pins[pin] = 1

    # camera
    def set_photo(self, path: str | None) -> None:
        from PIL import Image, ImageOps
        photo = None
        if path:
            with Image.open(path) as im:
                photo = ImageOps.exif_transpose(im).convert("RGB")
        with self.lock:
            self.photo, self.photo_path, self._raw_cache = photo, path, {}
        self.save_state(image=os.path.basename(path) if path else None)
        self.event("image", f"in front of the camera: {os.path.basename(path)}" if path else "no image")

    def raw_frame(self, resolution, angle: int, native: bool = False):
        """
        Sensor image (sensor orientation, `resolution` = width x height) that a rotation by `angle` degrees, as done
        by Camera, makes upright.

        `native` (still): the photo keeps its own resolution, padded to the 4:3 field of the sensor with its mean
        color, and is only reduced when larger than `resolution`; an enlargement would add no detail and would change
        the reading against the one of the bench. Otherwise (preview) it fills `resolution`.
        """
        from PIL import Image
        key = (tuple(resolution), angle, native)
        with self.lock:
            cached = self._raw_cache.get(key)
            photo = self.photo
        if cached is not None:
            return cached
        width, height = resolution
        upright = (height, width) if angle % 180 == 90 else (width, height)
        if native and photo is not None:
            ratio = upright[0] / upright[1]
            if photo.width / photo.height > ratio:
                own = (photo.width, round(photo.width / ratio))
            else:
                own = (round(photo.height * ratio), photo.height)
            if own[0] < upright[0]:
                upright = own
        if photo is None:
            canvas = Image.new("RGB", upright, NO_PHOTO_COLOR)
        else:
            scale = min(upright[0] / photo.width, upright[1] / photo.height)
            size = (max(1, round(photo.width * scale)), max(1, round(photo.height * scale)))
            fitted = photo if size == photo.size else photo.resize(size, Image.LANCZOS)
            background = tuple(int(v) for v in photo.resize((1, 1), Image.BOX).getpixel((0, 0)))
            canvas = Image.new("RGB", upright, background)
            canvas.paste(fitted, ((upright[0] - size[0]) // 2, (upright[1] - size[1]) // 2))
        raw = canvas.rotate(-angle, expand=True)
        with self.lock:
            self._raw_cache[key] = raw
        return raw


# --- virtual hardware --------------------------------------------------------------------

def install_hardware_stubs(session: Session) -> None:
    gpio = types.ModuleType("RPi.GPIO")
    gpio.BOARD, gpio.BCM, gpio.IN, gpio.OUT = 10, 11, 1, 0
    gpio.PUD_UP, gpio.PUD_DOWN, gpio.LOW, gpio.HIGH = 22, 21, 0, 1
    gpio.FALLING, gpio.RISING, gpio.BOTH = 32, 31, 33
    gpio.RPI_INFO = {"P1_REVISION": 3}
    for name in ("setmode", "setup", "cleanup", "setwarnings", "output", "add_event_detect", "remove_event_detect"):
        setattr(gpio, name, lambda *a, **k: None)
    gpio.event_detected = lambda pin: False   # no edge: the views read the pin levels
    gpio.input = lambda pin: session.pins.get(pin, 1)

    class PWM:
        def __init__(self, *a, **k): pass
        def start(self, *a): pass
        def ChangeDutyCycle(self, *a): pass
        def stop(self): pass
    gpio.PWM = PWM
    rpi = types.ModuleType("RPi")
    rpi.GPIO = gpio
    sys.modules["RPi"], sys.modules["RPi.GPIO"] = rpi, gpio

    spidev = types.ModuleType("spidev")
    spidev.SpiDev = type("SpiDev", (), {"__init__": lambda self, *a, **k: None, "open": lambda self, *a: None,
                                        "writebytes": lambda self, *a: None, "writebytes2": lambda self, *a: None,
                                        "close": lambda self: None})
    sys.modules["spidev"] = spidev

    picamera = types.ModuleType("picamera")
    picamera.PiCameraError = type("PiCameraError", (Exception,), {})
    picamera.PiCamera = type("PiCamera", (), {})
    picamera_array = types.ModuleType("picamera.array")
    picamera_array.PiRGBArray = type("PiRGBArray", (), {})
    picamera.array = picamera_array
    sys.modules["picamera"], sys.modules["picamera.array"] = picamera, picamera_array

    # QR codes are not decoded (no libzbar needed).
    pyzbar_pkg = types.ModuleType("pyzbar")
    pyzbar_mod = types.ModuleType("pyzbar.pyzbar")
    pyzbar_mod.decode = lambda *a, **k: []
    pyzbar_mod.ZBarSymbol = types.SimpleNamespace(QRCODE=64)
    pyzbar_pkg.pyzbar = pyzbar_mod
    sys.modules["pyzbar"], sys.modules["pyzbar.pyzbar"] = pyzbar_pkg, pyzbar_mod


def install_display(session: Session) -> None:
    from seedsigner.hardware.displays import display_driver as dd

    class VirtualDisplay(dd.BaseDisplayDriver):
        display_type = "virtual"

        def show_image(self, image, x_start: int = 0, y_start: int = 0):
            session.show(image)

    original = dd.DisplayDriverFactory.instantiate_display_driver.__func__

    def instantiate(cls, display_type=dd.DISPLAY_TYPE__ST7789, width=None, height=None):
        if display_type != dd.DISPLAY_TYPE__ST7789:
            return original(cls, display_type, width, height)
        return VirtualDisplay(_width=width, _height=height)

    dd.DisplayDriverFactory.instantiate_display_driver = classmethod(instantiate)


def install_camera(session: Session) -> None:
    from PIL import Image
    from seedsigner.hardware.camera import Camera

    def angle(self) -> int:
        return (90 + (self._camera_rotation or 0)) % 360

    def start_single_frame_mode(self, resolution=(720, 480), framerate=24):
        self._emu_resolution = tuple(resolution)
        self._picamera = True

    def read_single_frame_preview(self, resolution=(320, 240)):
        if self._picamera is None:
            raise Exception("Must call start_single_frame_mode first.")
        time.sleep(1 / 12)
        return session.raw_frame(resolution, angle(self)).rotate(angle(self), expand=True)

    def capture_jpeg(self) -> bytes:
        if self._picamera is None:
            raise Exception("Must call start_single_frame_mode first.")
        raw = session.raw_frame(getattr(self, "_emu_resolution", SENSOR_RESOLUTION), angle(self), native=True)
        buf = io.BytesIO()
        raw.save(buf, "JPEG", quality=95)
        session.event("camera", f"still taken ({raw.width} x {raw.height}, {session.state.get('image') or 'no image'})")
        return buf.getvalue()

    def stop_single_frame_mode(self):
        self._picamera = None

    def start_video_stream_mode(self, resolution=(512, 384), framerate=12, format="bgr"):
        self._emu_stream = (tuple(resolution), framerate)

    def read_video_stream(self, as_image=False):
        stream = getattr(self, "_emu_stream", None)
        if not stream:
            raise Exception("Must call start_video_stream first.")
        resolution, framerate = stream
        time.sleep(1 / max(1, framerate))
        import numpy as np   # the video stream (QR scanning) only; numpy is not a requirement of SeedSigner
        frame = np.asarray(session.raw_frame(resolution, angle(self)))
        if not as_image:
            return frame
        return Image.fromarray(frame.astype("uint8"), "RGB").convert("RGBA").rotate(angle(self))

    def stop_video_stream_mode(self):
        self._emu_stream = None

    for fn in (start_single_frame_mode, read_single_frame_preview, capture_jpeg, stop_single_frame_mode,
               start_video_stream_mode, read_video_stream, stop_video_stream_mode):
        setattr(Camera, fn.__name__, fn)


def install_probes(session: Session) -> None:
    """Logs the views and the readings of the handwritten seed reader (status and time, never the words)."""
    from seedsigner.views.view import Destination

    run_view = Destination._run_view

    def logged_run_view(self):
        name = self.View_cls.__name__ if self.View_cls else None
        if name != session.state.get("view"):
            session.save_state(view=name)
            session.event("view", name or "?")
        return run_view(self)

    Destination._run_view = logged_run_view

    try:
        from seedsigner.helpers import haller
    except ImportError:
        return
    read = haller.read

    def timed_read(photo, *args, **kwargs):
        session.save_state(reading={"status": "running", "started": now_iso()})
        session.event("reading", f"started ({photo.width} x {photo.height})")
        start = time.perf_counter()
        try:
            reading = read(photo, *args, **kwargs)
        except Exception as e:
            seconds = round(time.perf_counter() - start, 2)
            session.save_state(reading={"status": type(e).__name__, "seconds": seconds})
            session.event("reading", f"error {type(e).__name__}", seconds=seconds)
            raise
        seconds = round(time.perf_counter() - start, 2)
        # the same keys as the state of the ESP32-P4 emulator (tools/esp32p4/emulator)
        summary = {"status": reading.status.name.lower(), "verified": reading.verified,
                   "failure": reading.failure.name.lower() if reading.failure is not None else None,
                   "count": len(reading.words) or reading.found_count, "checksum_valid": reading.checksum_valid,
                   "fingerprint": reading.fingerprint.name.lower(), "check_code": reading.check_code.name.lower(),
                   "review_optional": reading.review_optional, "to_review": sorted(i + 1 for i in reading.doubtful),
                   "seconds": seconds}
        session.save_state(reading=summary)
        session.event("reading", f"{summary['count']} words, {summary['status']}, "
                                 f"{'verified' if reading.verified else 'not verified'}", seconds=seconds)
        return reading

    haller.read = timed_read


# --- commands ------------------------------------------------------------------------------

class CommandServer:
    def __init__(self, session: Session):
        self.session = session
        self.queue: list[tuple[str, int]] = []
        self.queue_event = threading.Event()
        self.path = session.dir / "ctl.sock"
        if self.path.exists() or self.path.is_symlink():
            self.path.unlink()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self.sock.listen(8)
        threading.Thread(target=self._serve, daemon=True, name="emu-ctl").start()
        threading.Thread(target=self._press_keys, daemon=True, name="emu-keys").start()

    def _serve(self) -> None:
        while True:
            conn, _ = self.sock.accept()
            with conn:
                try:
                    conn.settimeout(5)
                    data = b""
                    while not data.endswith(b"\n") and len(data) < 65536:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        data += chunk
                    reply = self.handle(json.loads(data.decode() or "{}"))
                except Exception as e:
                    reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                try:
                    conn.sendall((json.dumps(reply) + "\n").encode())
                except OSError:
                    pass

    def handle(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        session = self.session
        session.last_command = time.monotonic()
        if cmd == "press":
            key = msg.get("key")
            if key not in KEYS:
                return {"ok": False, "error": f"unknown key: {key}"}
            self.queue.append((key, int(msg.get("hold_ms", 150))))
            self.queue_event.set()
            return {"ok": True, "queued": len(self.queue)}
        if cmd in ("image", "photo"):
            path = msg.get("path")
            if path and not Path(path).is_file():
                return {"ok": False, "error": f"image not found: {path}"}
            session.set_photo(path)
            return {"ok": True}
        if cmd == "state":
            return {"ok": True, "state": session.state, "pending_keys": len(self.queue)}
        if cmd == "ping":
            return {"ok": True}
        if cmd == "quit":
            threading.Thread(target=shutdown, args=(session, "quit command", 0, 0.3), daemon=True).start()
            return {"ok": True}
        return {"ok": False, "error": f"unknown command: {cmd}"}

    def _press_keys(self) -> None:
        while True:
            self.queue_event.wait()
            while self.queue:
                key, hold = self.queue[0]
                self.session.save_state(last_input=now_iso())
                self.session.press(key, hold)
                time.sleep(0.12)   # release: SeedSigner sees the key up before the next press
                self.queue.pop(0)
            self.queue_event.clear()


def shutdown(session: Session, reason: str, code: int = 0, delay: float = 0) -> None:
    time.sleep(delay)   # lets the reply of a quit command go out
    session.event("stop", reason)
    session.save_state(status="stopped", stopped=now_iso())
    try:
        (session.dir / "ctl.sock").unlink()
    except OSError:
        pass
    os._exit(code)


def watchdog(session: Session) -> None:
    while True:
        time.sleep(5)
        if time.monotonic() - session.last_command > session.idle:
            shutdown(session, f"no command for {session.idle} s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--session", required=True, type=Path, help="directory of the session (state, screen, log)")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--source", type=Path, default=ROOT,
                       help="root of a SeedSigner source tree (default: this checkout)")
    where.add_argument("--ref", help="branch or commit of this repository, extracted by git archive into "
                                     f"{CACHE} (the work tree is not touched)")
    parser.add_argument("--image", "--photo", dest="image", help="image in front of the camera at start (--photo: former name)")
    parser.add_argument("--record", type=Path, help="keep every distinct frame of the screen in this directory")
    parser.add_argument("--idle", type=int, default=1200, help="stop after N seconds without a command")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    logging.getLogger("PIL").setLevel(logging.WARNING)

    session = Session(args.session.resolve(), args.ref or str(args.source.resolve()), args.idle,
                      args.record.resolve() if args.record else None)
    signal.signal(signal.SIGTERM, lambda *_: shutdown(session, "SIGTERM"))
    try:
        if args.ref:
            session.event("prepare", f"extracting {args.ref}")
            sha, tree = extract(args.ref)
        else:
            tree = args.source.resolve()
            sha = describe(tree)
            build_library(tree)
    except Exception as e:
        session.event("error", f"source tree not ready: {e}")
        session.save_state(status="crashed", error=str(e))
        sys.exit(2)
    session.save_state(commit=sha[:12] if sha else None)

    os.chdir(session.dir)   # SeedSigner reads and writes settings.json in the current directory
    settings = session.dir / "settings.json"
    if not settings.exists():
        # persistent settings, handwritten seeds enabled (disabled by default in SeedSigner)
        settings.write_text(json.dumps({"persistent_settings": "E", "handwritten_seeds": "E"}))
    sys.path.insert(0, str(tree / "src"))
    install_hardware_stubs(session)
    install_display(session)
    install_camera(session)
    install_probes(session)
    if args.image:
        session.set_photo(str(Path(args.image).resolve()))

    CommandServer(session)
    threading.Thread(target=watchdog, args=(session,), daemon=True, name="emu-idle").start()

    from seedsigner.controller import Controller
    from seedsigner.hardware.microsd import MicroSD
    MicroSD.start_detection = lambda self: None

    controller = Controller.get_instance()
    controller.screensaver_activation_ms = 10 ** 12   # its animation would rewrite the screen all the time
    session.save_state(status="running")
    session.event("ready", f"SeedSigner from {session.state['source']} ({session.state['commit'] or 'no git'})")
    try:
        controller.start()
    except BaseException:
        (session.dir / "crash.txt").write_text(traceback.format_exc(), encoding="utf-8")
        session.event("error", "SeedSigner stopped on an exception (crash.txt)")
        session.save_state(status="crashed")
        raise


if __name__ == "__main__":
    main()
