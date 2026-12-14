#!/usr/bin/env python3
"""
Command line client of the headless SeedSigner emulator (emulator.py).

    drive.py start [--source TREE | --ref REF] [--image PAGE] [--record DIR]   start the emulator in the background
    drive.py keys up down press ...                                           press keys, one after the other
    drive.py image PAGE                                                       put an image in front of the camera
    drive.py wait VIEW [--timeout 60]                                         wait until VIEW is on the screen
    drive.py screenshot OUT.png [--scale 3]                                   copy of the screen (sharp pixels)
    drive.py state                                                            current view and last reading (JSON)
    drive.py stop

Keys: up down left right press key1 key2 key3. Every command takes --session DIR (default:
$SEEDSIGNER_EMULATOR_SESSION, else ~/.cache/seedsigner-emulator/session); one emulator runs per session directory.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SESSION = Path(os.environ.get("SEEDSIGNER_EMULATOR_SESSION",
                                      Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                                      / "seedsigner-emulator" / "session"))


def send(session: Path, msg: dict, timeout: float = 5) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(session / "ctl.sock"))
        s.sendall((json.dumps(msg) + "\n").encode())
        data = b""
        while not data.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data.decode())


def state(session: Path) -> dict:
    try:
        return json.loads((session / "state.json").read_text())
    except (OSError, ValueError):
        return {}


def alive(session: Path) -> bool:
    try:
        return send(session, {"cmd": "ping"}, timeout=2).get("ok", False)
    except OSError:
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


def start(session: Path, extra: list[str], timeout: float = 120) -> int:
    stop(session)
    session.mkdir(parents=True, exist_ok=True)
    for name in ("state.json", "crash.txt"):
        (session / name).unlink(missing_ok=True)
    with open(session / "emulator.log", "ab") as out:
        proc = subprocess.Popen([sys.executable, str(HERE / "emulator.py"), "--session", str(session), *extra],
                                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = state(session)
        if current.get("status") == "running" and current.get("view") and alive(session):
            print(json.dumps({"pid": proc.pid, "view": current["view"], "commit": current.get("commit")}))
            return 0
        if proc.poll() is not None or current.get("status") == "crashed":
            break
        time.sleep(0.3)
    print(f"the emulator did not start; see {session / 'emulator.log'}", file=sys.stderr)
    return 1


def settle(session: Path, timeout: float = 30) -> None:
    """Waits until the queued keys are pressed."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and send(session, {"cmd": "state"}).get("pending_keys"):
        time.sleep(0.1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, default=DEFAULT_SESSION)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("start")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--source", help="root of a SeedSigner source tree (default: this checkout)")
    where.add_argument("--ref", help="branch or commit of this repository")
    p.add_argument("--image", "--photo", dest="image", help="image in front of the camera (--photo: former name)")
    p.add_argument("--record")
    p.add_argument("--idle", type=int, default=1200)
    sub.add_parser("stop")
    p = sub.add_parser("keys")
    p.add_argument("keys", nargs="+")
    p.add_argument("--gap", type=float, default=0.45, help="seconds between two presses")
    p = sub.add_parser("image", aliases=["photo"])
    p.add_argument("path", nargs="?", help="no path: no image")
    p = sub.add_parser("wait")
    p.add_argument("view")
    p.add_argument("--timeout", type=float, default=60)
    p = sub.add_parser("screenshot")
    p.add_argument("out")
    p.add_argument("--scale", type=int, default=1)
    sub.add_parser("state")
    args = parser.parse_args(argv)
    session = args.session.resolve()

    if args.action == "start":
        extra = ["--idle", str(args.idle)]
        if args.source:
            extra += ["--source", str(Path(args.source).resolve())]
        if args.ref:
            extra += ["--ref", args.ref]
        if args.image:
            image = Path(args.image).resolve()
            if not image.is_file():
                print(f"image not found: {image}", file=sys.stderr)
                return 1
            extra += ["--image", str(image)]
        if args.record:
            extra += ["--record", str(Path(args.record).resolve())]
        return start(session, extra)
    if args.action == "stop":
        stop(session)
        return 0
    if args.action == "keys":
        for key in args.keys:
            reply = send(session, {"cmd": "press", "key": key})
            if not reply.get("ok"):
                print(reply.get("error"), file=sys.stderr)
                return 1
            settle(session)
            time.sleep(args.gap)
        return 0
    if args.action in ("image", "photo"):
        reply = send(session, {"cmd": "image", "path": str(Path(args.path).resolve()) if args.path else None})
        if not reply.get("ok"):
            print(reply.get("error"), file=sys.stderr)
            return 1
        return 0
    if args.action == "wait":
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            current = state(session)
            if current.get("view") == args.view:
                print(json.dumps(current))
                return 0
            if current.get("status") in ("crashed", "stopped"):
                print(json.dumps(current), file=sys.stderr)
                return 1
            time.sleep(0.2)
        print(f"timeout: the view is {state(session).get('view')}", file=sys.stderr)
        return 1
    if args.action == "screenshot":
        src = session / "screen.png"
        if args.scale == 1:
            shutil.copyfile(src, args.out)
        else:
            from PIL import Image
            with Image.open(src) as im:
                im.resize((im.width * args.scale, im.height * args.scale), Image.NEAREST).save(args.out)
        print(args.out)
        return 0
    if args.action == "state":
        print(json.dumps(state(session), indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
