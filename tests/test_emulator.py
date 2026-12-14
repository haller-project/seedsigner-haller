"""
    Headless emulator (tools/emulator): the virtual camera and buttons, then a whole run in a child process, from the
    main menu to a loaded seed, with a synthetic page of the regression bench in front of the camera.
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TOOL = os.path.join(ROOT, "tools", "emulator")
# A 12-word page with its fingerprint and Word Check Code: read as verified, the review of the words is optional.
PAGE = os.path.join(ROOT, "tests", "handwriting_regression", "images", "s-code-printed-label.jpg")

spec = importlib.util.spec_from_file_location("emulator", os.path.join(TOOL, "emulator.py"))
emulator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(emulator)


def session(tmp_path):
    return emulator.Session(tmp_path / "s", "test", idle=60)


def photo(tmp_path, size, color=(200, 10, 10)):
    path = tmp_path / "p.png"
    image = Image.new("RGB", size, (255, 255, 255))
    image.paste(Image.new("RGB", (size[0] // 4, size[1] // 4), color), (0, 0))   # mark in the top left corner
    image.save(path)
    return str(path)


def test_no_photo_gives_a_plain_frame(tmp_path):
    raw = session(tmp_path).raw_frame((320, 240), 270)
    assert raw.size == (320, 240)
    assert raw.getpixel((10, 10)) == emulator.NO_PHOTO_COLOR


def test_the_rotation_of_camera_makes_the_frame_upright(tmp_path):
    s = session(tmp_path)
    s.set_photo(photo(tmp_path, (300, 400)))
    raw = s.raw_frame((320, 240), 270)       # default rotation of Camera: 90 + 180
    assert raw.size == (320, 240)             # sensor orientation
    upright = raw.rotate(270, expand=True)
    assert upright.size == (240, 320)
    r, g, _ = upright.getpixel((5, 5))
    assert r > 150 and g < 80


def test_the_still_keeps_the_resolution_of_the_photo(tmp_path):
    s = session(tmp_path)
    s.set_photo(photo(tmp_path, (1296, 1728)))
    assert s.raw_frame(emulator.SENSOR_RESOLUTION, 270, native=True).size == (1728, 1296)


def test_the_still_is_padded_to_4_3(tmp_path):
    s = session(tmp_path)
    s.set_photo(photo(tmp_path, (1000, 1000)))
    assert s.raw_frame(emulator.SENSOR_RESOLUTION, 270, native=True).size == (1333, 1000)


def test_a_large_photo_is_reduced_to_the_sensor(tmp_path):
    s = session(tmp_path)
    s.set_photo(photo(tmp_path, (3000, 4000)))
    assert s.raw_frame(emulator.SENSOR_RESOLUTION, 270, native=True).size == emulator.SENSOR_RESOLUTION


def test_press_and_state(tmp_path):
    s = session(tmp_path)
    s.press("up", hold_ms=1)
    assert s.pins[emulator.KEYS["up"]] == 1
    s.save_state(view="MainMenuView")
    assert json.loads((tmp_path / "s" / "state.json").read_text())["view"] == "MainMenuView"


def test_the_screen_is_written_only_when_it_changes(tmp_path):
    s = session(tmp_path)
    s.show(Image.new("RGB", (240, 240), (1, 2, 3)))
    first = s._pending
    s.show(Image.new("RGB", (240, 240), (1, 2, 3)))
    assert s._pending is first


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Unix socket and make: Linux only")
def test_a_whole_run_to_a_loaded_seed(tmp_path):
    def drive(*args, timeout=120):
        return subprocess.run([sys.executable, os.path.join(TOOL, "drive.py"), "--session", str(tmp_path / "s"),
                               *args], capture_output=True, text=True, timeout=timeout)

    started = drive("start", "--image", PAGE, "--idle", "120")
    assert started.returncode == 0, started.stderr + (tmp_path / "s" / "emulator.log").read_text()
    try:
        # Seeds, Load a seed, Scan written seed, then the still and its reading
        assert drive("keys", "right", "press", "down", "press", "press").returncode == 0
        waited = drive("wait", "HandwrittenStatusView", "--timeout", "60")
        assert waited.returncode == 0, waited.stderr
        reading = json.loads(waited.stdout)["reading"]
        while reading.get("status") == "running":
            reading = json.loads(drive("state").stdout)["reading"]
        assert reading["verified"] and reading["count"] == 12 and reading["review_optional"]
        assert reading["failure"] is None and reading["to_review"] == []
        assert json.loads(drive("state").stdout)["image"] == os.path.basename(PAGE)
        assert "words" not in reading
        # Load seed, then Done on the fingerprint of the seed
        assert drive("keys", "press").returncode == 0
        assert drive("wait", "SeedFinalizeView").returncode == 0
        assert drive("keys", "press").returncode == 0
        assert drive("wait", "SeedOptionsView").returncode == 0
        shot = tmp_path / "screen.png"
        assert drive("screenshot", str(shot), "--scale", "2").returncode == 0
        assert Image.open(shot).size == (480, 480)
    finally:
        drive("stop")
    assert json.loads(drive("state").stdout)["status"] == "stopped"


def test_esp32_client_on_a_new_session(tmp_path):
    """ The client of the ESP32-P4 emulator on a session without emulator: alive() is False and stop() returns,
    so that `start` can run on a new session. """
    path = os.path.join(ROOT, "tools", "esp32p4", "emulator", "emulator.py")
    spec_esp = importlib.util.spec_from_file_location("esp32_emulator", path)
    esp = importlib.util.module_from_spec(spec_esp)
    spec_esp.loader.exec_module(esp)
    assert esp.alive(tmp_path) is False
    esp.stop(tmp_path)
    with pytest.raises(esp.NotRunning):
        esp.send(tmp_path, {"cmd": "ping"})


@pytest.mark.parametrize("client", ["emulator/drive.py", "esp32p4/emulator/emulator.py"])
def test_start_with_a_missing_image(tmp_path, client):
    """ Both clients refuse a missing image before they start anything, with its path """
    extra = ["--binary", sys.executable] if "esp32p4" in client else []
    done = subprocess.run([sys.executable, os.path.join(ROOT, "tools", client), "--session", str(tmp_path / "s"),
                           "start", *extra, "--image", str(tmp_path / "nope.jpg")], capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 1 and "image not found" in done.stderr and "nope.jpg" in done.stderr
    assert not (tmp_path / "s" / "state.json").exists()
