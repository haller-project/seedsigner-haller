# PC emulator of the ESP32-P4 application: start of the board, run by micropython-esp32 (unix port of MicroPython).
#
#   micropython-esp32 -X heapsize=64K emu_boot.py FLASH SD
#
# Mounts the internal file system of the board as "/" (directory FLASH) and the microSD card as "/sd" (directory
# SD), sets the import path of the board ('', '.frozen', '/lib'), starts the board in C (display, boot logo), then
# runs /main.py as MicroPython does at boot.
# Log emu_events.jsonl (through _emu.event, read by emulator.py): views of SeedSigner, camera, readings of
# handwritten seeds without the words.
import sys
import os
import vfs
import _emu

FLASH, SD = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""

vfs.umount("/")
vfs.mount(vfs.VfsPosix(FLASH), "/")
if SD:
    vfs.mount(vfs.VfsPosix(SD), "/sd")
os.chdir("/")
sys.path[:] = ["", ".frozen", "/lib"]


def _q(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


class _Machine:
    """ machine of the board: unique_id of a fixed board; the rest from the machine module of the unix port. """
    def __init__(self, real):
        self._real = real

    def unique_id(self):
        return b"\x30\xed\xa0\x00\x00\x01"

    def reset(self):
        _emu.event('{"ev":"reset"}')
        sys.exit(0)

    def __getattr__(self, name):
        return getattr(self._real, name)


import machine as _m
sys.modules["machine"] = _Machine(_m)


class _Thread:
    """ _thread of the board: thread stacks multiplied by 4 (the C frames of the 64-bit unix port are much larger
    than those of the 32-bit RISC-V of the board; without it, the import of embit overflows the stack of 32 KB that
    seedsigner.compat.threading asks for). """
    def __init__(self, real):
        self._real = real

    def stack_size(self, size=None):
        if size is None:
            return self._real.stack_size() // 4
        return self._real.stack_size(size * 4) // 4

    def __getattr__(self, name):
        return getattr(self._real, name)


import _thread as _t
sys.modules["_thread"] = _Thread(_t)

# views of SeedSigner (class name only)
try:
    from seedsigner.views import view as _view
    _init = _view.View.__init__

    def _view_init(self, *a, **k):
        _emu.event('{"ev":"view","view":%s}' % _q(type(self).__name__))
        _init(self, *a, **k)
    _view.View.__init__ = _view_init
except Exception as e:
    print("[emu] view log not available:", repr(e))

# readings of handwritten seeds (module _haller): status and checks, never the words
try:
    from seedsigner.helpers import haller as _hm
    _read = _hm.read

    def _logged_read():
        import time
        t0 = time.ticks_ms()
        r = _read()
        ms = time.ticks_diff(time.ticks_ms(), t0)
        # failure: null when a seed was found; to_review: numbers of the words to check (as in tools/emulator)
        _emu.event('{"ev":"reading","status":%s,"failure":%s,"count":%d,"checksum_valid":%s,"fingerprint":%d,'
                   '"check_code":%d,"review_optional":%s,"to_review":[%s],"ms":%d}' % (
                       _q(_hm.Status.name(r.status)),
                       "null" if r.failure == _hm.Failure.NONE else _q(_hm.Failure.name(r.failure)), len(r.words),
                       "true" if r.checksum_valid else "false", r.fingerprint, r.check_code,
                       "true" if r.review_optional else "false", ",".join(str(i + 1) for i in sorted(r.doubtful)),
                       ms))
        return r
    _hm.read = _logged_read
except ImportError as e:
    print("[emu] reading log not available:", repr(e))

_emu.event('{"ev":"start"}')
_emu.startup()
_mem = _emu.mem()
_emu.event('{"ev":"psram","total":%d,"used":%d}' % (_mem[0], _mem[1]))
with open("/main.py") as f:
    _src = f.read()
exec(_src, {"__name__": "__main__"})
