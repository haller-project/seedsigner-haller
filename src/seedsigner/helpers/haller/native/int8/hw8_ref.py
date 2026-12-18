"""
int8 Haller-2 networks: weights packer, numpy reference and checks of the C implementation (hw8.c).

    python hw8_ref.py pack HALLER_BIN OUT_BIN
        int8 weights blob (entries D8.* and R8.*) from the int16 weights blob of the engine (entries D.* and R.*):
        w8 = clip(round_half_even(w16 / 16), -127, 127); biases, multipliers, output scales and biases unchanged.
    python hw8_ref.py check INT8_BIN LIB [--pictures N] [--strips N] [--height H --width W] [--shift DX,DY]
        compares the C library LIB (libhw8.so) with the numpy reference on random pictures and strips, bit for bit,
        and prints the memory of the streamed detector.
    python hw8_ref.py sizes INT8_BIN LIB --height H --width W
        memory and multiply-accumulates of the streamed detector.

The numpy reference computes every layer whole (no streaming, no ring of rows): an independent formulation of the same
arithmetic (hw8.h). Sums are computed exactly in float64 (every partial sum stays far below 2^53), then taken modulo
2^32 as the engine's int32 accumulators.
"""
import argparse
import ctypes
import struct
import sys

import numpy as np

LAYERS = [(-1, -1, 1), (0, -1, 1), (1, -1, 1), (2, -1, 1), (3, -1, 0), (4, -1, 0),
          (5, -1, 1), (6, -1, 0), (5, 7, 0), (2, 8, 0), (1, 9, 0), (0, 10, 0)]
DET_NAMES = ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "d4", "d3", "d2", "d1"]
RDR_NAMES = ["b1", "b2", "b3", "b4", "t1", "t2"]
OUTPUTS = 11
STRIP_HEIGHT = 32


# ---------- blob HWB1 ----------

def unpack(blob):
    if blob[:4] != b"HWB1":
        raise ValueError("not a blob HWB1")
    n, = struct.unpack_from("<I", blob, 4)
    out = []
    for i in range(n):
        name, at, length = struct.unpack_from("<40sII", blob, 8 + 48 * i)
        out.append((name.rstrip(b"\0").decode(), blob[at:at + length]))
    return out


def pack(items):
    head = 8 + 48 * len(items)
    at = (head + 15) // 16 * 16
    table, data = [], []
    for name, value in items:
        if len(name.encode()) >= 40:
            raise ValueError(f"name too long: {name}")
        table.append(struct.pack("<40sII", name.encode(), at, len(value)))
        pad = -len(value) % 16
        data.append(value + b"\0" * pad)
        at += len(value) + pad
    return b"HWB1" + struct.pack("<I", len(items)) + b"".join(table) + b"\0" * (-head % 16) + b"".join(data)


def quantize(w16):
    return np.clip(np.rint(w16.astype(np.float64) / 16), -127, 127).astype(np.int8)


def cmd_pack(a):
    with open(a.source, "rb") as f:
        entries = dict(unpack(f.read()))
    items = []
    for prefix, names, out_name in (("D.", DET_NAMES, "head"), ("R.", RDR_NAMES, "out")):
        for n in names + [out_name]:
            w = np.frombuffer(entries[f"{prefix}{n}.weight"], np.int16)
            items.append((f"{prefix[0]}8.{n}.weight", quantize(w).tobytes()))
            if n == out_name:
                items.append((f"{prefix[0]}8.{n}.scale", entries[f"{prefix}{n}.scale"]))
                items.append((f"{prefix[0]}8.{n}.bias", entries[f"{prefix}{n}.bias"]))
            else:
                mul = np.frombuffer(entries[f"{prefix}{n}.mul"], np.int32)
                if (mul <= 0).any():
                    sys.exit(f"{prefix}{n}: a multiplier is not positive")
                items.append((f"{prefix[0]}8.{n}.bias", entries[f"{prefix}{n}.bias"]))
                items.append((f"{prefix[0]}8.{n}.mul", entries[f"{prefix}{n}.mul"]))
    blob = pack(items)
    with open(a.out, "wb") as f:
        f.write(blob)
    print(f"{a.out}: {len(blob)} bytes, {len(items)} entries")


# ---------- numpy reference ----------

class Model:
    def __init__(self, path):
        with open(path, "rb") as f:
            e = dict(unpack(f.read()))
        self.det = []
        ch = [len(e[f"D8.{n}.bias"]) // 4 for n in DET_NAMES]
        self.channels = ch
        for i, n in enumerate(DET_NAMES):
            a, b, _ = LAYERS[i]
            c = (1 if a < 0 else ch[a]) + (0 if b < 0 else ch[b])
            self.det.append(dict(w=np.frombuffer(e[f"D8.{n}.weight"], np.int8).reshape(ch[i], 3, 3, c),
                                 b=np.frombuffer(e[f"D8.{n}.bias"], np.int32).astype(np.int64),
                                 m=np.frombuffer(e[f"D8.{n}.mul"], np.int32).astype(np.int64)))
        self.det_wo = np.frombuffer(e["D8.head.weight"], np.int8).reshape(OUTPUTS, 3, 3, ch[-1])
        self.det_so = np.frombuffer(e["D8.head.scale"], np.float32)
        self.det_bo = np.frombuffer(e["D8.head.bias"], np.float32)
        c1, c2, c3, d = (len(e[f"R8.{n}.bias"]) // 4 for n in ("b1", "b2", "b3", "t1"))
        self.rdr_dims = (c1, c2, c3, d)
        shapes = [(c1, 3, 3, 1), (c2, 3, 3, c1), (c3, 3, 3, c2), (c3, 3, 3, c3), (d, 3, 2 * c3), (d, 3, d)]
        self.rdr = [dict(w=np.frombuffer(e[f"R8.{n}.weight"], np.int8).reshape(s),
                         b=np.frombuffer(e[f"R8.{n}.bias"], np.int32).astype(np.int64),
                         m=np.frombuffer(e[f"R8.{n}.mul"], np.int32).astype(np.int64))
                    for n, s in zip(RDR_NAMES, shapes)]
        self.classes = len(e["R8.out.weight"]) // d
        self.rdr_wo = np.frombuffer(e["R8.out.weight"], np.int8).reshape(self.classes, d)
        self.rdr_so = np.frombuffer(e["R8.out.scale"], np.float32)
        self.rdr_bo = np.frombuffer(e["R8.out.bias"], np.float32)


def wrap32(x):
    return ((x + (1 << 31)) % (1 << 32)) - (1 << 31)


def conv3x3_sum(a, w):
    """exact sum of w8 x a8 of a 3x3 convolution with zero padding: a (H, W, C) uint8, w (O, 3, 3, C) -> (H, W, O)"""
    h, wd, c = a.shape
    pad = np.zeros((h + 2, wd + 2, c), np.float64)
    pad[1:-1, 1:-1] = a
    s = np.zeros((h, wd, w.shape[0]), np.float64)
    wf = w.astype(np.float64)
    for ky in range(3):
        for kx in range(3):
            s += pad[ky:ky + h, kx:kx + wd] @ wf[:, ky, kx, :].T
    return s.astype(np.int64)


def requant8(acc, mul):
    v = (acc * mul + (1 << 18)) >> 19
    return np.where(acc > 0, np.clip(v, 0, 255), 0).astype(np.uint8)


def layer(a, L, ph, pw):
    acc = wrap32(L["b"] + (conv3x3_sum(a, L["w"]) << 7))
    h, w, o = acc.shape
    acc = acc.reshape(h // ph, ph, w // pw, pw, o).max(axis=(1, 3))
    return requant8(acc, L["m"])


def up2(t):
    return np.repeat(np.repeat(t, 2, axis=0), 2, axis=1)


def detector_maps(m, pic):
    """maps (11, H/2, W/2) float32 of a picture (H, W) uint8"""
    outs = []
    for i, (a, b, pool) in enumerate(LAYERS):
        x = pic[:, :, None] if a < 0 else outs[a]
        if b >= 0:
            x = np.concatenate([x, up2(outs[b])], axis=2)
        p = 2 if pool else 1
        outs.append(layer(x, m.det[i], p, p))
    acc = wrap32(conv3x3_sum(outs[-1], m.det_wo) << 7).astype(np.int32)
    maps = acc.astype(np.float32) * m.det_so + m.det_bo
    return np.ascontiguousarray(maps.transpose(2, 0, 1))


def padded_width(width):
    return (width + 16 + 3) // 4 * 4


def conv1d(x, L, dil):
    t, c = x.shape
    s = np.zeros((t, L["w"].shape[0]), np.float64)
    wf = L["w"].astype(np.float64)
    for j in range(3):
        sh = (j - 1) * dil
        src = np.zeros_like(x, dtype=np.float64)
        if sh >= 0:
            src[:t - sh] = x[sh:]
        else:
            src[-sh:] = x[:t + sh]
        s += src @ wf[:, j, :].T
    return requant8(wrap32(L["b"] + (s.astype(np.int64) << 7)), L["m"])


def reader_logits(m, strip):
    """logits (classes, frames) float32 of a strip (32, width) uint8"""
    width = strip.shape[1]
    W = padded_width(width)
    x = np.zeros((STRIP_HEIGHT, W), np.uint8)
    x[:, :width] = strip
    c1, c2, c3, d = m.rdr_dims
    a = layer(x[:, :, None], m.rdr[0], 2, 2)
    a = layer(a, m.rdr[1], 2, 2)
    a = layer(a, m.rdr[2], 2, 1)
    a = layer(a, m.rdr[3], 2, 1)                      # (2, W/4, c3)
    f = np.concatenate([a[0], a[1]], axis=1)          # (W/4, 2 c3)
    f = conv1d(f, m.rdr[4], 1)
    f = conv1d(f, m.rdr[5], 2)
    T = max(width // 4, 1)
    acc = wrap32((f[:T].astype(np.float64) @ m.rdr_wo.astype(np.float64).T).astype(np.int64) << 7).astype(np.int32)
    return np.ascontiguousarray((acc.astype(np.float32) * m.rdr_so + m.rdr_bo).T)


# ---------- C library ----------

class Sizes(ctypes.Structure):
    _fields_ = [("kept", ctypes.c_size_t), ("pass1", ctypes.c_size_t), ("pass2", ctypes.c_size_t),
                ("maps_row", ctypes.c_size_t), ("temp", ctypes.c_size_t), ("total", ctypes.c_size_t),
                ("rows", (ctypes.c_int * 14) * 2), ("macs", ctypes.c_longlong * 2)]


class Lib:
    def __init__(self, lib, blob_path):
        self.lib = ctypes.CDLL(lib)
        with open(blob_path, "rb") as f:
            self.blob = f.read()
        self.buf = ctypes.create_string_buffer(self.blob, len(self.blob))  # 16-byte aligned by ctypes

    def sizes(self, h, w):
        s = Sizes()
        e = self.lib.hw8_host_detector(self.buf, ctypes.c_size_t(len(self.blob)), h, w, None, None, None,
                                       ctypes.byref(s))
        if e:
            raise RuntimeError(f"hw8_host_detector: {e}")
        return s

    def detector(self, pic1, pic2=None):
        h, w = pic1.shape
        maps = np.zeros((OUTPUTS, h // 2, w // 2), np.float32)
        p1 = np.ascontiguousarray(pic1, np.uint8)
        p2 = None if pic2 is None else np.ascontiguousarray(pic2, np.uint8)
        e = self.lib.hw8_host_detector(self.buf, ctypes.c_size_t(len(self.blob)), h, w,
                                       p1.ctypes.data_as(ctypes.c_void_p),
                                       None if p2 is None else p2.ctypes.data_as(ctypes.c_void_p),
                                       maps.ctypes.data_as(ctypes.c_void_p), None)
        if e:
            raise RuntimeError(f"hw8_host_detector: {e}")
        return maps

    def reader(self, strip, classes):
        width = strip.shape[1]
        T = max(width // 4, 1)
        out = np.zeros((classes, T), np.float32)
        s = np.ascontiguousarray(strip, np.uint8)
        n = self.lib.hw8_host_reader(self.buf, ctypes.c_size_t(len(self.blob)), s.ctypes.data_as(ctypes.c_void_p),
                                     width, out.ctypes.data_as(ctypes.c_void_p), None)
        if n != T:
            raise RuntimeError(f"hw8_host_reader: {n}")
        return out


def random_picture(rng, h, w):
    """a page-like picture: paper with noise, dark strokes in rows"""
    pic = rng.normal(40, 12, (h, w)).clip(0, 255)
    for _ in range(rng.integers(20, 60)):
        y, x = rng.integers(0, h - 8), rng.integers(0, w - 40)
        pic[y:y + rng.integers(2, 8), x:x + rng.integers(10, 40)] = rng.integers(120, 256)
    return pic.astype(np.uint8)


def shifted(pic, dx, dy):
    """the picture moved by (dx, dy) pixels, borders repeated"""
    h, w = pic.shape
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return pic[ys][:, xs]


def print_sizes(s, h, w):
    names = ["picture"] + DET_NAMES + ["e1 (skip copy)"]
    print(f"detector {w} x {h}: work {s.total} B = kept d4 {s.kept} + temp {s.temp} + maps row {s.maps_row}"
          f" + rings max(pass 1 {s.pass1}, pass 2 {s.pass2})")
    print(f"  MACs: pass 1 {s.macs[0] / 1e6:.1f} M, pass 2 {s.macs[1] / 1e6:.1f} M")
    for p in range(2):
        print(f"  pass {p + 1} rows held: " + ", ".join(f"{n} {s.rows[p][i]}" for i, n in enumerate(names)
                                                    if s.rows[p][i]))


def cmd_check(a):
    m = Model(a.model)
    lib = Lib(a.lib, a.model)
    rng = np.random.default_rng(a.seed)
    dx, dy = (int(v) for v in a.shift.split(","))
    bad = 0
    for i in range(a.pictures):
        pic = random_picture(rng, a.height, a.width)
        ref = detector_maps(m, pic)
        got = lib.detector(pic)
        same = np.array_equal(ref.view(np.uint32), got.view(np.uint32))
        bad += not same
        print(f"picture {i}: {'identical' if same else 'DIFFERENT'} (max |diff| {np.abs(ref - got).max():.3g})",
              flush=True)
    if dx or dy:
        # second capture moved: the reference is not defined by one picture; check the streaming against itself
        pic = random_picture(rng, a.height, a.width)
        got = lib.detector(pic, shifted(pic, dx, dy))
        same = lib.detector(pic)
        print(f"shift ({dx}, {dy}): max |map difference| {np.abs(got - same).max():.3g}")
    for i in range(a.strips):
        width = int(rng.integers(8, 260))
        strip = rng.integers(0, 256, (STRIP_HEIGHT, width)).astype(np.uint8)
        strip[:, rng.integers(0, width):] //= 8
        ref = reader_logits(m, strip)
        got = lib.reader(strip, m.classes)
        same = np.array_equal(ref.view(np.uint32), got.view(np.uint32))
        bad += not same
        if not same or i % 20 == 0:
            print(f"strip {i} (width {width}): {'identical' if same else 'DIFFERENT'}", flush=True)
    print_sizes(lib.sizes(a.height, a.width), a.height, a.width)
    print("ALL IDENTICAL" if not bad else f"{bad} DIFFERENT")
    return 1 if bad else 0


def cmd_sizes(a):
    lib = Lib(a.lib, a.model)
    print_sizes(lib.sizes(a.height, a.width), a.height, a.width)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pack")
    s.add_argument("source")
    s.add_argument("out")
    for name in ("check", "sizes"):
        s = sub.add_parser(name)
        s.add_argument("model")
        s.add_argument("lib")
        s.add_argument("--height", type=int, default=384)
        s.add_argument("--width", type=int, default=480)
        if name == "check":
            s.add_argument("--pictures", type=int, default=3)
            s.add_argument("--strips", type=int, default=100)
            s.add_argument("--shift", default="0,0")
            s.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    sys.exit({"pack": cmd_pack, "check": cmd_check, "sizes": cmd_sizes}[a.cmd](a) or 0)


if __name__ == "__main__":
    main()
