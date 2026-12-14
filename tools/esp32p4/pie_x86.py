"""A copy of the engine where the PIE instructions of the ESP32-P4 are emulated in C, so that the PIE path (padded
channels, bands, merge, split into two halves) runs on x86. pie_blob.sh builds with it the reordered copies of the
weights that the board would write. Nothing of this copy runs on the board.
    python3 pie_x86.py NATIVE OUT
OUT receives every file of NATIVE; handwriting.c there is built with the PIE path (-D__riscv_xespv=1) and the
accesses to XACC replaced by an exact sum in 64 bits (XACC holds 40 bits; the sums of the networks fit in 39)."""
import re
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file() and f.suffix in (".c", ".h"):
        shutil.copy(f, dst / f.name)
s = (src / "handwriting.c").read_text()
a = s.index("static inline void pie_setup(void)")
b = s.index("/* acc + sum of a[i] * b[i], i < n (n even), modulo 2^32 */", a)
emul = """static int64_t pie_xacc;
static inline void pie_setup(void) {}
#define PIE_MACS(A, B, N8) do { const int16_t *pa_ = (A), *pb_ = (B); \\
        for (int i_ = 0; i_ < 8 * (N8); i_++) pie_xacc += (int32_t)pa_[i_] * pb_[i_]; } while (0)
static inline void pie_zero(void) { pie_xacc = 0; }
static inline int32_t pie_low(void) { return (int32_t)(uint32_t)(uint64_t)pie_xacc; }
static int64_t q8_acc[8];
#define Q8_MACS(IN, W, N8) do { const int16_t *pi_ = (IN), *pw_ = (W); \\
        for (int g_ = 0; g_ < 8 * (N8); g_++) for (int l_ = 0; l_ < 8; l_++) \\
            q8_acc[l_] += (int32_t)pw_[8 * g_ + l_] * pi_[g_]; } while (0)
static inline void q8_zero(void) { for (int l_ = 0; l_ < 8; l_++) q8_acc[l_] = 0; }
static inline void q8_first(const int16_t *r0, const int16_t *r1, const int16_t *r2, const int16_t *k) {
    const int16_t *r[3] = {r0, r1, r2};
    for (int l_ = 0; l_ < 8; l_++) { q8_acc[l_] = 0;
        for (int t_ = 0; t_ < 9; t_++) q8_acc[l_] += (int32_t)k[t_] * r[t_ / 3][l_ + t_ % 3]; } }
static inline void q8_read(int32_t s[8]) { for (int l_ = 0; l_ < 8; l_++) s[l_] = (int32_t)(uint32_t)(uint64_t)q8_acc[l_]; }

"""
s = s[:a] + emul + s[b:]
sse = "#if !defined(HW_GENERIC) && defined(__SSE2__) && !defined(__arm__)"
assert s.count(sse) == 1
s = s.replace(sse, "#if 0   /* x86 path removed: the PIE path is taken */")
assert "__asm__" not in s[a:a + 2000]
(dst / "handwriting.c").write_text("#define __riscv_xespv 1\n" + s)
# HW_PARALLEL: the two halves one after the other, the second first (a dependency between them would show)
(dst / "pie_parallel.c").write_text(
    "void hw_parallel2(void (*fn)(void *, int), void *ctx) { fn(ctx, 1); fn(ctx, 0); }\n")
print(dst)
