#!/bin/bash
# Cross build of the engine library (libhaller.so) for the Raspberry Pi Zero on an x86-64 Linux host, with the gcc of
# the Pi run by qemu (gcc_pi.py): the library is bit-identical to the one built on the Pi by
#   make -C src/seedsigner/helpers/haller/native CFLAGS_ARCH="-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard"
#
#   bash tools/pi-zero/build.sh [OUT.so] [TARGET]   build from the native/ directory of this checkout, then check
#   bash tools/pi-zero/build.sh check FILE.so       checks only
#     OUT.so  default: libhaller-pi.so in the current directory
#     TARGET  target of the Makefile (default libhaller.so; libhaller_tools.so for the benches)
#   NATIVE=DIR: another native/ directory. The toolchain is installed by toolchain.sh at the first use.
#
# Checks of the library: ARMv6, VFPv2, floats in VFP registers, ARM code without Thumb-2 nor NEON, dependencies on
# libc, libm and the dynamic loader only, glibc symbols <= 2.28; and, when llvm-objdump is on the host, no instruction
# outside ARMv6 + VFPv2 in the disassembly (the attributes alone do not prove it). The disassembly check needs the ARM
# mapping symbols ($a, $d) that tell code from data, as in the library built by this script; a stripped library (the
# one of a SeedSigner OS image) has none, and its constants in .text would read as unknown instructions: it is not
# checked then, and the proof is a run of the regression set under qemu-arm -cpu arm1176.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
export PI_TOOLCHAIN=${PI_TOOLCHAIN:-$HOME/.cache/haller-pi-toolchain}
NATIVE=${NATIVE:-$D/../../src/seedsigner/helpers/haller/native}
ARCH="-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard"

check() {
  local so=$1 err=0 attr needed gmax od unknown maps
  attr=$(readelf -A "$so")
  grep -Eq 'Tag_CPU_arch: v6(KZ)?[[:space:]]*$' <<<"$attr" || { echo "FAIL: architecture: $(grep Tag_CPU_arch: <<<"$attr")"; err=1; }
  grep -q 'Tag_FP_arch: VFPv2' <<<"$attr" || { echo "FAIL: FPU: $(grep Tag_FP_arch <<<"$attr")"; err=1; }
  grep -q 'Tag_ABI_VFP_args: VFP registers' <<<"$attr" || { echo "FAIL: floats not passed in VFP registers"; err=1; }
  grep -q 'Tag_THUMB_ISA_use: Thumb-2' <<<"$attr" && { echo "FAIL: Thumb-2"; err=1; }
  grep -q 'Tag_Advanced_SIMD_arch' <<<"$attr" && { echo "FAIL: NEON"; err=1; }
  needed=$(readelf -d "$so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort | tr '\n' ' ')
  case " $needed" in *" libc.so.6 "*) ;; *) echo "FAIL: dependencies: $needed"; err=1 ;; esac
  echo "$needed" | tr ' ' '\n' | grep -vxE 'libc\.so\.6|libm\.so\.6|ld-linux-armhf\.so\.3|' && { echo "FAIL: unexpected dependency"; err=1; }
  gmax=$(readelf -V "$so" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)
  [ "$(printf '%s\nGLIBC_2.28\n' "$gmax" | sort -V | tail -1)" = GLIBC_2.28 ] || { echo "FAIL: symbol $gmax > 2.28"; err=1; }
  od=$(command -v llvm-objdump || command -v llvm-objdump-19 || command -v llvm-objdump-18 || true)
  # mapping symbols counted in full (grep -q would cut the pipe of readelf and fail it under pipefail)
  maps=$(readelf -s "$so" | grep -cE ' \$[ad](\.|$)' || true)
  if [ -n "$od" ] && [ "$maps" = 0 ]; then
    unknown="not checked (no mapping symbols; run the regression set under qemu-arm -cpu arm1176)"
  elif [ -n "$od" ]; then
    unknown=$("$od" -d --triple=armv6kz-linux-gnueabihf --mattr=+vfp2,-neon,-vfp3,-thumb2 "$so" | grep -c '<unknown>' || true)
    [ "$unknown" = 0 ] || { echo "FAIL: $unknown instructions outside ARMv6 + VFPv2"; err=1; }
  else
    unknown="not checked (no llvm-objdump)"
  fi
  [ $err = 0 ] && echo "checked: ARMv6 VFPv2 hard-float, ARM without Thumb-2 nor NEON, needs [$needed], glibc symbols up to $gmax (2.28 at most), instructions outside ARMv6 + VFPv2: $unknown"
  echo "sha256 $(sha256sum "$so" | cut -d' ' -f1)  $so"
  return $err
}

if [ "${1:-}" = check ]; then check "${2:?FILE.so}"; exit; fi
OUT=$(realpath -m "${1:-libhaller-pi.so}"); TARGET=${2:-libhaller.so}

[ -e "$PI_TOOLCHAIN/READY" ] || echo "installing the Pi toolchain in $PI_TOOLCHAIN (19 packages, about 300 MB, first run only)" >&2
bash "$D/toolchain.sh" >/dev/null
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
cp -r "$NATIVE"/. "$W/"; rm -f "$W"/*.so
make -s -j "$(nproc)" -C "$W" CC="python3 $D/gcc_pi.py" CFLAGS_ARCH="$ARCH" "$TARGET"
cp "$W/$TARGET" "$OUT"
check "$OUT"
