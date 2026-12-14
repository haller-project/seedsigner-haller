#!/bin/bash
# Cross toolchain for the Raspberry Pi Zero (ARMv6 arm1176jzf-s, VFPv2, armhf; Raspberry Pi OS 10 "buster",
# glibc 2.28), installed without root in $PI_TOOLCHAIN (default ~/.cache/haller-pi-toolchain).
#
# The compiler is the one of the Pi itself (Raspbian gcc-8 8.3.0-6+rpi1, binutils 2.31.1-16+rpi2), run on an x86-64
# host by qemu-arm-static (user mode, no binfmt, no root): the library it builds is bit-identical to the one built on
# the Pi. A cross gcc of Debian or Ubuntu targets ARMv7 + Thumb-2 and does not fit: its crt files and libgcc do not
# run on ARMv6.
#
#   bash toolchain.sh          download, check the SHA-256 of every package, extract; does nothing if already done
#   bash toolchain.sh check    check the SHA-256 of the packages already downloaded
#   HALLER_SOURCES_MIRROR=DIR  take each package from DIR/pi-zero-toolchain/raspbian-buster-gcc8.3/ when its SHA-256
#                              matches, else download it from its source
#
# Contents of $PI_TOOLCHAIN:
#   qemu/     qemu-arm-static 8.2.2 (Ubuntu 24.04 "noble" package, a static binary)
#   sysroot/  armhf packages of Raspbian buster: the C library, the kernel headers, gcc 8.3 and binutils 2.31 with
#             their libraries (the same versions as on Raspberry Pi OS buster)
# The Raspbian packages are those listed by the signed index of legacy.raspbian.org (key
# A0DA38D0D76E8B5D638872819165938D90FDDD2E); their SHA-256 are fixed below and any difference stops the installation.
# Packages are extracted by dpkg-deb -x: no package script runs.
# Host requirements: x86-64 Linux, bash, curl, dpkg-deb, python3, make, readelf (binutils).
set -euo pipefail
PI_TOOLCHAIN=${PI_TOOLCHAIN:-$HOME/.cache/haller-pi-toolchain}
UBU=http://archive.ubuntu.com/ubuntu/pool
RPI=http://legacy.raspbian.org/raspbian/pool/main

# sha256  url
PACKAGES="
e94a0792dcb65442162635e5c59edde797de30e883e3b6f41927cb9fcdd1dcb2 $UBU/universe/q/qemu/qemu-user-static_8.2.2+ds-0ubuntu1.20_amd64.deb
6f205b8ad421cc37cfefa927f269426b5cfa38fe3071e63557015f7e81392adc $RPI/g/glibc/libc6_2.28-10+rpi1+deb10u4_armhf.deb
3b5d8368bceaefc452b0069bb4f0e946dd886986d4cb806eced79939fc74c46c $RPI/g/glibc/libc6-dev_2.28-10+rpi1+deb10u4_armhf.deb
d0d9231b251fa1dfab8d702bc7d2576e108ef16b713d8100500a6edb80c4c3b7 $RPI/l/linux/linux-libc-dev_4.18.20-2+rpi1_armhf.deb
a0f34520a07c981f9ee5bdfa084abbe2bdb4c6ed935562303a68c5b4c75b5d01 $RPI/g/gcc-8/libgcc-8-dev_8.3.0-6+rpi1_armhf.deb
25df7a61cfcc83c884fdfa0ec1490d4acd44043edba055305c2b380d5cb2734d $RPI/g/gcc-8/libgcc1_8.3.0-6+rpi1_armhf.deb
7fa9c9024a277057853db5172e529e726e4d0696139994bbbf78d12188a25e47 $RPI/g/gcc-8/gcc-8_8.3.0-6+rpi1_armhf.deb
030cc5cf117a4f72fb545c1712c8e4338b519203d26640a9b00725b7353e4a21 $RPI/g/gcc-8/cpp-8_8.3.0-6+rpi1_armhf.deb
bb41e18f678edff78bae6f13c27b0c576e7e2c98094c2eb5b362d341391e0ec1 $RPI/g/gcc-8/gcc-8-base_8.3.0-6+rpi1_armhf.deb
bfc0533cc7d6a4d8adfb62205b39a79ee6df7c2f7c48a1dc6ff15f5af519aed4 $RPI/g/gcc-8/libstdc++6_8.3.0-6+rpi1_armhf.deb
817c4476d06adcd0d810386d2be7517e2e98a4e8cf2d9f14a2183efc51ed2af2 $RPI/b/binutils/binutils-arm-linux-gnueabihf_2.31.1-16+rpi2_armhf.deb
8da5e2e846266129deed9908a9ff16645f41e0a91a5e75561984e5ef2a2f98d1 $RPI/b/binutils/libbinutils_2.31.1-16+rpi2_armhf.deb
26bf4bb1f69fe417c59f51c6962297c356e1bf98e6bb68b3b5d51cf63eb2a242 $RPI/b/binutils/binutils-common_2.31.1-16+rpi2_armhf.deb
4921754ffea424ef4db76681e1d7c261527cbd33a59bb316eaa84ab5b5450033 $RPI/i/isl/libisl19_0.20-2_armhf.deb
0d4222ac97fa8fc96a97b93c8cc1c28e8db076a18390753fb91b9e8878a303aa $RPI/m/mpclib3/libmpc3_1.1.0-1_armhf.deb
f5ec261227bfc4f03555675065b80ab89249b5cd13dc1ada43acdf3178207f29 $RPI/m/mpfr4/libmpfr6_4.0.2-1_armhf.deb
5420eba9581ce231bedb6ad22ff70ad2adb052afca204eb1ecb057bbb380ebdb $RPI/g/gmp/libgmp10_6.1.2+dfsg-4+deb10u1_armhf.deb
7672fb96a04f39288a9068050a001062948240c9f89080d1875715b3a01f66a8 $RPI/z/zlib/zlib1g_1.2.11.dfsg-1+deb10u2_armhf.deb
e4168898dc516a8d7ef63f81382226085a719ec252c5b28d43ead952b9e8fd99 $RPI/f/flex/libfl2_2.6.4-6.2_armhf.deb
"

check() {
  echo "$PACKAGES" | while read -r h u; do
    [ -n "$h" ] || continue
    echo "$h  $PI_TOOLCHAIN/debs/$(basename "$u")"
  done | sha256sum -c --quiet
}

if [ "${1:-}" = check ]; then check && echo "packages OK"; exit; fi
[ -e "$PI_TOOLCHAIN/READY" ] && { echo "toolchain already installed: $PI_TOOLCHAIN"; exit 0; }

mkdir -p "$PI_TOOLCHAIN/debs"
echo "$PACKAGES" | while read -r h u; do
  [ -n "$h" ] || continue
  f=$PI_TOOLCHAIN/debs/$(basename "$u")
  m=${HALLER_SOURCES_MIRROR:-}/pi-zero-toolchain/raspbian-buster-gcc8.3/$(basename "$u")
  if [ ! -s "$f" ] && [ -n "${HALLER_SOURCES_MIRROR:-}" ] && [ -s "$m" ] && echo "$h  $m" | sha256sum -c --quiet 2>/dev/null; then
    cp "$m" "$f"
  fi
  [ -s "$f" ] || { echo "  downloading $(basename "$u")" >&2; curl -sSfL -o "$f" "$u"; }
done
check

rm -rf "$PI_TOOLCHAIN/qemu" "$PI_TOOLCHAIN/sysroot"
mkdir -p "$PI_TOOLCHAIN/qemu" "$PI_TOOLCHAIN/sysroot"
for f in "$PI_TOOLCHAIN"/debs/*_amd64.deb; do dpkg-deb -x "$f" "$PI_TOOLCHAIN/qemu"; done
for f in "$PI_TOOLCHAIN"/debs/*_armhf.deb; do dpkg-deb -x "$f" "$PI_TOOLCHAIN/sysroot"; done

# absolute links of the sysroot (e.g. usr/lib/arm-linux-gnueabihf/libm.so -> /lib/arm-linux-gnueabihf/libm.so.6)
# would point into the host: they are rewritten as links relative to the sysroot
find "$PI_TOOLCHAIN/sysroot" -type l | while read -r l; do
  c=$(readlink "$l")
  case $c in /*) ln -sfn "$(realpath -m --relative-to="$(dirname "$l")" "$PI_TOOLCHAIN/sysroot$c")" "$l" ;; esac
done

"$PI_TOOLCHAIN/qemu/usr/bin/qemu-arm-static" -L "$PI_TOOLCHAIN/sysroot" \
  "$PI_TOOLCHAIN/sysroot/usr/bin/arm-linux-gnueabihf-gcc-8" --version | head -1
echo "gcc 8.3.0-6+rpi1, binutils 2.31.1-16+rpi2, glibc 2.28-10+rpi1+deb10u4, qemu-arm-static 8.2.2" > "$PI_TOOLCHAIN/READY"
echo "toolchain installed: $PI_TOOLCHAIN"
