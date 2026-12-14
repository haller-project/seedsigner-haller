#!/usr/bin/env python3
"""The gcc of the Pi (Raspbian gcc-8 8.3.0-6+rpi1, binutils 2.31.1-16+rpi2) run on an x86-64 host by qemu-arm-static,
without binfmt nor root; used as CC by build.sh. Installed by toolchain.sh.

qemu-user cannot run the ARM programs that the gcc driver starts (execve without binfmt). The driver is therefore run
with -### (it prints its commands without running them), as /usr/bin/arm-linux-gnueabihf-gcc-8 so that every path is
the path on the Pi (qemu -L resolves it in the sysroot); then each command runs under qemu: cc1 and as for each
source (in parallel), then ld in place of collect2 (collect2 only calls ld when there is no LTO).

    gcc_pi.py GCC ARGUMENTS...      (e.g. -O3 -fPIC -shared -o libhaller.so a.c b.c -lm)

Environment: PI_TOOLCHAIN (default ~/.cache/haller-pi-toolchain), GCC_PI_JOBS (parallel sources, default: CPU count).
"""
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

TOOLCHAIN = os.environ.get("PI_TOOLCHAIN", os.path.expanduser("~/.cache/haller-pi-toolchain"))
QEMU = os.path.join(TOOLCHAIN, "qemu/usr/bin/qemu-arm-static")
SYSROOT = os.path.join(TOOLCHAIN, "sysroot")
GCC = "/usr/bin/arm-linux-gnueabihf-gcc-8"
TOOLS = {"as": "/usr/bin/arm-linux-gnueabihf-as", "collect2": "/usr/bin/arm-linux-gnueabihf-ld"}


def qemu(prog, args, **kw):
    """ prog: path on the Pi; run from the sysroot, argv0 unchanged """
    host = SYSROOT + os.path.normpath(prog)
    return subprocess.run([QEMU, "-L", SYSROOT, "-0", prog, host] + args, **kw)


def main(argv):
    r = qemu(GCC, ["-###"] + argv, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        return r.returncode
    cmds = []
    for line in r.stderr.splitlines():
        if not line.startswith(" "):
            continue   # information lines and environment variables (COLLECT_GCC_OPTIONS...)
        words = shlex.split(line)
        name = os.path.basename(words[0])
        prog = TOOLS.get(name, words[0])
        if name == "collect2":
            # options of collect2 only (LTO plugin, useless without -flto) left out
            a, out, i = words[1:], [], 0
            while i < len(a):
                if a[i] == "-plugin":
                    i += 2
                    continue
                if a[i].startswith("-plugin-opt="):
                    i += 1
                    continue
                out.append(a[i])
                i += 1
            words = [words[0]] + out
        cmds.append((name, prog, words[1:]))
    # cc1 then as, for each source, in parallel; the link last
    steps, links = [], []
    for name, prog, args in cmds:
        if name == "cc1":
            steps.append([(prog, args)])
        elif name == "as":
            steps[-1].append((prog, args))
        elif name == "collect2":
            links.append((prog, args))
        else:
            sys.stderr.write(f"gcc_pi.py: unexpected command {name}\n")
            return 1

    # gcc uses the same temporary .s file for every source (the driver handles them one after the other): each
    # source gets its own to run in parallel
    for k, step in enumerate(steps):
        s_tmp = {a for _, args in step for a in args if a.startswith("/tmp/") and a.endswith(".s")}
        steps[k] = [(prog, [f"{a[:-2]}_{k}.s" if a in s_tmp else a for a in args]) for prog, args in step]
        cmds.extend(("", "", args) for _, args in steps[k])

    def run(step):
        for prog, args in step:
            r = qemu(prog, args, capture_output=True, text=True)
            if r.stderr:
                sys.stderr.write(r.stderr)
            if r.returncode != 0:
                return r.returncode
        return 0

    with ThreadPoolExecutor(max_workers=int(os.environ.get("GCC_PI_JOBS", os.cpu_count() or 4))) as ex:
        codes = list(ex.map(run, steps))
    rc = max(codes, default=0)
    for prog, args in links:
        if rc == 0:
            rc = qemu(prog, args).returncode
    # temporary files of gcc (/tmp/cc*.s, .o): those named in the commands
    for _, _, args in cmds:
        for a in args:
            if a.startswith("/tmp/cc") and os.path.exists(a):
                os.unlink(a)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
