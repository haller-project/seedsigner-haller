# int8 Haller-2 networks for microcontrollers (hw8.h). Host builds for tests and benches; the RP2350 build is in pico/.
#   make            libhw8.so: hw8.c and the host entry points (hw8_host.c), for hw8_ref.py check
#   make arm-test   hw8_ref_arm: the same code built for 32-bit ARM with the DSP instructions (run under qemu-arm)
CFLAGS = -O3 -ffp-contract=off -std=c99 -Wall -Wextra -fPIC $(CFLAGS_ARCH)

libhw8.so: hw8.c hw8_host.c hw8.h
	$(CC) $(CFLAGS) -shared -o $@ hw8.c hw8_host.c

.PHONY: clean
clean:
	rm -f libhw8.so hw8_arm_check
