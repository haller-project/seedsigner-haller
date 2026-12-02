# Shared library loaded through ctypes by native/__init__.py: required by the
# handwriting reader. SeedSigner OS cross-compiles it with the image.
# On a Raspberry Pi Zero:  make CFLAGS_ARCH="-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard"
# Portable C instead of the ARM SMLAD instruction or the x86 vector code:  add -DHW_GENERIC to CFLAGS_ARCH
# On x86 the vector code uses SSE2; AVX2 as well with CFLAGS_ARCH=-mavx2 (same outputs, bit for bit)
CFLAGS = -O3 -funroll-loops -ffp-contract=off -std=c99 -Wall -Wextra -fPIC $(CFLAGS_ARCH)

libhandwriting.so: handwriting.c handwriting.h harness.c harness.h hw_base.h hw_math.c hw_math.h hw_exp.c hw_log.c
	$(CC) $(CFLAGS) -shared -o $@ handwriting.c harness.c hw_math.c hw_exp.c hw_log.c -lm

.PHONY: clean
clean:
	rm -f libhandwriting.so fuzz/fuzz_*_run $(addprefix fuzz/fuzz_,$(FUZZ_TARGETS))

# Test builds of the harness in C: fuzzing targets of fuzz/fuzz.c under
# AddressSanitizer and UBSan (float-to-int overflows included, any error stops the run).
#   make fuzz-gcc  -> fuzz/fuzz_<target>_run N : N pseudo-random inputs (gcc, no libFuzzer)
#   make fuzz      -> fuzz/fuzz_<target> [libFuzzer options] (clang with libFuzzer; CLANG=clang-19 to choose it)
FUZZ_TARGETS = word reader crop ink
FUZZ_SOURCES = fuzz/fuzz.c handwriting.c harness.c hw_math.c hw_exp.c hw_log.c
SANITIZE = -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -fno-omit-frame-pointer
FUZZ_FLAGS = -O1 -g -ffp-contract=off -std=gnu99 -Wall -Wextra -DHW_GENERIC $(SANITIZE)

.PHONY: fuzz-gcc fuzz
fuzz-gcc: $(FUZZ_SOURCES) handwriting.h harness.h hw_base.h hw_math.h
	for t in $(FUZZ_TARGETS); do T=$$(echo $$t | tr a-z A-Z); \
	  gcc $(FUZZ_FLAGS) -DHW_FUZZ_$$T -DHW_FUZZ_STANDALONE -o fuzz/fuzz_$${t}_run $(FUZZ_SOURCES) -lm || exit 1; done
fuzz: $(FUZZ_SOURCES) handwriting.h harness.h hw_base.h hw_math.h
	for t in $(FUZZ_TARGETS); do T=$$(echo $$t | tr a-z A-Z); \
	  $(or $(CLANG),clang) $(FUZZ_FLAGS) -fsanitize=fuzzer -DHW_FUZZ_$$T -o fuzz/fuzz_$$t $(FUZZ_SOURCES) -lm || exit 1; done
