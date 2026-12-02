# Shared library loaded through ctypes by native/__init__.py: required by the
# handwriting reader. SeedSigner OS cross-compiles it with the image.
# On a Raspberry Pi Zero:  make CFLAGS_ARCH="-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard"
# Portable C instead of the ARM SMLAD instruction or the x86 vector code:  add -DHW_GENERIC to CFLAGS_ARCH
# On x86 the vector code uses SSE2; AVX2 as well with CFLAGS_ARCH=-mavx2 (same outputs, bit for bit)
CFLAGS = -O3 -funroll-loops -ffp-contract=off -std=c99 -Wall -Wextra -fPIC $(CFLAGS_ARCH)

MATH_SOURCES = hw_math.c hw_exp.c hw_log.c hw_hypot.c hw_atan2.c hw_sin.c hw_cos.c
MATH_HEADERS = hw_math.h hw_u128.h hw_tint.h

# Third-party cryptography for the BIP32 fingerprint (hw_fingerprint.c), copied unchanged (vendor/VENDOR.md):
# libsecp256k1 (smallest table of signature verification, unused here; no optional module) and trezor-crypto,
# compiled with their own flags, then linked into the library.
VENDOR_SOURCES = vendor/secp256k1/src/secp256k1.c vendor/secp256k1/src/precomputed_ecmult.c \
	vendor/secp256k1/src/precomputed_ecmult_gen.c $(addprefix vendor/trezor-crypto/,sha2.c hmac.c pbkdf2.c ripemd160.c memzero.c)
VENDOR_OBJECTS = $(addprefix vendor/build/,$(notdir $(VENDOR_SOURCES:.c=.o)))
VENDOR_FLAGS = -O2 -std=gnu99 -fPIC -w -DECMULT_WINDOW_SIZE=2 $(CFLAGS_ARCH)

vendor/build/%.o: vendor/secp256k1/src/%.c
	@mkdir -p vendor/build
	$(CC) $(VENDOR_FLAGS) -c -o $@ $<
vendor/build/%.o: vendor/trezor-crypto/%.c
	@mkdir -p vendor/build
	$(CC) $(VENDOR_FLAGS) -c -o $@ $<

libhandwriting.so: handwriting.c handwriting.h harness.c harness.h hw_base.h hw_fingerprint.c hw_read.c hw_read.h \
		hw_search.c hw_layout.c hw_numbers.c hw_find.c hw_words.c hw_reading.c hw_bip39.c hw_verify.c hw_seed.c haller.c haller.h haller_bench.h hw_settings_default.c hw_settings.h $(MATH_SOURCES) $(MATH_HEADERS) $(VENDOR_OBJECTS)
	$(CC) $(CFLAGS) -shared -o $@ handwriting.c harness.c hw_fingerprint.c hw_read.c hw_search.c hw_layout.c hw_numbers.c hw_find.c hw_words.c hw_reading.c hw_bip39.c hw_verify.c hw_seed.c haller.c hw_settings_default.c $(MATH_SOURCES) $(VENDOR_OBJECTS) -lm

.PHONY: clean
clean:
	rm -f libhandwriting.so fuzz/fuzz_*_run $(addprefix fuzz/fuzz_,$(FUZZ_TARGETS))
	rm -rf vendor/build

# Test builds of the harness in C: fuzzing targets of fuzz/fuzz.c under
# AddressSanitizer and UBSan (float-to-int overflows included, any error stops the run).
#   make fuzz-gcc  -> fuzz/fuzz_<target>_run N : N pseudo-random inputs (gcc, no libFuzzer)
#   make fuzz      -> fuzz/fuzz_<target> [libFuzzer options] (clang with libFuzzer; CLANG=clang-19 to choose it)
FUZZ_TARGETS = word reader crop ink analysis box detector line search haller model
FUZZ_SOURCES = fuzz/fuzz.c handwriting.c harness.c hw_fingerprint.c hw_read.c hw_search.c hw_layout.c hw_numbers.c hw_find.c hw_words.c hw_reading.c hw_bip39.c hw_verify.c hw_seed.c haller.c hw_settings_default.c $(MATH_SOURCES)
SANITIZE = -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -fno-omit-frame-pointer
FUZZ_FLAGS = -O1 -g -ffp-contract=off -std=gnu99 -Wall -Wextra -DHW_GENERIC $(SANITIZE)

FUZZ_DEPS = $(FUZZ_SOURCES) handwriting.h harness.h haller.h hw_base.h hw_read.h hw_settings.h $(MATH_HEADERS)
CLANG ?= clang
FUZZ_VENDOR_GCC = $(addprefix vendor/build/fuzz-gcc/,$(notdir $(VENDOR_SOURCES:.c=.o)))
FUZZ_VENDOR_CLANG = $(addprefix vendor/build/fuzz-clang/,$(notdir $(VENDOR_SOURCES:.c=.o)))
upper = $(shell echo $(1) | tr a-z A-Z)

# each target is rebuilt only when a source changed
.PHONY: fuzz-gcc fuzz
fuzz-gcc: $(addprefix fuzz/fuzz_,$(addsuffix _run,$(FUZZ_TARGETS)))
fuzz: $(addprefix fuzz/fuzz_,$(FUZZ_TARGETS))
fuzz/fuzz_%_run: $(FUZZ_DEPS) $(FUZZ_VENDOR_GCC)
	gcc $(FUZZ_FLAGS) -DHW_FUZZ_$(call upper,$*) -DHW_FUZZ_STANDALONE -o $@ $(FUZZ_SOURCES) $(FUZZ_VENDOR_GCC) -lm
fuzz/fuzz_%: $(FUZZ_DEPS) $(FUZZ_VENDOR_CLANG)
	$(CLANG) $(FUZZ_FLAGS) -fsanitize=fuzzer -DHW_FUZZ_$(call upper,$*) -o $@ $(FUZZ_SOURCES) $(FUZZ_VENDOR_CLANG) -lm

# the third-party cryptography of the fingerprint, under the same sanitizers (objects of each compiler apart)
FUZZ_VENDOR_FLAGS = -O1 -g -std=gnu99 -w -DECMULT_WINDOW_SIZE=2 $(SANITIZE)
vendor/build/fuzz-gcc/%.o: vendor/secp256k1/src/%.c
	@mkdir -p $(@D)
	gcc $(FUZZ_VENDOR_FLAGS) -c -o $@ $<
vendor/build/fuzz-gcc/%.o: vendor/trezor-crypto/%.c
	@mkdir -p $(@D)
	gcc $(FUZZ_VENDOR_FLAGS) -c -o $@ $<
vendor/build/fuzz-clang/%.o: vendor/secp256k1/src/%.c
	@mkdir -p $(@D)
	$(CLANG) $(FUZZ_VENDOR_FLAGS) -fsanitize=fuzzer-no-link -c -o $@ $<
vendor/build/fuzz-clang/%.o: vendor/trezor-crypto/%.c
	@mkdir -p $(@D)
	$(CLANG) $(FUZZ_VENDOR_FLAGS) -fsanitize=fuzzer-no-link -c -o $@ $<
