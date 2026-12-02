/*
 * Fingerprint of the BIP32 master key of a BIP39 mnemonic (fingerprint.seed_fingerprint, previously embit): the
 * cryptographic primitives come unchanged from libsecp256k1 (Bitcoin Core) and trezor-crypto (vendor/, VENDOR.md;
 * no primitive written by hand). This file only chains them:
 *   seed = PBKDF2-HMAC-SHA512(mnemonic, "mnemonic" + passphrase, 2048 rounds, 64 bytes)   (BIP39)
 *   I = HMAC-SHA512("Bitcoin seed", seed), master private key = I[0..32)                   (BIP32)
 *   fingerprint = RIPEMD-160(SHA-256(compressed public key))[0..4)
 * The seed, I and the salt holding the passphrase are cleared (memzero) before returning.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "harness.h"
#include "vendor/secp256k1/include/secp256k1.h"
#include "vendor/trezor-crypto/hmac.h"
#include "vendor/trezor-crypto/memzero.h"
#include "vendor/trezor-crypto/pbkdf2.h"
#include "vendor/trezor-crypto/ripemd160.h"
#include "vendor/trezor-crypto/sha2.h"

#define FP_MAX_PASSPHRASE 1024

static secp256k1_context *fp_context;

/* the context of libsecp256k1, created once (not thread safe), randomized with `random32` if given (side channels) */
static secp256k1_context *fp_ctx(const uint8_t *random32)
{
    if (!fp_context) {
        fp_context = secp256k1_context_create(SECP256K1_CONTEXT_NONE);
        if (fp_context && random32 && !secp256k1_context_randomize(fp_context, random32)) {
            secp256k1_context_destroy(fp_context);
            fp_context = NULL;
        }
    }
    return fp_context;
}

int hw_bip32_seed_fingerprint(const uint8_t *seed, int seed_len, const uint8_t *random32, uint8_t *out)
{
    secp256k1_context *ctx = fp_ctx(random32);
    if (!ctx || seed_len < 16 || seed_len > 64)
        return -1;
    static const uint8_t key[] = "Bitcoin seed";
    uint8_t I[64], public_key[33], sha[SHA256_DIGEST_LENGTH], h160[RIPEMD160_DIGEST_LENGTH];
    secp256k1_pubkey pub;
    size_t len = sizeof public_key;
    int status = -2;
    hmac_sha512(key, (uint32_t)(sizeof key - 1), seed, (uint32_t)seed_len, I);
    if (secp256k1_ec_seckey_verify(ctx, I) && secp256k1_ec_pubkey_create(ctx, &pub, I)
        && secp256k1_ec_pubkey_serialize(ctx, public_key, &len, &pub, SECP256K1_EC_COMPRESSED) && len == 33) {
        sha256_Raw(public_key, len, sha);
        ripemd160(sha, sizeof sha, h160);
        memcpy(out, h160, 4);
        status = 0;
    }
    memzero(I, sizeof I);
    memzero(&pub, sizeof pub);
    return status;   /* -2: master key out of range (probability about 2^-127; BIP32: invalid seed) */
}

int hw_bip32_fingerprint(const uint8_t *mnemonic, int mnemonic_len, const uint8_t *passphrase, int passphrase_len,
                         const uint8_t *random32, uint8_t *out)
{
    if (mnemonic_len < 0 || passphrase_len < 0 || passphrase_len > FP_MAX_PASSPHRASE)
        return -1;
    uint8_t salt[8 + FP_MAX_PASSPHRASE], seed[64];
    memcpy(salt, "mnemonic", 8);
    if (passphrase_len)
        memcpy(salt + 8, passphrase, (size_t)passphrase_len);
    pbkdf2_hmac_sha512(mnemonic, (size_t)mnemonic_len, salt, 8 + passphrase_len, 2048, seed, sizeof seed);
    const int status = hw_bip32_seed_fingerprint(seed, sizeof seed, random32, out);
    memzero(seed, sizeof seed);
    memzero(salt, sizeof salt);
    return status;
}
