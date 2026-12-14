/* Emulator: the hardware random number generator of the ESP32 is replaced by the kernel getrandom(2). */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <sys/random.h>
static inline void esp_fill_random(void *buf, size_t len)
{
    uint8_t *p = (uint8_t *)buf;
    while (len) {
        const ssize_t n = getrandom(p, len, 0);
        if (n > 0) {
            p += n;
            len -= (size_t)n;
        }
    }
}
static inline uint32_t esp_random(void)
{
    uint32_t v;
    esp_fill_random(&v, sizeof v);
    return v;
}
