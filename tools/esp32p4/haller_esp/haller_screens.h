/*
 * Screens of the reading of a handwritten seed in the SeedSigner application of the ESP32-P4, built
 * with the scaffold of seedsigner-lvgl-screens like the screens of Keith Mukai. Every text comes translated from
 * the application (cfg); the screens hold no policy.
 *
 *   haller_reading_screen(cfg)    the reading under way: the photo with the word being read outlined, its first
 *                                 reading, the document found, the step and its counter, a bar. Fed by
 *                                 haller_reading_progress(); no result (the reading returns to the application).
 *   haller_checks_screen(cfg)     the result of the reading: one row per check (the confidence of the reader first), a note, buttons.
 *   haller_word_screen(cfg)       one word to check: the crop of the word (haller_word_screen_image), a note, the
 *                                 readings as buttons.
 *   haller_code_screen(cfg)       the Word Check Code of a seed, large, in the accent color, and what it brings.
 */
#ifndef HALLER_SCREENS_H
#define HALLER_SCREENS_H

#include <stdint.h>

#include "haller.h"

#ifdef __cplusplus
extern "C" {
#endif

void haller_reading_screen(void *ctx_json);
/* the photo of the reading screen (gray, width x height), drawn as a thumbnail; to call once it is built */
void haller_reading_photo(const uint8_t *gray, int width, int height);
/* an event of the reading (from the thread of the reading: takes the lock of LVGL); `word_text`: the first reading
   of progress->word, or NULL */
void haller_reading_progress(const haller_progress *progress, const char *word_text);

void haller_checks_screen(void *ctx_json);

/* the crop shown by the next haller_word_screen (gray, copied) */
int haller_word_screen_image(const uint8_t *gray, int width, int height);
void haller_word_screen(void *ctx_json);

void haller_code_screen(void *ctx_json);

#ifdef __cplusplus
}
#endif

#endif
