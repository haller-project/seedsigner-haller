/*
 * Reading of a handwritten seed in the SeedSigner application of the ESP32-P4: the part of the module
 * _haller that owns the memory of the board.
 *
 * Memory (PSRAM): the gray photo is taken by hb_request_still(), before the buffers of the camera, filled from the
 * still of the camera by hb_take_photo() and held until the end of hb_read() (or hb_drop_photo()); the memory of a
 * reading from hb_take_photo() (or hb_read(), for a photo of hb_new_photo()) until its wipe, made after the reading by a task of the lowest
 * priority on the other core (hb_settle() waits for it); a block of haller_review_memory_size() bytes only during
 * one hb_confirm() or hb_choices(). Nothing is held between two calls of the Python application, except the photo
 * between taking and reading it. Every block is cleared before it is freed: it can hold seed words.
 */
#ifndef HALLER_BOARD_H
#define HALLER_BOARD_H

#include <stddef.h>
#include <stdint.h>

#include "haller.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HB_PHOTO_WIDTH 960     /* the whole field of the OV5647, in the orientation of the screen */
#define HB_PHOTO_HEIGHT 1280

/* The size of the still of the next session of camera_entropy: HB_PHOTO_WIDTH x HB_PHOTO_HEIGHT, for that session
 * only (the other paths of the camera keep the square of the board); the gray photo taken before the camera starts
 * (given back by hb_drop_photo). */
void hb_request_still(void);

/* 1 once the photo is captured (latched by camera_entropy, no confirmation shown), else 0. */
int hb_photo_ready(void);

/* Stops the camera, its still converted to gray into the photo taken by hb_request_still (in place if none), the
 * still freed, then the memory of the reading taken, before anything else can split the memory the camera left:
 * 0, or -1 (no still of the expected size). */
int hb_take_photo(void);

/* The photo held, or NULL. */
const uint8_t *hb_photo(int *width, int *height);

/* Clears and frees the photo held and the memory of its reading (no effect without one). */
void hb_drop_photo(void);

/* Tests without the camera (the card, the emulator): a photo of HB_PHOTO_WIDTH x HB_PHOTO_HEIGHT to fill in gray, held
 * as a photo taken; NULL without memory. */
uint8_t *hb_new_photo(void);

/* Bytes of the block of a reading of the photo (HALLER_MEMORY_BYTES of the build, or haller_memory_size). */
size_t hb_read_memory(void);

/* The second core for the networks (HW_PARALLEL): 1 starts its task, at the priority of the caller, on the other core;
 * 0 deletes it. hb_read takes it for the reading; without it the networks run on the core of the caller. */
void hb_second_core(int on);

/* Reads the photo held. `progress` and `fingerprint` as in haller.h. Fills `out`, and calls `crops` with the
 * rectified crop of each word found (gray, width x height; valid during the call) before the photo is dropped.
 * Returns HALLER_OK or a haller_error; the photo is dropped in every case. The block of the reading is wiped and freed
 * after it, in the background (hb_settle). */
typedef void (*hb_crop_fn)(int position, const uint8_t *gray, int width, int height, void *user);
int hb_read(haller_progress_fn progress, void *progress_user, haller_fingerprint_fn fingerprint,
            void *fingerprint_user, hb_crop_fn crops, void *crops_user, haller_result *out);

/* Returns once the block of the last reading is wiped and freed (hb_read hands it to a task that does it while the
 * result is shown; the next hb_read waits for it as well): for the end of the flow. */
void hb_settle(void);

/* haller_confirm and haller_choices in a block of their own. */
int hb_confirm(const haller_result *in, int position, uint16_t word, haller_result *out);
int hb_choices(const haller_result *result, int position, haller_choice *out, int max);

#ifdef __cplusplus
}
#endif

#endif
