/*
 * MicroPython module _haller: the reading of a handwritten seed in the SeedSigner application of the ESP32-P4
 *, on the engine Haller (haller.h) and the memory of the board (haller_board.h). The public API is the
 * Python module seedsigner.helpers.haller; only it imports this one.
 *
 *   request_still()                       the next camera_entropy session takes the whole field (960 x 1280)
 *   photo_ready() -> bool                 the photo is captured (no confirmation)
 *   take_photo() -> bool                  stops the camera, keeping the photo in gray
 *   drop_photo()
 *   settle()                              returns once the memory of the last reading is wiped (made after the
 *                                         reading, in the background, while its result is shown)
 *   read(fingerprint) -> (state, summary, crops)
 *                                         reads the photo held (then dropped); fingerprint(mnemonic: str) -> bytes
 *                                         of 4 (the host's BIP32 fingerprint); state: the result as bytes, for
 *                                         confirm and choices; summary: dict; crops: tuple of (gray bytes, w, h)
 *   confirm(state, position, word) -> (state, summary)
 *   choices(state, position, count) -> tuple of (word, probability)
 *   word(index) -> str, index(word) -> int (-1 if not a BIP39 word)
 *   check_code(indices) -> str            the Word Check Code of 12 to 24 words (haller_check_code, experimental)
 *   reading_screen(cfg_json), checks_screen(cfg_json), word_screen(cfg_json, crop, width, height),
 *   code_screen(cfg_json)
 *   read_memory() -> int                  bytes of the block of a reading
 *   photo_buffer() -> bytearray           tests without the camera: a new photo, 960 x 1280 gray, written in place
 *                                         (bytearray on the memory of the board, valid until the reading)
 *   psram() -> (free, largest, minimum)   PSRAM of the board: free bytes, largest block, lowest free since boot
 * Errors of the engine raise OSError (MemoryError for the memory); an exception of `fingerprint` is raised again.
 *
 * The reading runs in a FreeRTOS task of its own (READ_STACK bytes of stack, on the core and at the priority of the
 * caller): the stack of mp_task (16 KB) does not hold the engine. The caller waits with the lock of
 * MicroPython released and runs, in its own thread, the calls of the reading that use Python (the fingerprint of a
 * seed, the crops of the words); the progress (C, LVGL) is drawn by the task.
 */
#include <string.h>

#include "py/nlr.h"
#include "py/obj.h"
#include "py/objstr.h"
#include "py/runtime.h"

#include "display_manager.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#if __has_include("freertos/idf_additions.h")
#include "freertos/idf_additions.h"   /* xTaskCreatePinnedToCoreWithCaps (ESP-IDF; the emulator: task.h) */
#endif
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "py/mpthread.h"
#include "haller.h"
#include "haller_board.h"
#include "haller_screens.h"

static void raise_engine_error(int e)
{
    if (e == HALLER_ERR_MEMORY)
        mp_raise_msg(&mp_type_MemoryError, MP_ERROR_TEXT("haller: memory"));
    mp_raise_msg_varg(&mp_type_OSError, MP_ERROR_TEXT("haller: %s"), haller_error_text(e));
}

static void store(mp_obj_t d, qstr key, mp_obj_t value)
{
    mp_obj_dict_store(d, MP_OBJ_NEW_QSTR(key), value);
}

/* the result as Python values (no pointer, no private state) */
static mp_obj_t summary(const haller_result *r)
{
    mp_obj_t d = mp_obj_new_dict(16);
    store(d, MP_QSTR_status, MP_OBJ_NEW_SMALL_INT(r->status));
    store(d, MP_QSTR_confidence, MP_OBJ_NEW_SMALL_INT(r->confidence));
    store(d, MP_QSTR_failure, MP_OBJ_NEW_SMALL_INT(r->failure));
    store(d, MP_QSTR_found_count, MP_OBJ_NEW_SMALL_INT(r->found_count));
    store(d, MP_QSTR_caveat, MP_OBJ_NEW_SMALL_INT(r->caveat));
    store(d, MP_QSTR_checksum_valid, mp_obj_new_bool(r->checksum_valid));
    mp_obj_t words[HALLER_MAX_WORDS], doubtful = mp_obj_new_list(0, NULL), confirmed = mp_obj_new_list(0, NULL);
    mp_obj_t order[HALLER_MAX_WORDS], suggestions = mp_obj_new_dict(0);
    const int n = r->count >= 0 && r->count <= HALLER_MAX_WORDS ? r->count : 0;
    for (int k = 0; k < n; k++) {
        words[k] = MP_OBJ_NEW_SMALL_INT(r->words[k].word);
        if (r->words[k].doubtful)
            mp_obj_list_append(doubtful, MP_OBJ_NEW_SMALL_INT(k));
        if (r->words[k].confirmed)
            mp_obj_list_append(confirmed, MP_OBJ_NEW_SMALL_INT(k));
        order[k] = MP_OBJ_NEW_SMALL_INT(r->review_order[k]);
        if (r->suggestion[k] != HALLER_NO_WORD)
            mp_obj_dict_store(suggestions, MP_OBJ_NEW_SMALL_INT(k), MP_OBJ_NEW_SMALL_INT(r->suggestion[k]));
    }
    store(d, MP_QSTR_words, mp_obj_new_tuple(n, words));
    store(d, MP_QSTR_doubtful, doubtful);
    store(d, MP_QSTR_confirmed, confirmed);
    store(d, MP_QSTR_fingerprint, MP_OBJ_NEW_SMALL_INT(r->fingerprint));
    store(d, MP_QSTR_fingerprint_text, mp_obj_new_str(r->fingerprint_text, strnlen(r->fingerprint_text, 8)));
    store(d, MP_QSTR_check_code, MP_OBJ_NEW_SMALL_INT(r->check_code));
    store(d, MP_QSTR_check_code_text, mp_obj_new_str(r->check_code_text, strnlen(r->check_code_text, 7)));
    store(d, MP_QSTR_suggestions, suggestions);
    store(d, MP_QSTR_review_optional, mp_obj_new_bool(r->review_optional));
    store(d, MP_QSTR_review_order, mp_obj_new_tuple(n, order));
    return d;
}

static const haller_result *state_of(mp_obj_t state)
{
    mp_buffer_info_t b;
    mp_get_buffer_raise(state, &b, MP_BUFFER_READ);
    if (b.len != sizeof(haller_result))
        mp_raise_ValueError(MP_ERROR_TEXT("haller: not a reading"));
    return (const haller_result *)b.buf;
}

/* ---------- photo */

static mp_obj_t mp_request_still(void)
{
    hb_request_still();
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_0(request_still_obj, mp_request_still);

static mp_obj_t mp_photo_ready(void)
{
    return mp_obj_new_bool(hb_photo_ready());
}
static MP_DEFINE_CONST_FUN_OBJ_0(photo_ready_obj, mp_photo_ready);

static mp_obj_t mp_take_photo(void)
{
    return mp_obj_new_bool(hb_take_photo() == 0);
}
static MP_DEFINE_CONST_FUN_OBJ_0(take_photo_obj, mp_take_photo);

static mp_obj_t mp_drop_photo(void)
{
    hb_drop_photo();
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_0(drop_photo_obj, mp_drop_photo);

static mp_obj_t mp_settle(void)
{
    MP_THREAD_GIL_EXIT();
    hb_settle();
    MP_THREAD_GIL_ENTER();
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_0(settle_obj, mp_settle);

/* ---------- reading */

typedef struct {
    mp_obj_t fingerprint;     /* the host's function */
    mp_obj_t error;           /* its exception, or MP_OBJ_NULL */
    mp_obj_t crops;           /* list of (gray, w, h) */
} read_call;

static void on_progress(const haller_progress *p, void *user)
{
    (void)user;
    haller_reading_progress(p, p->word >= 0 ? haller_bip39_word(p->word_read) : NULL);
    vTaskDelay(1);   /* the display and the idle task of this core run between two events */
}

static int on_fingerprint(const char *mnemonic, size_t length, uint8_t out[4], void *user)
{
    read_call *c = user;
    if (c->error != MP_OBJ_NULL)
        return -1;
    nlr_buf_t nlr;
    if (nlr_push(&nlr) == 0) {
        mp_obj_t fp = mp_call_function_1(c->fingerprint, mp_obj_new_str(mnemonic, length));
        mp_buffer_info_t b;
        mp_get_buffer_raise(fp, &b, MP_BUFFER_READ);
        if (b.len != 4)
            mp_raise_ValueError(MP_ERROR_TEXT("haller: a fingerprint has 4 bytes"));
        memcpy(out, b.buf, 4);
        nlr_pop();
        return 0;
    }
    c->error = MP_OBJ_FROM_PTR(nlr.ret_val);
    return -1;
}

static void on_crop(int position, const uint8_t *gray, int width, int height, void *user)
{
    read_call *c = user;
    mp_obj_t t[3] = {mp_obj_new_bytes(gray, (size_t)width * height), MP_OBJ_NEW_SMALL_INT(width),
                     MP_OBJ_NEW_SMALL_INT(height)};
    mp_obj_list_append(c->crops, mp_obj_new_tuple(3, t));
}

/* the stack of the task of a reading: the engine takes about 20 KB at most (measured on 203 pages) */
#define READ_STACK (32 * 1024)

/* a reading in its task; the calls that use Python are passed to the thread of MicroPython (serve) */
typedef struct {
    read_call *call;
    haller_result *result;
    int error;
    volatile int done;
    /* the pending call of the task: kind (0 none, 1 fingerprint, 2 crop), its arguments and its value */
    volatile int kind;
    const char *mnemonic;
    size_t length;
    uint8_t *fingerprint;
    int position, width, height, value;
    const uint8_t *gray;
    SemaphoreHandle_t wake, served;
} read_job;

static int job_fingerprint(const char *mnemonic, size_t length, uint8_t out[4], void *user)
{
    read_job *j = user;
    j->mnemonic = mnemonic, j->length = length, j->fingerprint = out, j->kind = 1;
    xSemaphoreGive(j->wake);
    xSemaphoreTake(j->served, portMAX_DELAY);
    return j->value;
}

static void job_crop(int position, const uint8_t *gray, int width, int height, void *user)
{
    read_job *j = user;
    j->position = position, j->gray = gray, j->width = width, j->height = height, j->kind = 2;
    xSemaphoreGive(j->wake);
    xSemaphoreTake(j->served, portMAX_DELAY);
}

static void read_task(void *arg)
{
    read_job *j = arg;
    j->error = hb_read(on_progress, NULL, job_fingerprint, j, job_crop, j, j->result);
    j->done = 1;
    xSemaphoreGive(j->wake);
    for (;;)   /* deleted by the caller (vTaskDeleteWithCaps), which runs on the same core */
        vTaskSuspend(NULL);
}

/* a call of the task, in the thread of MicroPython (lock held); an exception is kept for the end of the reading */
static void serve(read_job *j)
{
    read_call *c = j->call;
    if (j->kind == 1) {
        j->value = on_fingerprint(j->mnemonic, j->length, j->fingerprint, c);
    } else if (c->error == MP_OBJ_NULL) {
        nlr_buf_t nlr;
        if (nlr_push(&nlr) == 0) {
            on_crop(j->position, j->gray, j->width, j->height, c);
            nlr_pop();
        } else {
            c->error = MP_OBJ_FROM_PTR(nlr.ret_val);
        }
    }
    j->kind = 0;
}

static mp_obj_t mp_read(mp_obj_t fingerprint)
{
    if (!mp_obj_is_callable(fingerprint))
        mp_raise_TypeError(MP_ERROR_TEXT("haller: fingerprint must be callable"));
    {
        int w, h;
        const uint8_t *gray = hb_photo(&w, &h);
        if (!gray)
            mp_raise_ValueError(MP_ERROR_TEXT("haller: no photo"));
        haller_reading_photo(gray, w, h);
    }
    read_call c = {fingerprint, MP_OBJ_NULL, mp_obj_new_list(0, NULL)};
    haller_result *r = m_new(haller_result, 1);
    read_job j = {.call = &c, .result = r};
    j.wake = xSemaphoreCreateBinary();
    j.served = xSemaphoreCreateBinary();
    TaskHandle_t task = NULL;
    const BaseType_t core = xPortGetCoreID();
    const UBaseType_t priority = uxTaskPriorityGet(NULL);
    if (j.wake && j.served
        && xTaskCreatePinnedToCoreWithCaps(read_task, "haller_read", READ_STACK, &j, priority, &task, core,
                                           MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) != pdPASS
        && xTaskCreatePinnedToCoreWithCaps(read_task, "haller_read", READ_STACK, &j, priority, &task, core,
                                           MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS)
        task = NULL;
    if (!task) {
        if (j.wake)
            vSemaphoreDelete(j.wake);
        if (j.served)
            vSemaphoreDelete(j.served);
        m_del(haller_result, r, 1);
        mp_raise_msg(&mp_type_MemoryError, MP_ERROR_TEXT("haller: no task for the reading"));
    }
    MP_THREAD_GIL_EXIT();
    for (;;) {
        xSemaphoreTake(j.wake, portMAX_DELAY);
        if (j.kind) {
            MP_THREAD_GIL_ENTER();
            serve(&j);
            MP_THREAD_GIL_EXIT();
            xSemaphoreGive(j.served);
        } else if (j.done) {
            break;
        }
    }
    MP_THREAD_GIL_ENTER();
    vTaskDeleteWithCaps(task);   /* done: it touches the job no more */
    vSemaphoreDelete(j.wake);
    vSemaphoreDelete(j.served);
    const int e = j.error;
    mp_obj_t out[3] = {mp_obj_new_bytes((const uint8_t *)r, sizeof *r), MP_OBJ_NULL, MP_OBJ_NULL};
    if (!e)
        out[1] = summary(r);
    memset(r, 0, sizeof *r);
    m_del(haller_result, r, 1);
    if (c.error != MP_OBJ_NULL)
        nlr_raise(c.error);
    if (e)
        raise_engine_error(e);
    out[2] = mp_obj_new_tuple(((mp_obj_list_t *)MP_OBJ_TO_PTR(c.crops))->len,
                              ((mp_obj_list_t *)MP_OBJ_TO_PTR(c.crops))->items);
    return mp_obj_new_tuple(3, out);
}
static MP_DEFINE_CONST_FUN_OBJ_1(read_obj, mp_read);

static mp_obj_t mp_confirm(mp_obj_t state, mp_obj_t position, mp_obj_t word)
{
    const haller_result *in = state_of(state);
    haller_result *r = m_new(haller_result, 1);
    const mp_int_t w = mp_obj_get_int(word);
    const int e = w < 0 || w >= 2048 ? HALLER_ERR_ARGUMENT : hb_confirm(in, mp_obj_get_int(position), (uint16_t)w, r);
    mp_obj_t out[2] = {MP_OBJ_NULL, MP_OBJ_NULL};
    if (!e) {
        out[0] = mp_obj_new_bytes((const uint8_t *)r, sizeof *r);
        out[1] = summary(r);
    }
    memset(r, 0, sizeof *r);
    m_del(haller_result, r, 1);
    if (e)
        raise_engine_error(e);
    return mp_obj_new_tuple(2, out);
}
static MP_DEFINE_CONST_FUN_OBJ_3(confirm_obj, mp_confirm);

static mp_obj_t mp_choices(mp_obj_t state, mp_obj_t position, mp_obj_t count)
{
    haller_choice c[HALLER_MAX_CANDIDATES];
    mp_int_t max = mp_obj_get_int(count);
    if (max < 0)
        max = 0;
    if (max > HALLER_MAX_CANDIDATES)
        max = HALLER_MAX_CANDIDATES;
    const int n = hb_choices(state_of(state), mp_obj_get_int(position), c, (int)max);
    if (n < 0)
        raise_engine_error(n);
    mp_obj_t items[HALLER_MAX_CANDIDATES];
    for (int i = 0; i < n; i++) {
        mp_obj_t t[2] = {mp_obj_new_str_from_cstr(haller_bip39_word(c[i].word)), mp_obj_new_float(c[i].probability)};
        items[i] = mp_obj_new_tuple(2, t);
    }
    return mp_obj_new_tuple(n, items);
}
static MP_DEFINE_CONST_FUN_OBJ_3(choices_obj, mp_choices);

static mp_obj_t mp_word(mp_obj_t index)
{
    const mp_int_t i = mp_obj_get_int(index);
    if (i < 0 || i >= 2048)
        mp_raise_ValueError(MP_ERROR_TEXT("haller: not a word index"));
    return mp_obj_new_str_from_cstr(haller_bip39_word((uint16_t)i));
}
static MP_DEFINE_CONST_FUN_OBJ_1(word_obj, mp_word);

static mp_obj_t mp_index(mp_obj_t word)
{
    return MP_OBJ_NEW_SMALL_INT(haller_bip39_index(mp_obj_str_get_str(word)));
}
static MP_DEFINE_CONST_FUN_OBJ_1(index_obj, mp_index);

static mp_obj_t mp_check_code(mp_obj_t indices)
{
    size_t n;
    mp_obj_t *items;
    mp_obj_get_array(indices, &n, &items);
    uint16_t words[HALLER_MAX_WORDS];
    if (n > HALLER_MAX_WORDS)
        raise_engine_error(HALLER_ERR_ARGUMENT);
    for (size_t i = 0; i < n; i++) {
        const mp_int_t w = mp_obj_get_int(items[i]);
        if (w < 0 || w >= 2048)
            raise_engine_error(HALLER_ERR_ARGUMENT);
        words[i] = (uint16_t)w;
    }
    char code[8];
    const int e = haller_check_code(words, (int)n, code);
    if (e)
        raise_engine_error(e);
    return mp_obj_new_str_from_cstr(code);
}
static MP_DEFINE_CONST_FUN_OBJ_1(check_code_obj, mp_check_code);

static mp_obj_t mp_read_memory(void)
{
    return mp_obj_new_int_from_uint(hb_read_memory());
}
static MP_DEFINE_CONST_FUN_OBJ_0(read_memory_obj, mp_read_memory);

static mp_obj_t mp_photo_buffer(void)
{
    uint8_t *p = hb_new_photo();
    if (!p)
        mp_raise_msg(&mp_type_MemoryError, MP_ERROR_TEXT("haller: memory"));
    return mp_obj_new_bytearray_by_ref((size_t)HB_PHOTO_WIDTH * HB_PHOTO_HEIGHT, p);
}
static MP_DEFINE_CONST_FUN_OBJ_0(photo_buffer_obj, mp_photo_buffer);

static mp_obj_t mp_psram(void)
{
    const uint32_t caps = MALLOC_CAP_SPIRAM;
    mp_obj_t t[3] = {mp_obj_new_int_from_uint(heap_caps_get_free_size(caps)),
                     mp_obj_new_int_from_uint(heap_caps_get_largest_free_block(caps)),
                     mp_obj_new_int_from_uint(heap_caps_get_minimum_free_size(caps))};
    return mp_obj_new_tuple(3, t);
}
static MP_DEFINE_CONST_FUN_OBJ_0(psram_obj, mp_psram);

/* ---------- screens (display_manager.run_screen: built under the lock of LVGL) */

static mp_obj_t run(display_manager_ui_callback_t fn, mp_obj_t cfg_json)
{
    const char *err = run_screen(fn, (void *)mp_obj_str_get_str(cfg_json));
    if (err)
        mp_raise_msg_varg(&mp_type_ValueError, MP_ERROR_TEXT("%s"), err);
    return mp_const_none;
}

static mp_obj_t mp_reading_screen(mp_obj_t cfg_json)
{
    return run(haller_reading_screen, cfg_json);
}
static MP_DEFINE_CONST_FUN_OBJ_1(reading_screen_obj, mp_reading_screen);

static mp_obj_t mp_checks_screen(mp_obj_t cfg_json)
{
    return run(haller_checks_screen, cfg_json);
}
static MP_DEFINE_CONST_FUN_OBJ_1(checks_screen_obj, mp_checks_screen);

static mp_obj_t mp_word_screen(size_t n_args, const mp_obj_t *args)
{
    mp_buffer_info_t b;
    mp_get_buffer_raise(args[1], &b, MP_BUFFER_READ);
    const mp_int_t w = mp_obj_get_int(args[2]), h = mp_obj_get_int(args[3]);
    if (w <= 0 || h <= 0 || (size_t)(w * h) > b.len)
        mp_raise_ValueError(MP_ERROR_TEXT("haller: crop too small"));
    if (haller_word_screen_image(b.buf, (int)w, (int)h))
        mp_raise_msg(&mp_type_MemoryError, MP_ERROR_TEXT("haller: memory"));
    return run(haller_word_screen, args[0]);
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(word_screen_obj, 4, 4, mp_word_screen);

static mp_obj_t mp_code_screen(mp_obj_t cfg_json)
{
    return run(haller_code_screen, cfg_json);
}
static MP_DEFINE_CONST_FUN_OBJ_1(code_screen_obj, mp_code_screen);

static const mp_rom_map_elem_t haller_globals_table[] = {
    {MP_ROM_QSTR(MP_QSTR___name__), MP_ROM_QSTR(MP_QSTR__haller)},
    {MP_ROM_QSTR(MP_QSTR_request_still), MP_ROM_PTR(&request_still_obj)},
    {MP_ROM_QSTR(MP_QSTR_photo_ready), MP_ROM_PTR(&photo_ready_obj)},
    {MP_ROM_QSTR(MP_QSTR_take_photo), MP_ROM_PTR(&take_photo_obj)},
    {MP_ROM_QSTR(MP_QSTR_drop_photo), MP_ROM_PTR(&drop_photo_obj)},
    {MP_ROM_QSTR(MP_QSTR_settle), MP_ROM_PTR(&settle_obj)},
    {MP_ROM_QSTR(MP_QSTR_read), MP_ROM_PTR(&read_obj)},
    {MP_ROM_QSTR(MP_QSTR_confirm), MP_ROM_PTR(&confirm_obj)},
    {MP_ROM_QSTR(MP_QSTR_choices), MP_ROM_PTR(&choices_obj)},
    {MP_ROM_QSTR(MP_QSTR_word), MP_ROM_PTR(&word_obj)},
    {MP_ROM_QSTR(MP_QSTR_index), MP_ROM_PTR(&index_obj)},
    {MP_ROM_QSTR(MP_QSTR_check_code), MP_ROM_PTR(&check_code_obj)},
    {MP_ROM_QSTR(MP_QSTR_read_memory), MP_ROM_PTR(&read_memory_obj)},
    {MP_ROM_QSTR(MP_QSTR_photo_buffer), MP_ROM_PTR(&photo_buffer_obj)},
    {MP_ROM_QSTR(MP_QSTR_psram), MP_ROM_PTR(&psram_obj)},
    {MP_ROM_QSTR(MP_QSTR_reading_screen), MP_ROM_PTR(&reading_screen_obj)},
    {MP_ROM_QSTR(MP_QSTR_checks_screen), MP_ROM_PTR(&checks_screen_obj)},
    {MP_ROM_QSTR(MP_QSTR_code_screen), MP_ROM_PTR(&code_screen_obj)},
    {MP_ROM_QSTR(MP_QSTR_word_screen), MP_ROM_PTR(&word_screen_obj)},
};
static MP_DEFINE_CONST_DICT(haller_globals, haller_globals_table);

const mp_obj_module_t mp_module_haller_esp = {
    .base = {&mp_type_module},
    .globals = (mp_obj_dict_t *)&haller_globals,
};
MP_REGISTER_MODULE(MP_QSTR__haller, mp_module_haller_esp);
