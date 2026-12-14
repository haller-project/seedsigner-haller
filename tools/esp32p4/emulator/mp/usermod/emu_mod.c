/*
 * PC emulator of the ESP32-P4 application: module _emu.
 *   startup()      start of the board (MICROPY_BOARD_STARTUP: seedsigner_board_startup of display_manager.cpp,
 *                  display, boot logo, backlight), once
 *   mem()          simulated PSRAM: (total, in use, peak) in bytes
 *   event(json)    line appended to emu_events.jsonl of the session directory (read by emulator.py)
 */
#include "py/obj.h"
#include "py/runtime.h"

#include "emu.h"

/* Largest area the Python heap may still take (MICROPY_GC_SPLIT_HEAP_AUTO; esp32 port: the largest free block of the
 * ESP-IDF heap), here in the simulated PSRAM (shim/src/emu_heap.c). */
size_t gc_get_max_new_split(void)
{
    return emu_py_max_new_split();
}

static int started;

static mp_obj_t emu_startup(void)
{
    if (!started) {
        started = 1;
        seedsigner_board_startup();
    }
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_0(emu_startup_obj, emu_startup);

static mp_obj_t emu_mem(void)
{
    size_t t, u, p;
    emu_heap_stats(&t, &u, &p);
    mp_obj_t v[3] = {mp_obj_new_int_from_uint(t), mp_obj_new_int_from_uint(u), mp_obj_new_int_from_uint(p)};
    return mp_obj_new_tuple(3, v);
}
static MP_DEFINE_CONST_FUN_OBJ_0(emu_mem_obj, emu_mem);

static mp_obj_t emu_event_py(mp_obj_t s)
{
    emu_event(mp_obj_str_get_str(s));
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_1(emu_event_obj, emu_event_py);

static const mp_rom_map_elem_t emu_globals_table[] = {
    {MP_ROM_QSTR(MP_QSTR___name__), MP_ROM_QSTR(MP_QSTR__emu)},
    {MP_ROM_QSTR(MP_QSTR_startup), MP_ROM_PTR(&emu_startup_obj)},
    {MP_ROM_QSTR(MP_QSTR_mem), MP_ROM_PTR(&emu_mem_obj)},
    {MP_ROM_QSTR(MP_QSTR_event), MP_ROM_PTR(&emu_event_obj)},
};
static MP_DEFINE_CONST_DICT(emu_globals, emu_globals_table);

const mp_obj_module_t emu_user_cmodule = {
    .base = {&mp_type_module},
    .globals = (mp_obj_dict_t *)&emu_globals,
};
MP_REGISTER_MODULE(MP_QSTR__emu, emu_user_cmodule);
