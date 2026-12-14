/* PC emulator of the ESP32-P4 application: internal functions shared by the files of shim/src. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void emu_log(char level, const char *tag, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
void *emu_py_heap_alloc(size_t size);
void emu_py_heap_free(void *p);
size_t emu_py_max_new_split(void);
void emu_heap_stats(size_t *total, size_t *in_use, size_t *peak_use);
uint64_t emu_now_us(void);
const char *emu_dir(void);              /* session directory (EMU_DIR, default ".") */
void emu_event(const char *json);       /* line appended to emu_events.jsonl, translated by emulator.py (words read are never logged) */
void seedsigner_board_startup(void);    /* display_manager.cpp */
#ifdef __cplusplus
}
#endif
