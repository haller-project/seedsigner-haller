/* Emulator: lock of the LVGL task (recursive mutex, as in esp_lvgl_port). timeout 0 = wait forever. */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
bool lvgl_port_lock(uint32_t timeout_ms);
void lvgl_port_unlock(void);
#ifdef __cplusplus
}
#endif
