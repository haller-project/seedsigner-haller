/* Emulator: ESP-IDF log to stderr (levels W and E always, I and D if EMU_LOG=1). */
#pragma once
#include "esp_err.h"
#ifdef __cplusplus
extern "C" {
#endif
void emu_log(char level, const char *tag, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
#ifdef __cplusplus
}
#endif
#define ESP_LOGE(tag, ...) emu_log('E', tag, __VA_ARGS__)
#define ESP_LOGW(tag, ...) emu_log('W', tag, __VA_ARGS__)
#define ESP_LOGI(tag, ...) emu_log('I', tag, __VA_ARGS__)
#define ESP_LOGD(tag, ...) emu_log('D', tag, __VA_ARGS__)
#define ESP_LOGV(tag, ...) do { } while (0)
