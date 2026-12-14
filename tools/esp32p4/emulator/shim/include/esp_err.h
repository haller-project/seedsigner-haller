/* PC emulator of the ESP32-P4 application: subset of ESP-IDF used by the board sources. */
#pragma once
#include <stdint.h>
typedef int esp_err_t;
#define ESP_OK 0
#define ESP_FAIL -1
#define ESP_ERR_NO_MEM 0x101
#define ESP_ERR_INVALID_ARG 0x102
#define ESP_ERR_NOT_SUPPORTED 0x106
#ifdef __cplusplus
extern "C" {
#endif
const char *esp_err_to_name(esp_err_t e);
#ifdef __cplusplus
}
#endif
