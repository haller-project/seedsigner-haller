/* Emulator: interface of board_common/src/board.h (landscape: CONFIG_BOARD_LANDSCAPE). */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"
#include "lvgl.h"
#define BOARD_LANDSCAPE 1
#define BOARD_DISP_H_RES BOARD_LCD_V_RES
#define BOARD_DISP_V_RES BOARD_LCD_H_RES
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    bool landscape;
} board_app_config_t;
int board_init(const board_app_config_t *app_cfg, lv_display_t **disp, lv_indev_t **touch_indev);
void board_set_render_interval_ms(uint32_t interval_ms);
void board_display_partition_suspend(void);
void board_display_partition_resume(void);
#ifdef __cplusplus
}
#endif
