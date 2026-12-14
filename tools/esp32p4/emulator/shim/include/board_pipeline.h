#pragma once
#include "board.h"
#include "board_config.h"
#include "esp_cam_pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif
cam_pipeline_config_t board_pipeline_default_config(void *display_parent, void *i2c_bus);
typedef enum {
    BOARD_CAM_AE_METERING_DEFAULT = 0,
    BOARD_CAM_AE_METERING_AVERAGE,
    BOARD_CAM_AE_METERING_CENTER,
} board_cam_ae_metering_t;
esp_err_t board_pipeline_set_ae_metering(board_cam_ae_metering_t mode);
#ifdef __cplusplus
}
#endif
