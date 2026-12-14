/* Emulator: API of esp-camera-pipeline (include/esp_cam_pipeline.h); the camera is a supplied photo
 * (emu_camera.c). Same types and signatures as on the board for the functions that are called. */
#pragma once
#include <esp_err.h>
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct cam_pipeline *cam_pipeline_handle_t;
typedef struct {
    uint32_t display_width;
    uint32_t display_height;
    uint32_t rotation;
    bool mirror_x;
    bool mirror_y;
    uint32_t still_width;
    uint32_t still_height;
    const void *camera_driver;
    const void *camera_config;
    const void *display_driver;
    const void *display_config;
    void *display_parent;
} cam_pipeline_config_t;
cam_pipeline_handle_t cam_pipeline_create(const cam_pipeline_config_t *config);
void cam_pipeline_destroy(cam_pipeline_handle_t handle);
const uint8_t *cam_pipeline_lock_frame(cam_pipeline_handle_t handle);
const uint8_t *cam_pipeline_lock_frame_gen(cam_pipeline_handle_t handle, uint32_t *generation);
void cam_pipeline_release_frame(cam_pipeline_handle_t handle);
void cam_pipeline_freeze(cam_pipeline_handle_t handle);
void cam_pipeline_unfreeze(cam_pipeline_handle_t handle);
bool cam_pipeline_still_supported(cam_pipeline_handle_t handle);
void cam_pipeline_request_still(cam_pipeline_handle_t handle);
const uint8_t *cam_pipeline_lock_still(cam_pipeline_handle_t handle);
#ifdef __cplusplus
}
#endif
