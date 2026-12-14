/* PC emulator of the ESP32-P4 application: camera_scanner (QR reading) is absent, as in the Pi emulator. */
#include <string.h>

#include "camera_scanner.h"

const char *cam_scanner_start(bool focus_assist)
{
    (void)focus_assist;
    return "camera_scanner is not available in the emulator (no QR decoding)";
}
void cam_scanner_stop(void) {}
bool cam_scanner_is_running(void) { return false; }
bool cam_scanner_poll_new(const uint8_t **payload, size_t *len)
{
    (void)payload;
    (void)len;
    return false;
}
bool cam_scanner_poll_miss_frame(const uint8_t **payload, size_t *len, cam_scanner_miss_meta_t *meta)
{
    (void)payload;
    (void)len;
    (void)meta;
    return false;
}
void cam_scanner_read_status(cam_scanner_status_t *out)
{
    if (out)
        memset(out, 0, sizeof *out);
}
void cam_scanner_report(int status, int percent)
{
    (void)status;
    (void)percent;
}
void cam_scanner_report_complete(void) {}
void cam_scanner_begin_segments(int total_segments) { (void)total_segments; }
void cam_scanner_segment_event(int status, int piece_index)
{
    (void)status;
    (void)piece_index;
}
bool cam_scanner_set_ae_luma_target(uint8_t target)
{
    (void)target;
    return false;
}
uint8_t cam_scanner_get_ae_luma_target(void) { return 0; }
bool cam_scanner_set_tone(uint8_t gamma_x10, uint8_t black_level)
{
    (void)gamma_x10;
    (void)black_level;
    return false;
}
bool cam_scanner_set_color(uint8_t saturation, uint8_t contrast)
{
    (void)saturation;
    (void)contrast;
    return false;
}
