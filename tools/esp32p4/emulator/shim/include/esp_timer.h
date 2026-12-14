#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int64_t esp_timer_get_time(void);   /* µs since start (monotonic clock) */
#ifdef __cplusplus
}
#endif
