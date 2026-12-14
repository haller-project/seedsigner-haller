/* Emulator: FreeRTOS on pthreads (emu_rtos.c), only for the functions used by the board sources.
 * One tick = 1 ms. Priorities and core affinity are stored but have no effect. */
#pragma once
#include <stdint.h>
#include <stddef.h>
typedef int BaseType_t;
typedef unsigned int UBaseType_t;
typedef uint32_t TickType_t;
typedef struct emu_task *TaskHandle_t;
typedef struct emu_sem *SemaphoreHandle_t;
#define pdTRUE 1
#define pdFALSE 0
#define pdPASS 1
#define pdFAIL 0
#define portMAX_DELAY 0xFFFFFFFFu
#define pdMS_TO_TICKS(ms) ((TickType_t)(ms))
#define portTICK_PERIOD_MS 1
#define tskNO_AFFINITY 0x7FFFFFFF
