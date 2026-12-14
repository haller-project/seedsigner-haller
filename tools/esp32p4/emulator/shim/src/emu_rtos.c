/*
 * PC emulator of the ESP32-P4 application: FreeRTOS on pthreads, for the functions used by the board sources
 * (haller_board.c, cam_pipeline_entropy.c, display_manager.cpp). One tick = 1 ms. Priorities and cores are
 * stored without effect; xPortGetCoreID returns 1 for the MicroPython thread (board MP_TASK_COREID), 0 elsewhere.
 */
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <time.h>

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

struct emu_task {
    pthread_t th;
    TaskFunction_t fn;
    void *arg;
    UBaseType_t prio;
    int core;
    int deleted;
    int parked;
    pthread_mutex_t mu;
    pthread_cond_t cv;
};

static __thread struct emu_task *cur_task;
static __thread int is_main_unset = 1;

static void *trampoline(void *p)
{
    struct emu_task *t = p;
    cur_task = t;
    is_main_unset = 0;
    t->fn(t->arg);
    /* end without vTaskDelete: the task stays "parked" until it is deleted */
    vTaskSuspend(NULL);
    return NULL;
}

BaseType_t xTaskCreatePinnedToCore(TaskFunction_t fn, const char *name, uint32_t stack, void *arg, UBaseType_t prio,
                                   TaskHandle_t *out, BaseType_t core)
{
    (void)name;
    struct emu_task *t = calloc(1, sizeof *t);
    if (!t)
        return pdFAIL;
    t->fn = fn;
    t->arg = arg;
    t->prio = prio;
    t->core = core == tskNO_AFFINITY ? -1 : core;
    pthread_mutex_init(&t->mu, NULL);
    pthread_cond_init(&t->cv, NULL);
    pthread_attr_t a;
    pthread_attr_init(&a);
    /* board task stacks are in bytes; minimum of 256 KB for the host libraries */
    pthread_attr_setstacksize(&a, stack < 256 * 1024 ? 256 * 1024 : stack * 2);
    const int e = pthread_create(&t->th, &a, trampoline, t);
    pthread_attr_destroy(&a);
    if (e) {
        free(t);
        return pdFAIL;
    }
    if (out)
        *out = t;
    return pdPASS;
}

BaseType_t xTaskCreatePinnedToCoreWithCaps(TaskFunction_t fn, const char *name, uint32_t stack, void *arg,
                                           UBaseType_t prio, TaskHandle_t *out, BaseType_t core, uint32_t caps)
{
    (void)caps;
    return xTaskCreatePinnedToCore(fn, name, stack, arg, prio, out, core);
}

void vTaskDelay(TickType_t ticks)
{
    struct timespec ts = {ticks / 1000, (long)(ticks % 1000) * 1000000L};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {
    }
}

void vTaskSuspend(TaskHandle_t t)
{
    if (t != NULL && t != cur_task)
        return;   /* suspending another task: not used by the compiled sources */
    t = cur_task;
    if (!t) {
        for (;;)
            vTaskDelay(1000000);
    }
    pthread_mutex_lock(&t->mu);
    t->parked = 1;
    pthread_cond_broadcast(&t->cv);
    while (!t->deleted)
        pthread_cond_wait(&t->cv, &t->mu);
    pthread_mutex_unlock(&t->mu);
    pthread_exit(NULL);
}

void vTaskDelete(TaskHandle_t t)
{
    if (t == NULL || t == cur_task) {
        /* self-deletion (wipe task of haller_board.c, one per read): the thread is detached so that its stack
           is released; the handle is not freed (another thread may still hold it) */
        pthread_detach(pthread_self());
        pthread_exit(NULL);
    }
    pthread_mutex_lock(&t->mu);
    t->deleted = 1;
    pthread_cond_broadcast(&t->cv);
    const int parked = t->parked;
    pthread_mutex_unlock(&t->mu);
    if (!parked)
        pthread_cancel(t->th);   /* task blocked elsewhere: forced stop, as vTaskDeleteWithCaps */
    pthread_join(t->th, NULL);
    pthread_mutex_destroy(&t->mu);
    pthread_cond_destroy(&t->cv);
    free(t);
}

void vTaskDeleteWithCaps(TaskHandle_t t) { vTaskDelete(t); }

UBaseType_t uxTaskPriorityGet(TaskHandle_t t)
{
    if (!t)
        t = cur_task;
    return t ? t->prio : 1;
}

void vTaskPrioritySet(TaskHandle_t t, UBaseType_t prio)
{
    if (!t)
        t = cur_task;
    if (t)
        t->prio = prio;
}

BaseType_t xPortGetCoreID(void) { return cur_task ? (cur_task->core < 0 ? 0 : cur_task->core) : 1; }

TickType_t xTaskGetTickCount(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (TickType_t)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}

/* ---------- semaphores */

enum { SEM_BINARY, SEM_MUTEX, SEM_RECURSIVE };

struct emu_sem {
    int kind;
    int count;           /* binary: 0/1; mutex: 1 = free */
    pthread_t owner;
    int depth;
    pthread_mutex_t mu;
    pthread_cond_t cv;
};

static SemaphoreHandle_t sem_new(int kind, int count)
{
    struct emu_sem *s = calloc(1, sizeof *s);
    if (!s)
        return NULL;
    s->kind = kind;
    s->count = count;
    pthread_mutex_init(&s->mu, NULL);
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    pthread_cond_init(&s->cv, &ca);
    pthread_condattr_destroy(&ca);
    return s;
}

SemaphoreHandle_t xSemaphoreCreateBinary(void) { return sem_new(SEM_BINARY, 0); }
SemaphoreHandle_t xSemaphoreCreateMutex(void) { return sem_new(SEM_MUTEX, 1); }
SemaphoreHandle_t xSemaphoreCreateRecursiveMutex(void) { return sem_new(SEM_RECURSIVE, 1); }

static BaseType_t take(struct emu_sem *s, TickType_t ticks)
{
    pthread_mutex_lock(&s->mu);
    if (s->kind == SEM_RECURSIVE && s->count == 0 && pthread_equal(s->owner, pthread_self())) {
        s->depth++;
        pthread_mutex_unlock(&s->mu);
        return pdTRUE;
    }
    struct timespec dl;
    if (ticks != portMAX_DELAY) {
        clock_gettime(CLOCK_MONOTONIC, &dl);
        dl.tv_sec += ticks / 1000;
        dl.tv_nsec += (long)(ticks % 1000) * 1000000L;
        if (dl.tv_nsec >= 1000000000L) {
            dl.tv_sec++;
            dl.tv_nsec -= 1000000000L;
        }
    }
    while (s->count == 0) {
        if (ticks == 0) {
            pthread_mutex_unlock(&s->mu);
            return pdFALSE;
        }
        if (ticks == portMAX_DELAY)
            pthread_cond_wait(&s->cv, &s->mu);
        else if (pthread_cond_timedwait(&s->cv, &s->mu, &dl) == ETIMEDOUT && s->count == 0) {
            pthread_mutex_unlock(&s->mu);
            return pdFALSE;
        }
    }
    s->count = 0;
    s->owner = pthread_self();
    s->depth = 1;
    pthread_mutex_unlock(&s->mu);
    return pdTRUE;
}

static BaseType_t give(struct emu_sem *s)
{
    pthread_mutex_lock(&s->mu);
    if (s->kind == SEM_RECURSIVE && s->count == 0 && --s->depth > 0) {
        pthread_mutex_unlock(&s->mu);
        return pdTRUE;
    }
    if (s->kind == SEM_BINARY && s->count == 1) {
        pthread_mutex_unlock(&s->mu);
        return pdFALSE;
    }
    s->count = 1;
    pthread_cond_signal(&s->cv);
    pthread_mutex_unlock(&s->mu);
    return pdTRUE;
}

BaseType_t xSemaphoreTake(SemaphoreHandle_t s, TickType_t ticks) { return take(s, ticks); }
BaseType_t xSemaphoreGive(SemaphoreHandle_t s) { return give(s); }
BaseType_t xSemaphoreTakeRecursive(SemaphoreHandle_t s, TickType_t ticks) { return take(s, ticks); }
BaseType_t xSemaphoreGiveRecursive(SemaphoreHandle_t s) { return give(s); }

void vSemaphoreDelete(SemaphoreHandle_t s)
{
    if (!s)
        return;
    pthread_mutex_destroy(&s->mu);
    pthread_cond_destroy(&s->cv);
    free(s);
}
