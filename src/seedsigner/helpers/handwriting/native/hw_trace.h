/* Measurement of the memory of a reading (HW_MEM_TRACE, tests only): hw_trace.c */
#ifndef HW_TRACE_H
#define HW_TRACE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
void hw_trace_ranges(const void *search, size_t search_size, const void *scratch, size_t scratch_size);
void hw_trace_reset(void);
void hw_trace_stage(const char *name);
void hw_trace_take(const void *p, size_t bytes, const char *file, int line);
void hw_trace_report(FILE *out, int top);
#endif
