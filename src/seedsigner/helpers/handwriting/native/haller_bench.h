/*
 * haller_bench.h: what the benches and the Python module of the package use beside haller.h
 *: the model from the networks loaded by the caller, the settings of a context.
 */
#ifndef HALLER_BENCH_H
#define HALLER_BENCH_H
#include "haller.h"
#include "hw_read.h"

/* the model of the reader, the decoder and the detector loaded by the caller (engine: pointers kept, not copied) */
int haller_bench_model(haller_model **model, const hw_engine *engine, void *memory, size_t memory_size);

/* the settings of a context (the settings of the package after haller_init), for the benches to change */
hw_settings *haller_bench_settings(haller_ctx *ctx);

#endif
