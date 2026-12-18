/* Bench build only: the engine's networks replaced by the int8 networks (hw8_bench.c). Each function returns 0 when
 * the replacement is off (the engine then runs its own network). */
#ifndef HW8_BENCH_H
#define HW8_BENCH_H
#include <stddef.h>
#include <stdint.h>
int hw8_bench_detector_maps(const uint8_t *img, int height, int width, float *out);
/* the same, the rows of the picture asked from rows(ctx, pass, y, n, dst) (the type of hw8_rows_fn) */
int hw8_bench_detector_maps_rows(int (*rows)(void *, int, int, int, uint8_t *), void *ctx, int height, int width,
                                 float *out);
/* the student's height map (map `channel` of n values) times HW8_HEIGHT_MUL; 0 when off */
int hw8_bench_height_mul(float *maps, int channel, size_t n);
/* bytes of work of the int8 detector (or student) for this input; 0 when off */
size_t hw8_bench_detector_work(int height, int width);
int hw8_bench_reader_logits(const uint8_t *img, int width, float *out);   /* returns the frames */
/* work of the int8 reader on a strip of `width` columns (0 without an int8 blob) */
size_t hw8_bench_reader_work(int width);
#endif
