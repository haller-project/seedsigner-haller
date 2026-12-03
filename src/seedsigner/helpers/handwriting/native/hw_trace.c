/*
 * Measurement of the memory of a reading (build option HW_MEM_TRACE, tests only): every
 * request to an arena is reported by hw_take with its place in the code. The requests that fall in the objects of
 * the photo are summed by place; the most used of the objects of the photo and of the work memory is kept, with the
 * sums by place at that moment. Nothing of a reading depends on it.
 */
#ifdef HW_MEM_TRACE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hw_trace.h"

#define PLACES 512

typedef struct {
    const char *file;
    int line;
    size_t bytes, count, at_peak;
} place;

static place places[PLACES];
static int nplaces;
static const uint8_t *search_lo, *scratch_lo;
static size_t search_n, scratch_n, search_peak, scratch_peak;
static const char *stage = "";
static char peak_stage[32];

void hw_trace_ranges(const void *search, size_t search_size, const void *scratch, size_t scratch_size)
{
    search_lo = search, search_n = search_size, scratch_lo = scratch, scratch_n = scratch_size;
}

void hw_trace_reset(void)
{
    nplaces = 0;
    search_peak = scratch_peak = 0;
    peak_stage[0] = 0;
    stage = "";
}

void hw_trace_stage(const char *name) { stage = name; }

static const char *site_file;
static int site_line;

void hw_trace_site(const char *file, int line) { site_file = file, site_line = line; }

void hw_trace_take(const void *p_, size_t bytes, const char *file, int line)
{
    const uint8_t *p = p_;
    if (!p)
        return;
    bytes = (bytes + 7) & ~(size_t)7;
    if (scratch_lo && p >= scratch_lo && p < scratch_lo + scratch_n) {
        if ((size_t)(p - scratch_lo) + bytes > scratch_peak)
            scratch_peak = (size_t)(p - scratch_lo) + bytes;
        return;
    }
    if (site_file) {   /* the pixels of a crop: counted at its caller */
        char *at = strstr(file, "hw_search.c");
        if (at && line > 840 && line < 870)
            file = site_file, line = site_line;
        site_file = NULL;
    }
    if (!search_lo || p < search_lo || p >= search_lo + search_n)
        return;
    int i = 0;
    while (i < nplaces && (places[i].line != line || strcmp(places[i].file, file)))
        i++;
    if (i == nplaces) {
        if (nplaces == PLACES)
            return;
        memset(&places[nplaces], 0, sizeof places[0]);
        places[nplaces].file = file, places[nplaces].line = line;
        nplaces++;
    }
    if (getenv("HW_TRACE_ALL"))
        fprintf(stderr, "take %s:%d off %zu bytes %zu\n", file, line, (size_t)(p - search_lo), bytes);
    places[i].bytes += bytes;
    places[i].count++;
    const size_t used = (size_t)(p - search_lo) + bytes;
    if (used > search_peak) {
        search_peak = used;
        for (int k = 0; k < nplaces; k++)
            places[k].at_peak = places[k].bytes;
        snprintf(peak_stage, sizeof peak_stage, "%s", stage);
    }
}

static int by_bytes(const void *a, const void *b)
{
    const place *x = a, *y = b;
    return x->at_peak < y->at_peak ? 1 : x->at_peak > y->at_peak ? -1 : 0;
}

void hw_trace_report(FILE *out, int top)
{
    qsort(places, (size_t)nplaces, sizeof places[0], by_bytes);
    fprintf(out, "\"search_peak\": %zu, \"scratch_peak\": %zu, \"peak_stage\": \"%s\", \"places\": [", search_peak,
            scratch_peak, peak_stage);
    for (int i = 0; i < nplaces && i < top; i++) {
        const char *f = strrchr(places[i].file, '/');
        fprintf(out, "%s[\"%s:%d\", %zu, %zu, %zu]", i ? ", " : "", f ? f + 1 : places[i].file, places[i].line,
                places[i].at_peak, places[i].bytes, places[i].count);
    }
    fprintf(out, "]");
}
#endif
