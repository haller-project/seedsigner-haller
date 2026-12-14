/*
 * The weights blob of the ESP32-P4: the blob of the engine plus the entry "pie.packs", the reordered copies
 * of the weights that the vector path of the board (PIE) otherwise writes into the memory of the model at each reading
 * (hw_network_pack, then hw_detector_pack, each at a multiple of 16 bytes). The engine of the board reads them in place
 * (HW_PIE_PACKS, hw_network_pack_attach): the memory of the model shrinks from 1.72 MB to the storage of the model.
 * The plain weights of the layers these copies cover are no longer read on the board: their entries are kept, with
 * their lengths, but point to the start of "pie.packs" (the blob stays 1.7 MB instead of 3.4 MB). Every other entry
 * is copied as it is, in the same order.
 *
 * Built on the host with the engine of the fork whose PIE instructions are emulated in C
 * (pie_x86.py): the copies are written by the same code as on the board.
 *     pie_blob HALLER.bin OUT.bin
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "haller.h"
#include "haller_internal.h"

#define ALIGN16(n) (((n) + 15) & ~(size_t)15)

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *data = aligned_alloc(16, ALIGN16((size_t)n));
    if (data && fread(data, 1, (size_t)n, f) != (size_t)n) {
        free(data);
        data = NULL;
    }
    fclose(f);
    *size = (size_t)n;
    return data;
}

typedef struct {
    char name[40];
    uint32_t at, len;
} row;

int main(int argc, char **argv)
{
    if (argc != 3)
        return fprintf(stderr, "pie_blob HALLER.bin OUT.bin\n"), 2;
    size_t size;
    uint8_t *blob = read_file(argv[1], &size);
    if (!blob || size < 8 || memcmp(blob, "HWB1", 4))
        return fprintf(stderr, "unreadable blob: %s\n", argv[1]), 1;
    uint32_t count;
    memcpy(&count, blob + 4, 4);
    if ((size_t)count > (size - 8) / 48)
        return fprintf(stderr, "invalid blob\n"), 1;

    /* the model opened as on the board: its memory holds the storage, then the two copies */
    const size_t need = haller_model_memory_size(blob, size);
    uint8_t *memory = need ? aligned_alloc(16, ALIGN16(need)) : NULL;
    if (!memory)
        return fprintf(stderr, "model unreadable\n"), 1;
    memset(memory, 0, ALIGN16(need));
    haller_model *model;
    if (haller_model_open(&model, blob, size, memory, need))
        return fprintf(stderr, "model: cannot open\n"), 1;
    const hw_network *reader = model->engine.net;
    const hw_detector *detector = model->engine.detector;
    const size_t reader_pack = hw_network_pack_size(reader), detector_pack = hw_detector_pack_size(detector);
    const size_t packs_size = ALIGN16(reader_pack) + ALIGN16(detector_pack);
    if (!reader_pack || !detector_pack || packs_size > need)
        return fprintf(stderr, "no reordered copies: engine without the PIE path?\n"), 1;
    const uint8_t *packs = memory + need - packs_size;
    if ((const uint8_t *)reader->wp[1] < packs || (const uint8_t *)detector->wp[1] != packs + ALIGN16(reader_pack))
        return fprintf(stderr, "unexpected layout of the copies\n"), 1;

    /* the entries whose weights the copies replace */
    static const char *const rl[6] = {"b1", "b2", "b3", "b4", "t1", "t2"};
    static const char *const dl[HW_DETECTOR_LAYERS] = {"e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8",
                                                       "d4", "d3", "d2", "d1"};
    char covered[24][40];
    int n_covered = 0;
    for (int i = 0; i < 6; i++)
        if (reader->wp[i])
            snprintf(covered[n_covered++], 40, "R.%s.weight", rl[i]);
    for (int i = 0; i < HW_DETECTOR_LAYERS; i++)
        if (detector->wp[i])
            snprintf(covered[n_covered++], 40, "D.%s.weight", dl[i]);
    snprintf(covered[n_covered++], 40, "D.head.weight");

    row *rows = calloc((size_t)count + 1, sizeof *rows);
    uint8_t *out = calloc(1, size + packs_size + 16 * ((size_t)count + 2) + 48);
    if (!rows || !out)
        return fprintf(stderr, "out of memory\n"), 1;
    size_t at = ALIGN16(8 + 48 * ((size_t)count + 1)), aliased = 0;
    int found = 0;
    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *e = blob + 8 + 48 * (size_t)i;
        memcpy(rows[i].name, e, 40);
        uint32_t from;
        memcpy(&from, e + 40, 4);
        memcpy(&rows[i].len, e + 44, 4);
        char name[41];
        memcpy(name, e, 40);
        name[40] = 0;
        if (!strcmp(name, "pie.packs"))
            return fprintf(stderr, "the blob already holds pie.packs\n"), 1;
        int is_covered = 0;
        for (int k = 0; k < n_covered; k++)
            is_covered |= !strcmp(name, covered[k]);
        if (is_covered) {
            if (rows[i].len > packs_size)
                return fprintf(stderr, "%s longer than the copies\n", name), 1;
            rows[i].at = UINT32_MAX;   /* set below: the start of pie.packs */
            aliased += rows[i].len;
            found++;
            continue;
        }
        if ((size_t)from > size || (size_t)rows[i].len > size - from)
            return fprintf(stderr, "entry outside the blob: %s\n", name), 1;
        memcpy(out + at, blob + from, rows[i].len);
        rows[i].at = (uint32_t)at;
        at = ALIGN16(at + rows[i].len);
    }
    if (found != n_covered)
        return fprintf(stderr, "covered entries found: %d of %d\n", found, n_covered), 1;
    const size_t packs_at = at;
    memcpy(out + packs_at, packs, packs_size);
    at = packs_at + packs_size;
    strcpy(rows[count].name, "pie.packs");
    rows[count].at = (uint32_t)packs_at;
    rows[count].len = (uint32_t)packs_size;
    for (uint32_t i = 0; i < count; i++)
        if (rows[i].at == UINT32_MAX)
            rows[i].at = (uint32_t)packs_at;

    memcpy(out, "HWB1", 4);
    const uint32_t count2 = count + 1;
    memcpy(out + 4, &count2, 4);
    for (uint32_t i = 0; i < count2; i++) {
        uint8_t *e = out + 8 + 48 * (size_t)i;
        memcpy(e, rows[i].name, 40);
        memcpy(e + 40, &rows[i].at, 4);
        memcpy(e + 44, &rows[i].len, 4);
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f || fwrite(out, 1, at, f) != at || fclose(f))
        return fprintf(stderr, "cannot write: %s\n", argv[2]), 1;
    printf("%s: %zu bytes (blob %zu, copies %zu: reader %zu, detector %zu; %d entries covered, %zu bytes)\n",
           argv[2], at, size, packs_size, reader_pack, detector_pack, n_covered, aliased);
    return 0;
}
