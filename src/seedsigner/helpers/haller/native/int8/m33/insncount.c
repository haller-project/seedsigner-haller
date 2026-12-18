/*
 * QEMU TCG plugin (QEMU 8.2): executions of every guest instruction, by address, and a model of the RP2350's flash
 * cache on the data reads in the flash window. Written at exit to the file `out`:
 *   one line per instruction:  I <address hex> <executions> <disassembly>
 *   cache:                     C <reads in flash> <line misses> <line bytes> <cache bytes> <ways>
 * Arguments: out=FILE, flash=BASE:SIZE (hex, default 10000000:400000), line=8, size=16384, ways=2.
 * Build: cc -O2 -shared -fPIC -I<dir of qemu-plugin.h> $(pkg-config --cflags glib-2.0) -o insncount.so insncount.c
 * Single vCPU (Cortex-M): counters updated inline, cache model in the memory callback.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

typedef struct {
    uint64_t pc, count;
    char *dis;
} insn_t;

#define TABLE (1u << 21)
static insn_t *table;
static const char *out_path = "insn.txt";
static uint64_t flash_base = 0x10000000, flash_size = 0x400000;
static unsigned line = 8, cache_bytes = 16384, ways = 2;
static uint64_t *tags;     /* sets x ways, LRU order (way 0 most recent) */
static unsigned sets;
static uint64_t reads, misses;

static insn_t *slot(uint64_t pc)
{
    uint64_t h = (pc * 0x9E3779B97F4A7C15ull) >> 43;
    for (;;) {
        insn_t *e = &table[h & (TABLE - 1)];
        if (!e->dis || e->pc == pc)
            return e;
        h++;
    }
}

static void mem_cb(unsigned int vcpu, qemu_plugin_meminfo_t info, uint64_t vaddr, void *udata)
{
    (void)vcpu, (void)udata;
    if (qemu_plugin_mem_is_store(info) || vaddr - flash_base >= flash_size)
        return;
    const unsigned bytes = 1u << qemu_plugin_mem_size_shift(info);
    for (uint64_t a = vaddr / line; a <= (vaddr + bytes - 1) / line; a++) {
        reads++;
        uint64_t *set = tags + (a % sets) * ways;
        unsigned w = 0;
        while (w < ways && set[w] != a + 1)
            w++;
        if (w == ways) {
            misses++;
            w = ways - 1;
        }
        memmove(set + 1, set, sizeof *set * w);
        set[0] = a + 1;
    }
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    (void)id;
    const size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        insn_t *e = slot(qemu_plugin_insn_vaddr(insn));
        if (!e->dis) {
            e->pc = qemu_plugin_insn_vaddr(insn);
            e->dis = qemu_plugin_insn_disas(insn);
        }
        qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, &e->count, 1);
        qemu_plugin_register_vcpu_mem_cb(insn, mem_cb, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_R, NULL);
    }
}

static void at_exit(qemu_plugin_id_t id, void *p)
{
    (void)id, (void)p;
    FILE *f = fopen(out_path, "w");
    if (!f)
        return;
    for (unsigned i = 0; i < TABLE; i++)
        if (table[i].dis)
            fprintf(f, "I %" PRIx64 " %" PRIu64 " %s\n", table[i].pc, table[i].count, table[i].dis);
    fprintf(f, "C %" PRIu64 " %" PRIu64 " %u %u %u\n", reads, misses, line, cache_bytes, ways);
    fclose(f);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    (void)info;
    for (int i = 0; i < argc; i++) {
        if (!strncmp(argv[i], "out=", 4))
            out_path = strdup(argv[i] + 4);
        else if (!strncmp(argv[i], "flash=", 6))
            sscanf(argv[i] + 6, "%" SCNx64 ":%" SCNx64, &flash_base, &flash_size);
        else if (!strncmp(argv[i], "line=", 5))
            line = (unsigned)atoi(argv[i] + 5);
        else if (!strncmp(argv[i], "size=", 5))
            cache_bytes = (unsigned)atoi(argv[i] + 5);
        else if (!strncmp(argv[i], "ways=", 5))
            ways = (unsigned)atoi(argv[i] + 5);
    }
    sets = cache_bytes / line / ways;
    table = calloc(TABLE, sizeof *table);
    tags = calloc((size_t)sets * ways, sizeof *tags);
    if (!table || !tags || !sets)
        return 1;
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
