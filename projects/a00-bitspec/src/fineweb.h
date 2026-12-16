#ifndef BI_GPT_FINEWEB_H
#define BI_GPT_FINEWEB_H
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

/* A04 experiments receive the main repository's data root in LOOP_DATA. */
static inline FILE *open_dev100(void) {
    const char *root = getenv("LOOP_DATA");
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/processed/fineweb/dev100.bin", root ? root : "data");
    if (n < 0 || (size_t)n >= sizeof path) {
        errno = ENAMETOOLONG;
        return NULL;
    }
    return fopen(path, "rb");
}
#endif
