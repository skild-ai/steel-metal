// Offline adapter. Compile this and CMG's lab_pack.c together so both use the
// same ev_pack declaration. The output contract is Steel's table format.
#include "lab_pack.h"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CHAR_BIT == 8 && sizeof(int) == 4 && sizeof(float) == 4 && sizeof(double) == 8,
               "Steel tables require 32-bit integer and IEEE float words");
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53,
               "Steel tables require IEEE binary32 (tables) and binary64 (probe input)");
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "Steel tables use little-endian words");
_Static_assert(EVP_FR_BASE == 52 && EVP_FR_GAUSS == 48, "CMG frame records changed. Update the Steel adapter.");

static int write_table(const char *name, const void *values, size_t count) {
    FILE *file = fopen(name, "wb");
    if (!file) {
        perror(name);
        return 0;
    }
    int wrote_all = count == 0 || (values && fwrite(values, 4, count, file) == count);
    if (fclose(file) != 0 || !wrote_all) {
        fprintf(stderr, "Could not write %s\n", name);
        return 0;
    }
    return 1;
}

static int write_pack(const ev_pack *pack, int probe_count, int framed) {
    if (pack->P <= 0 || pack->L != probe_count || pack->N <= 0 || pack->m < 0 || pack->npairs <= 0
        || pack->framed != framed || pack->order < 0 || pack->order > 6
        || pack->FR != EVP_FR_BASE + EVP_FR_GAUSS * pack->order
        || pack->nqt != pack->nb + 6 * framed || pack->mode0 + pack->m != pack->nb) {
        fputs("CMG returned an incompatible material-map layout\n", stderr);
        return 0;
    }

    const size_t cubature = (size_t)pack->P;
    const size_t points = cubature + (size_t)pack->L;
    const size_t nodes = (size_t)pack->N;
    const size_t pairs = (size_t)pack->npairs;
    const size_t modes = (size_t)pack->m;
    const size_t frame_words = (size_t)pack->FR;
    const struct {
        const char *name;
        const void *values;
        size_t count;
    } tables[] = {
        {"positions.bin", pack->X, 3 * points},
        {"weights.bin", pack->cw, cubature},
        {"material.bin", pack->mat, 2 * cubature},
        {"density_at_points.bin", pack->rho, cubature},
        {"pair_offsets.bin", pack->pair0, points + 1},
        {"pair_nodes.bin", pack->pair_node, pairs},
        {"pair_weights.bin", pack->pair_w, 4 * pairs},
        {"pair_frames.bin", pack->pair_fr, pairs * frame_words},
        {"pair_modes.bin", pack->pair_EY, 12 * pairs * modes},
        {"node_parents.bin", pack->node_parent, nodes},
        {"node_clamped.bin", pack->node_clamped, nodes},
        {"node_coordinates.bin", pack->node_sk, 12 * nodes},
        {"node_attachments.bin", pack->node_A, 3 * nodes},
        {"node_attachment_frames.bin", pack->node_afr, nodes * frame_words},
        {"node_attachment_columns.bin", pack->node_acol, 9 * nodes},
        {"node_attachment_modes.bin", pack->node_EA, 3 * nodes * modes},
    };
    for (size_t index = 0; index < sizeof(tables) / sizeof(tables[0]); ++index) {
        if (!write_table(tables[index].name, tables[index].values, tables[index].count))
            return 0;
    }
    FILE *header = fopen("header.json", "w");
    if (!header) {
        perror("header.json");
        return 0;
    }
    int result = fprintf(header,
        "{\n"
        "  \"format\": \"steel_reduced_v1\",\n"
        "  \"cubature\": %d, \"listed\": %d, \"nodes\": %d,\n"
        "  \"internal\": %d, \"modes\": %d, \"mode_offset\": %d,\n"
        "  \"framed\": %d, \"dofs\": %d, \"order\": %d, \"frame_words\": %d, \"pairs\": %d\n}\n",
        pack->P, pack->L, pack->N, pack->nb, pack->m, pack->mode0, pack->framed, pack->nqt,
        pack->order, pack->FR, pack->npairs);
    if (fclose(header) != 0 || result < 0) {
        fputs("Could not write header.json\n", stderr);
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[3], "0") != 0 && strcmp(argv[3], "1") != 0)) {
        fputs("Usage: export_cmg_asset compiled-body probe-count framed [probe positions on stdin]\n", stderr);
        return EXIT_FAILURE;
    }
    char *end;
    errno = 0;
    const long probe_count = strtol(argv[2], &end, 10);
    if (errno != 0 || end == argv[2] || *end != '\0' || probe_count < 0 || probe_count > 1000000) {
        fputs("Invalid probe count\n", stderr);
        return EXIT_FAILURE;
    }
    const size_t value_count = 3 * (size_t)probe_count;
    double *positions = value_count ? malloc(value_count * sizeof(double)) : NULL;
    if (value_count && (!positions || fread(positions, sizeof(double), value_count, stdin) != value_count)) {
        fputs("Could not read probe positions\n", stderr);
        free(positions);
        return EXIT_FAILURE;
    }
    for (size_t value = 0; value < value_count; ++value) {
        if (!isfinite(positions[value])) {
            fputs("Probe positions must be finite\n", stderr);
            free(positions);
            return EXIT_FAILURE;
        }
    }

    char error[1024] = {0};
    const int framed = argv[3][0] == '1';
    ev_pack *pack = ev_pack_build(argv[1], positions, NULL, (int)probe_count, framed, error, sizeof(error));
    free(positions);
    if (!pack) {
        fprintf(stderr, "Could not prepare CMG asset: %s\n", error);
        return EXIT_FAILURE;
    }
    const int written = write_pack(pack, (int)probe_count, framed);
    ev_pack_free(pack);
    return written ? EXIT_SUCCESS : EXIT_FAILURE;
}
