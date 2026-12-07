/*
 * Standalone Linux/glibc tests. Memory streams avoid any temporary data files.
 * From the repository root:
 *   cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 tests/test_range_coder.c -o /tmp/test_range_coder
 *   /tmp/test_range_coder
 */
#define _GNU_SOURCE
#include "../bench/range_coder.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #test); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

typedef struct {
    unsigned p1;
    int bit;
} symbol;

static uint32_t rng_state = UINT32_C(0x7194ed3b);

static uint32_t random_word(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return rng_state = x;
}

static char *encode(const symbol *symbols, size_t n, size_t *size)
{
    rc_encoder enc;
    char *data = NULL;
    FILE *out = open_memstream(&data, size);
    size_t i;

    CHECK(out != NULL);
    CHECK(rc_encoder_init(&enc, out) == RC_OK);
    for (i = 0; i < n; ++i)
        CHECK(rc_encode_bit(&enc, symbols[i].p1, symbols[i].bit) == RC_OK);
    CHECK(rc_encoder_finish(&enc) == RC_OK);
    CHECK(*size >= 5);
    CHECK(rc_encoder_finish(&enc) == RC_BAD_STATE);
    CHECK(rc_encode_bit(&enc, 2048, 0) == RC_BAD_STATE);
    CHECK(fclose(out) == 0);
    return data;
}

static void decode_frame(FILE *in, const symbol *symbols, size_t n)
{
    rc_decoder dec;
    size_t i;

    CHECK(rc_decoder_init(&dec, in) == RC_OK);
    for (i = 0; i < n; ++i) {
        int bit = -1;
        CHECK(rc_decode_bit(&dec, symbols[i].p1, &bit) == RC_OK);
        CHECK(bit == symbols[i].bit);
    }
    CHECK(rc_decoder_finish(&dec) == RC_OK);
    CHECK(!feof(in));  /* Finishing reads no extra bytes. */
    CHECK(rc_decoder_finish(&dec) == RC_BAD_STATE);
    {
        int bit = -1;
        CHECK(rc_decode_bit(&dec, 2048, &bit) == RC_BAD_STATE);
        CHECK(bit == -1);
    }
}

static size_t round_trip(const symbol *symbols, size_t n)
{
    size_t size;
    char *data = encode(symbols, n, &size);
    FILE *in = fmemopen(data, size, "rb");

    CHECK(in != NULL);
    decode_frame(in, symbols, n);
    CHECK(fgetc(in) == EOF);
    CHECK(feof(in) && !ferror(in));
    CHECK(fclose(in) == 0);
    free(data);
    return size;
}

static void test_known_vector(void)
{
    static const unsigned char expected[] = {0x00, 0x7f, 0xff, 0xf8, 0x00};
    static const symbol one = {2048, 1};
    size_t size;
    char *data = encode(&one, 1, &size);

    /* The final interval starts at (UINT32_MAX >> 12) * 2048. */
    CHECK(size == sizeof expected);
    CHECK(memcmp(data, expected, size) == 0);
    free(data);
}

static void test_round_trips(void)
{
    symbol symbols[8192];
    size_t n, i, bits;
    unsigned p1;

    CHECK(round_trip(NULL, 0) == 5);
    for (p1 = 1; p1 < RC_P1_SCALE; ++p1) {
        symbols[0] = (symbol){p1, 0};
        round_trip(symbols, 1); /* Exercise every p1 for both bit values. */
        symbols[0].bit = 1;
        round_trip(symbols, 1);
    }

    /* Symmetric endpoint cases: likely, unlikely, and changing endpoints. */
    n = sizeof symbols / sizeof symbols[0];
    for (p1 = 1; p1 < RC_P1_SCALE; p1 += RC_P1_SCALE - 2) {
        int likely = p1 > RC_P1_SCALE / 2;
        for (i = 0; i < n; ++i)
            symbols[i] = (symbol){p1, likely};
        CHECK(round_trip(symbols, n) < 16);
        for (i = 0; i < n; ++i)
            symbols[i].bit = !likely;
        CHECK(round_trip(symbols, n) > n);
    }
    for (i = 0; i < n; ++i)
        symbols[i] = (symbol){i % 2 ? 4095u : 1u, (int)((i / 2) % 2)};
    round_trip(symbols, n);

    for (bits = 0; bits < 100; ++bits) {
        n = random_word() % (sizeof symbols / sizeof symbols[0]);
        for (i = 0; i < n; ++i) {
            p1 = 1 + random_word() % (RC_P1_SCALE - 1);
            symbols[i] = (symbol){p1, (int)(random_word() & 1u)};
        }
        round_trip(symbols, n);
    }
}

static void test_frames(void)
{
    /* Two externally framed payloads and a suffix; decoder finish must not
       consume anything beyond each coded payload. */
    static const symbol first[] = {{2048, 1}, {4095, 0}, {1, 1}};
    rc_encoder enc;
    char *data = NULL;
    size_t size, i;
    FILE *out = open_memstream(&data, &size);
    FILE *in;

    CHECK(out != NULL);
    CHECK(rc_encoder_init(&enc, out) == RC_OK);
    for (i = 0; i < sizeof first / sizeof first[0]; ++i)
        CHECK(rc_encode_bit(&enc, first[i].p1, first[i].bit) == RC_OK);
    CHECK(rc_encoder_finish(&enc) == RC_OK);
    CHECK(rc_encoder_init(&enc, out) == RC_OK);
    CHECK(rc_encoder_finish(&enc) == RC_OK);
    CHECK(fputc(0xab, out) == 0xab);
    CHECK(fclose(out) == 0);

    in = fmemopen(data, size, "rb");
    CHECK(in != NULL);
    decode_frame(in, first, sizeof first / sizeof first[0]);
    decode_frame(in, NULL, 0);
    CHECK(fgetc(in) == 0xab);
    CHECK(fgetc(in) == EOF && !ferror(in));
    CHECK(fclose(in) == 0);
    free(data);
}

static void test_truncation(void)
{
    symbol symbols[200];
    char *data;
    size_t size, cut, i;

    for (i = 0; i < sizeof symbols / sizeof symbols[0]; ++i)
        symbols[i] = (symbol){i % 2 ? 1u : 4095u, (int)(i % 2)};
    data = encode(symbols, sizeof symbols / sizeof symbols[0], &size);
    CHECK(size > 5);
    for (cut = 0; cut < size; ++cut) {
        rc_decoder dec;
        rc_status status;
        FILE *in = fmemopen(data, cut, "rb");
        int bit = -1;

        CHECK(in != NULL);
        status = rc_decoder_init(&dec, in);
        for (i = 0; status == RC_OK && i < sizeof symbols / sizeof symbols[0]; ++i) {
            bit = -1;
            status = rc_decode_bit(&dec, symbols[i].p1, &bit);
            CHECK(bit == (status == RC_OK ? symbols[i].bit : -1));
        }
        CHECK(status == RC_EOF);
        CHECK(rc_decode_bit(&dec, 2048, &bit) == RC_EOF);
        CHECK(rc_decoder_finish(&dec) == RC_EOF);
        CHECK(feof(in) && !ferror(in));
        CHECK(fclose(in) == 0);
    }
    free(data);
}

static void test_invalid(void)
{
    unsigned i;
    char buffer[32] = {0};
    FILE *out = fmemopen(buffer, sizeof buffer, "wb");
    FILE *in;
    rc_encoder enc;
    rc_decoder dec;
    int bit = -1;
    const unsigned invalid_prob[] = {0, RC_P1_SCALE, UINT_MAX};

    CHECK(out != NULL);
    CHECK(rc_encoder_init(&enc, NULL) == RC_INVALID_ARGUMENT);
    CHECK(rc_encoder_init(&enc, out) == RC_OK);
    CHECK(rc_encode_bit(&enc, 2048, 2) == RC_INVALID_ARGUMENT);
    CHECK(rc_encoder_finish(&enc) == RC_INVALID_ARGUMENT);
    for (i = 0; i < sizeof invalid_prob / sizeof invalid_prob[0]; ++i) {
        CHECK(rc_encoder_init(&enc, out) == RC_OK);
        CHECK(rc_encode_bit(&enc, invalid_prob[i], 1) == RC_INVALID_ARGUMENT);
    }
    CHECK(fclose(out) == 0);

    CHECK(rc_decoder_init(&dec, NULL) == RC_INVALID_ARGUMENT);
    in = fmemopen(buffer, 5, "rb");
    CHECK(in != NULL);
    CHECK(rc_decoder_init(&dec, in) == RC_OK);
    CHECK(rc_decode_bit(&dec, 2048, NULL) == RC_INVALID_ARGUMENT);
    for (i = 0; i < sizeof invalid_prob / sizeof invalid_prob[0]; ++i) {
        rewind(in);
        CHECK(rc_decoder_init(&dec, in) == RC_OK);
        CHECK(rc_decode_bit(&dec, invalid_prob[i], &bit) == RC_INVALID_ARGUMENT);
        CHECK(bit == -1);
        CHECK(rc_decoder_finish(&dec) == RC_INVALID_ARGUMENT);
    }
    rewind(in);
    buffer[0] = 1;
    CHECK(rc_decoder_init(&dec, in) == RC_INVALID_DATA);
    rewind(in);
    buffer[0] = 0;
    memset(buffer + 1, 255, 4);
    CHECK(rc_decoder_init(&dec, in) == RC_INVALID_DATA);
    rewind(in);
    memset(buffer + 1, 0, 3);
    buffer[4] = 1;
    CHECK(rc_decoder_init(&dec, in) == RC_OK);
    CHECK(rc_decoder_finish(&dec) == RC_INVALID_DATA);
    CHECK(fclose(in) == 0);
}

static ssize_t fail_read(void *cookie, char *buf, size_t size)
{
    (void)cookie;
    (void)buf;
    (void)size;
    errno = EIO;
    return -1;
}

static ssize_t fail_write(void *cookie, const char *buf, size_t size)
{
    (void)cookie;
    (void)buf;
    (void)size;
    errno = EIO;
    return 0;
}

static void test_io_errors(void)
{
    rc_encoder enc;
    rc_decoder dec;
    int bit = -1;
    static const cookie_io_functions_t ops = {.read = fail_read, .write = fail_write};
    FILE *in = fopencookie(NULL, "rb", ops);
    FILE *out = fopencookie(NULL, "wb", ops);

    CHECK(in != NULL && out != NULL);
    CHECK(rc_decoder_init(&dec, in) == RC_IO_ERROR);
    CHECK(ferror(in));
    CHECK(rc_decode_bit(&dec, 2048, &bit) == RC_IO_ERROR);
    CHECK(bit == -1);
    CHECK(fclose(in) == 0);

    CHECK(rc_encoder_init(&enc, out) == RC_OK);
    CHECK(rc_encoder_finish(&enc) == RC_IO_ERROR); /* Buffered flush fails. */
    CHECK(ferror(out));
    CHECK(rc_encode_bit(&enc, 2048, 1) == RC_IO_ERROR);
    (void)fclose(out);

    out = fopencookie(NULL, "wb", ops);
    CHECK(out != NULL);
    CHECK(setvbuf(out, NULL, _IONBF, 0) == 0);
    CHECK(rc_encoder_init(&enc, out) == RC_OK);
    CHECK(rc_encode_bit(&enc, 4095, 0) == RC_IO_ERROR); /* Immediate write fails. */
    CHECK(rc_encoder_finish(&enc) == RC_IO_ERROR);
    (void)fclose(out);
}

int main(void)
{
    test_known_vector();
    test_round_trips();
    test_frames();
    test_truncation();
    test_invalid();
    test_io_errors();
    puts("range coder tests passed");
    return EXIT_SUCCESS;
}
