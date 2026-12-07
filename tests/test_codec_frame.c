/* Standalone Linux/glibc tests, using only memory streams.
 * cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 tests/test_codec_frame.c -o /tmp/test_codec_frame
 */
#define _GNU_SOURCE
#include "../bench/codec_frame.h"

#include <errno.h>
#include <stdlib.h>

#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #test); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static const biq_header sample = {
    .size = UINT32_C(0x89abcdef),
    .k = UINT16_C(0x1234),
    .tb = 22,
    .lr_shift = 14,
    .state = 2,
    .flags = BIQ_FLAG_WORD | BIQ_FLAG_INDIRECT | BIQ_FLAG_NO_APM
};

static const unsigned char header_bytes[] = {
    0x42, 0x47, 0x51, 0x31, 0xef, 0xcd, 0xab, 0x89,
    0x34, 0x12, 0x16, 0x0e, 0x02, 0x15, 0x00, 0x00
};

static void check_header(const biq_header *actual, const biq_header *expected)
{
    CHECK(actual->size == expected->size);
    CHECK(actual->k == expected->k);
    CHECK(actual->tb == expected->tb);
    CHECK(actual->lr_shift == expected->lr_shift);
    CHECK(actual->state == expected->state);
    CHECK(actual->flags == expected->flags);
}

static void test_layout(void)
{
    static const unsigned char trailer[] = {0x26, 0x39, 0xf4, 0xcb};
    char *data = NULL;
    size_t size;
    biq_header header;
    uint32_t crc;
    FILE *out = open_memstream(&data, &size);
    FILE *in;

    CHECK(out != NULL);
    CHECK(biq_header_write(out, &sample) == 0);
    CHECK(biq_write_u32(out, UINT32_C(0xcbf43926)) == 0);
    CHECK(fputc(0xa7, out) == 0xa7);
    CHECK(fclose(out) == 0);
    CHECK(size == 16 + sizeof trailer + 1);
    CHECK(memcmp(data, header_bytes, sizeof header_bytes) == 0);
    CHECK(memcmp(data + sizeof header_bytes, trailer, sizeof trailer) == 0);

    in = fmemopen(data, size, "rb");
    CHECK(in != NULL);
    CHECK(biq_header_read(in, &header) == 0);
    check_header(&header, &sample);
    CHECK(biq_read_u32(in, &crc) == 0);
    CHECK(crc == UINT32_C(0xcbf43926));
    CHECK(fgetc(in) == 0xa7);
    CHECK(fgetc(in) == EOF && feof(in) && !ferror(in));
    CHECK(fclose(in) == 0);
    free(data);
}

static void test_bad_headers(void)
{
    unsigned char bytes[sizeof header_bytes];
    static const struct { size_t index; unsigned char flip; } changes[] = {
        {0, 0x01}, {1, 0x01}, {2, 0x01}, {3, 0x01},
        {14, 0x01}, {15, 0x01}
    };
    static const biq_header initial = {1, 2, 3, 4, 5, 6};
    size_t i;
    biq_header header = initial;
    FILE *stream;

    memcpy(bytes, header_bytes, sizeof bytes);
    for (i = 0; i < sizeof bytes; ++i) {
        stream = fmemopen(bytes, i, "rb");
        CHECK(stream != NULL);
        CHECK(biq_header_read(stream, &header) == -1);
        CHECK(feof(stream) && !ferror(stream));
        check_header(&header, &initial);
        CHECK(fclose(stream) == 0);
    }
    for (i = 0; i < sizeof changes / sizeof changes[0]; ++i) {
        bytes[changes[i].index] ^= changes[i].flip;
        stream = fmemopen(bytes, sizeof bytes, "rb");
        CHECK(stream != NULL);
        CHECK(biq_header_read(stream, &header) == -1);
        check_header(&header, &initial);
        CHECK(fclose(stream) == 0);
        bytes[changes[i].index] ^= changes[i].flip;
    }
    stream = fmemopen(bytes, sizeof bytes, "wb");
    CHECK(stream != NULL);
    header.flags = BIQ_FLAG_LONG_MATCH | BIQ_FLAG_CREDIT_APM;
    CHECK(biq_header_write(stream, &header) == 0);
    CHECK(ftell(stream) == BIQ_HEADER_SIZE);
    CHECK(fflush(stream) == 0);
    CHECK(bytes[13] == 0xc0);
    CHECK(fclose(stream) == 0);
}

static void test_short_trailer(void)
{
    unsigned char bytes[4] = {0xff, 0xff, 0xff, 0xff};
    uint32_t value = 1;
    size_t i;
    FILE *in;

    for (i = 0; i < sizeof bytes; ++i) {
        in = fmemopen(bytes, i, "rb");
        CHECK(in != NULL);
        CHECK(biq_read_u32(in, &value) == -1);
        CHECK(value == 1 && feof(in) && !ferror(in));
        CHECK(fclose(in) == 0);
    }
    in = fmemopen(bytes, sizeof bytes, "rb");
    CHECK(in != NULL);
    CHECK(biq_read_u32(in, &value) == 0 && value == UINT32_MAX);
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

static ssize_t partial_write(void *cookie, const char *buf, size_t size)
{
    (void)cookie;
    (void)buf;
    errno = EIO;
    return (ssize_t)(size / 2);
}

static void test_stream_errors(void)
{
    static const cookie_io_functions_t ops = {
        .read = fail_read, .write = partial_write
    };
    FILE *in = fopencookie(NULL, "rb", ops);
    FILE *out = fopencookie(NULL, "wb", ops);
    biq_header header = sample;
    uint32_t value = 1;

    CHECK(in != NULL && out != NULL);
    CHECK(biq_header_read(in, &header) == -1);
    check_header(&header, &sample);
    CHECK(ferror(in));
    clearerr(in);
    CHECK(biq_read_u32(in, &value) == -1 && value == 1 && ferror(in));
    CHECK(fclose(in) == 0);

    CHECK(setvbuf(out, NULL, _IONBF, 0) == 0);
    CHECK(biq_header_write(out, &sample) == -1 && ferror(out));
    clearerr(out);
    CHECK(biq_write_u32(out, 0) == -1 && ferror(out));
    CHECK(fclose(out) == 0);
}

static void test_crc(void)
{
    static const unsigned char digits[] = {0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39};
    uint32_t crc = UINT32_MAX;
    unsigned i;

    biq_crc_init();
    CHECK((crc ^ UINT32_MAX) == 0);
    for (i = 0; i < sizeof digits; ++i)
        crc = biq_crc_byte(crc, digits[i]);
    CHECK((crc ^ UINT32_MAX) == UINT32_C(0xcbf43926));

    crc = UINT32_MAX;
    for (i = 0; i < 256; ++i)
        crc = biq_crc_byte(crc, (unsigned char)i);
    CHECK((crc ^ UINT32_MAX) == UINT32_C(0x29058c73));
}

int main(void)
{
    test_layout();
    test_bad_headers();
    test_short_trailer();
    test_stream_errors();
    test_crc();
    puts("codec frame tests passed");
    return EXIT_SUCCESS;
}
