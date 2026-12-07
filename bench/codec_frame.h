#ifndef BI_GPT_CODEC_FRAME_H
#define BI_GPT_CODEC_FRAME_H

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if CHAR_BIT != 8
#error "The codec frame requires 8-bit bytes"
#endif

#define BIQ_HEADER_SIZE 16u
#define BIQ_FLAG_WORD      (1u << 0)
#define BIQ_FLAG_MATCH     (1u << 1)
#define BIQ_FLAG_INDIRECT  (1u << 2)
#define BIQ_FLAG_FLAT_GATE (1u << 3)
#define BIQ_FLAG_NO_APM    (1u << 4)
#define BIQ_FLAG_GROUPS    (1u << 5)
#define BIQ_FLAG_LONG_MATCH (1u << 6)
#define BIQ_FLAG_CREDIT_APM (1u << 7)
#define BIQ_FLAG_MASK      0xffu

typedef struct {
    uint32_t size;
    uint16_t k;
    uint8_t tb;
    uint8_t lr_shift;
    uint8_t state;
    uint8_t flags;
} biq_header;

static inline void biq_store_u32le(unsigned char bytes[4], uint32_t value)
{
    bytes[0] = (unsigned char)value;
    bytes[1] = (unsigned char)(value >> 8);
    bytes[2] = (unsigned char)(value >> 16);
    bytes[3] = (unsigned char)(value >> 24);
}

static inline uint32_t biq_load_u32le(const unsigned char bytes[4])
{
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

/* The header starts with the four ASCII bytes BGQ1. The unsigned size and
 * K are little-endian. The remaining fields each take one byte, followed by
 * two zero reserved bytes. The caller validates model parameter ranges.
 * Use binary streams. Helpers return 0 on success or -1 on error. Reads
 * only update their destination on success. The caller checks final EOF
 * and flush/close status.
 */
static const unsigned char biq_header_magic[4] = {0x42, 0x47, 0x51, 0x31};

static inline int biq_header_write(FILE *out, const biq_header *header)
{
    unsigned char bytes[BIQ_HEADER_SIZE] = {0};

    if ((header->flags & ~BIQ_FLAG_MASK) != 0 || ferror(out))
        return -1;
    memcpy(bytes, biq_header_magic, sizeof biq_header_magic);
    biq_store_u32le(bytes + 4, header->size);
    bytes[8] = (unsigned char)header->k;
    bytes[9] = (unsigned char)(header->k >> 8);
    bytes[10] = header->tb;
    bytes[11] = header->lr_shift;
    bytes[12] = header->state;
    bytes[13] = header->flags;
    if (fwrite(bytes, 1, sizeof bytes, out) != sizeof bytes || ferror(out))
        return -1;
    return 0;
}

static inline int biq_header_read(FILE *in, biq_header *header)
{
    unsigned char bytes[BIQ_HEADER_SIZE];

    if (ferror(in) || fread(bytes, 1, sizeof bytes, in) != sizeof bytes || ferror(in))
        return -1;
    if (memcmp(bytes, biq_header_magic, sizeof biq_header_magic) != 0 ||
        (bytes[13] & ~BIQ_FLAG_MASK) != 0 || bytes[14] != 0 || bytes[15] != 0)
        return -1;
    header->size = biq_load_u32le(bytes + 4);
    header->k = (uint16_t)((unsigned)bytes[8] | ((unsigned)bytes[9] << 8));
    header->tb = bytes[10];
    header->lr_shift = bytes[11];
    header->state = bytes[12];
    header->flags = bytes[13];
    return 0;
}

static inline int biq_write_u32(FILE *out, uint32_t value)
{
    unsigned char bytes[4];

    biq_store_u32le(bytes, value);
    if (ferror(out) || fwrite(bytes, 1, sizeof bytes, out) != sizeof bytes || ferror(out))
        return -1;
    return 0;
}

static inline int biq_read_u32(FILE *in, uint32_t *value)
{
    unsigned char bytes[4];

    if (ferror(in) || fread(bytes, 1, sizeof bytes, in) != sizeof bytes || ferror(in))
        return -1;
    *value = biq_load_u32le(bytes);
    return 0;
}

/* CRC-32/ISO-HDLC. Call biq_crc_init once in each translation unit that
 * uses biq_crc_byte before processing data. Start each CRC at UINT32_MAX,
 * feed the uncompressed bytes and invert the result for the trailer.
 */
static uint32_t biq_crc_table[256];

static inline void biq_crc_init(void)
{
    unsigned i, bit;

    for (i = 0; i < 256; ++i) {
        uint32_t crc = i;
        for (bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? UINT32_C(0xedb88320) : 0u);
        biq_crc_table[i] = crc;
    }
}

static inline uint32_t biq_crc_byte(uint32_t crc, unsigned char c)
{
    return (crc >> 8) ^ biq_crc_table[(crc ^ c) & 0xffu];
}

#endif /* BI_GPT_CODEC_FRAME_H */
