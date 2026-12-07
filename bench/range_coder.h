#ifndef BI_GPT_RANGE_CODER_H
#define BI_GPT_RANGE_CODER_H

#include <limits.h>
#include <stdint.h>
#include <stdio.h>

#if CHAR_BIT != 8
#error "The range coder requires 8-bit bytes"
#endif

/*
 * Binary range coder. p1 is P(bit == 1) on a 4096 scale, in [1, 4095].
 * Use a binary FILE opened for writing or reading, respectively:
 *
 *   rc_encoder_init(&enc, out);
 *   rc_encode_bit(&enc, p1, bit);       // repeat for all bits
 *   rc_encoder_finish(&enc);
 *
 *   rc_decoder_init(&dec, in);
 *   rc_decode_bit(&dec, p1, &bit);      // repeat the same number of times
 *   rc_decoder_finish(&dec);
 *
 * Check every return for RC_OK before continuing. State pointers must be
 * non-null, but the objects need no initialization before calling init.
 * A failure is sticky until reinitialization, and decode writes the result
 * only on success. RC_EOF means truncated input, not a stop signal.
 *
 * The caller owns the FILE and must supply the exact bit count (or otherwise
 * define when to stop) and reproduce each probability in the same order. For
 * an adaptive model, compute p1 before coding the bit, then update from it.
 *
 * Encoder finish writes the pending output and five termination bytes, then
 * calls fflush to check buffered writes. Even an empty payload uses five
 * bytes. Finish does not close the FILE; still check fclose as
 * appropriate. Rewind/reposition before reading back from an update stream.
 * Decoder finish checks the expected final code, reads no extra bytes and
 * does not require end of FILE, so a following frame can start immediately.
 * Neither finish may be called twice without reinitializing. There is no
 * stored length or checksum; a wrong bit count, probability sequence or
 * corrupted data is not guaranteed to be detected.
 */
#define RC_P1_SCALE 4096u
#define RC_RANGE_TOP (UINT32_C(1) << 24)

typedef enum {
    RC_OK = 0,
    RC_EOF,             /* Required coded byte was missing. */
    RC_IO_ERROR,        /* FILE read/write/flush error. */
    RC_INVALID_ARGUMENT,
    RC_BAD_STATE,       /* Function called after successful finish. */
    RC_INVALID_DATA,    /* Coded value outside the interval or bad finish. */
    RC_LIMIT            /* Pending carry byte count cannot grow further. */
} rc_status;

typedef struct {
    FILE *out;
    uint64_t low;
    uint64_t pending;
    uint32_t range;
    unsigned cache;
    rc_status status;
    int finished;
} rc_encoder;

typedef struct {
    FILE *in;
    uint32_t code;
    uint32_t range;
    rc_status status;
    int finished;
} rc_decoder;

static inline rc_status rc_encoder_init(rc_encoder *enc, FILE *out)
{
    enc->out = out;
    enc->low = 0;
    enc->pending = 0;
    enc->range = UINT32_MAX;
    enc->cache = 0;
    enc->finished = 0;
    enc->status = !out ? RC_INVALID_ARGUMENT : ferror(out) ? RC_IO_ERROR : RC_OK;
    return enc->status;
}

/* Defer 0xff bytes until a later shift resolves a possible carry into cache. */
static inline rc_status rc_shift_low(rc_encoder *enc)
{
    uint32_t lo = (uint32_t)enc->low;
    unsigned carry = (unsigned)(enc->low >> 32);

    if (lo < UINT32_C(0xff000000) || carry) {
        if (fputc((int)(enc->cache + carry), enc->out) == EOF || ferror(enc->out))
            return enc->status = RC_IO_ERROR;
        while (enc->pending != 0) {
            if (fputc(carry ? 0 : 255, enc->out) == EOF || ferror(enc->out))
                return enc->status = RC_IO_ERROR;
            --enc->pending;
        }
        enc->cache = (unsigned)(lo >> 24);
    } else {
        if (enc->pending == UINT64_MAX)
            return enc->status = RC_LIMIT;
        ++enc->pending;
    }
    enc->low = (lo & UINT32_C(0xffffff)) << 8;
    return RC_OK;
}

/* Split off the lower subinterval for bit zero. The normalized range makes
 * range >> 12 nonzero; both valid probabilities leave a nonempty interval. */
static inline uint32_t rc_zero_range(uint32_t range, unsigned p1)
{
    return (range >> 12) * (RC_P1_SCALE - p1);
}

static inline rc_status rc_encode_bit(rc_encoder *enc, unsigned p1, int bit)
{
    uint32_t zero;

    if (enc->status != RC_OK)
        return enc->status;
    if (enc->finished)
        return enc->status = RC_BAD_STATE;
    if (p1 == 0 || p1 >= RC_P1_SCALE || (bit != 0 && bit != 1))
        return enc->status = RC_INVALID_ARGUMENT;

    zero = rc_zero_range(enc->range, p1);
    if (bit == 0) {
        enc->range = zero;
    } else {
        enc->low += zero;
        enc->range -= zero;
    }
    while (enc->range < RC_RANGE_TOP) {
        enc->range <<= 8;
        if (rc_shift_low(enc) != RC_OK)
            return enc->status;
    }
    return RC_OK;
}

static inline rc_status rc_encoder_finish(rc_encoder *enc)
{
    unsigned i;

    if (enc->status != RC_OK)
        return enc->status;
    if (enc->finished)
        return enc->status = RC_BAD_STATE;

    for (i = 0; i < 5; ++i) {
        if (rc_shift_low(enc) != RC_OK)
            return enc->status;
    }
    if (fflush(enc->out) == EOF || ferror(enc->out))
        return enc->status = RC_IO_ERROR;
    enc->finished = 1;
    return RC_OK;
}

static inline rc_status rc_read_byte(rc_decoder *dec, unsigned *byte)
{
    int c = fgetc(dec->in);

    if (ferror(dec->in))
        return dec->status = RC_IO_ERROR;
    if (c == EOF)
        return dec->status = RC_EOF;
    *byte = (unsigned)c;
    return RC_OK;
}

static inline rc_status rc_decoder_init(rc_decoder *dec, FILE *in)
{
    unsigned byte, i;

    dec->in = in;
    dec->code = 0;
    dec->range = UINT32_MAX;
    dec->finished = 0;
    dec->status = RC_OK;
    if (!in)
        return dec->status = RC_INVALID_ARGUMENT;
    if (ferror(in))
        return dec->status = RC_IO_ERROR;

    if (rc_read_byte(dec, &byte) != RC_OK)
        return dec->status;
    if (byte != 0)
        return dec->status = RC_INVALID_DATA;
    for (i = 0; i < 4; ++i) {
        if (rc_read_byte(dec, &byte) != RC_OK)
            return dec->status;
        dec->code = (dec->code << 8) | byte;
    }
    if (dec->code >= dec->range)
        return dec->status = RC_INVALID_DATA;
    return RC_OK;
}

static inline rc_status rc_decode_bit(rc_decoder *dec, unsigned p1, int *bit)
{
    uint32_t zero;
    unsigned byte;
    int value;

    if (dec->status != RC_OK)
        return dec->status;
    if (dec->finished)
        return dec->status = RC_BAD_STATE;
    if (p1 == 0 || p1 >= RC_P1_SCALE || !bit)
        return dec->status = RC_INVALID_ARGUMENT;

    zero = rc_zero_range(dec->range, p1);
    if (dec->code < zero) {
        dec->range = zero;
        value = 0;
    } else {
        dec->code -= zero;
        dec->range -= zero;
        value = 1;
    }
    while (dec->range < RC_RANGE_TOP) {
        if (rc_read_byte(dec, &byte) != RC_OK)
            return dec->status;
        dec->range <<= 8;
        dec->code = (dec->code << 8) | byte;
    }
    *bit = value;
    return RC_OK;
}

static inline rc_status rc_decoder_finish(rc_decoder *dec)
{
    if (dec->status != RC_OK)
        return dec->status;
    if (dec->finished)
        return dec->status = RC_BAD_STATE;
    if (dec->code != 0)
        return dec->status = RC_INVALID_DATA;
    dec->finished = 1;
    return RC_OK;
}

#endif /* BI_GPT_RANGE_CODER_H */
