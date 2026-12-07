/* STW1: standalone, byte-exact word/XML preprocessing. No corpus-derived table.
 * Header: "STW1", flags (word=1, XML=2), u16 entry count, entries in code order
 * (u8 kind, u8 length, exact bytes), then CRC-32 of these header bytes.
 * Payload: 01..08 are the first 8 entries, 10..11 + any byte the next 512.
 * Literal reserved bytes (including 00) use 00 + byte; all others pass through.
 * 00 FF ends the payload, followed by the original u64 size and CRC-32.
 * All integers are little-endian; exactly one frame, no trailing bytes.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BUFFER (64u * 1024u)
#define MAX_ENTRY 63u
#define SHORT_CODES 8u
#define CAPACITY (SHORT_CODES + 512u)
#define SLOTS 1024u
#define WORD 1u
#define XML 2u
#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))

typedef struct {
    unsigned char kind, len, bytes[MAX_ENTRY];
} Entry;

typedef struct {
    Entry code[CAPACITY];
    uint16_t slot[SLOTS];
    uint16_t xml[CAPACITY];
    size_t count, nxml, word_max;
    unsigned flags;
} Dictionary;

typedef struct {
    FILE *file;
    uint64_t size;
    uint32_t crc;
    size_t pos, end;
    int track, eof, bad;
    unsigned char data[BUFFER];
} Reader;

typedef struct {
    FILE *file;
    uint64_t size;
    uint32_t crc;
    size_t used;
    int track;
    unsigned char data[BUFFER];
} Writer;

/* Human-written exact forms, in frozen order. Additions change only what
 * future encoders emit; a decoder always uses the validated in-frame table. */
static const char *const words[] = {
    "that", "with", "from", "this", "which", "were", "their", "also",
    "have", "been", "they", "other", "after", "first", "more", "about",
    "when", "there", "would", "these", "into", "some", "than", "such",
    "most", "many", "over", "where", "only", "before", "while", "during",
    "between", "through", "under", "used", "became", "being", "known", "called",
    "following", "however", "because", "both", "each", "including", "since", "later",
    "years", "year", "time", "second", "third", "until", "early", "last",
    "part", "state", "world", "national", "government", "international", "United", "States",
    "British", "American", "England", "London", "France", "French", "German", "European",
    "city", "country", "population", "history", "century", "west", "east", "north",
    "south", "North", "South", "Central", "region", "capital", "island", "river",
    "mountain", "county", "district", "located", "area", "originally", "founded", "established",
    "university", "University", "school", "college", "education", "student", "published", "publication",
    "book", "written", "author", "article", "language", "English", "music", "album",
    "recorded", "released", "release", "film", "series", "television", "episode", "character",
    "people", "family", "children", "group", "member", "members", "team", "played",
    "player", "football", "league", "season", "championship", "division", "competition", "total",
    "company", "business", "industry", "development", "production", "system", "different", "information",
    "example", "number", "large", "small", "major", "common", "modern", "traditional",
    "public", "private", "political", "social", "military", "election", "party", "president",
    "minister", "President", "democratic", "republic", "kingdom", "church", "Church", "religious",
    "important", "possible", "several", "although", "without", "among", "within", "around",
    "according", "against", "another", "together", "often", "never", "sometimes", "usually",
    "previously", "original", "current", "currently", "present", "former", "mainly", "similar",
    "available", "continued", "received", "included", "includes", "based", "works", "work",
    "made", "make", "well", "same", "great", "good", "life", "human",
    "name", "named", "place", "form", "described", "version", "edition", "collection",
    "January", "February", "March", "April", "June", "July", "August", "September",
    "October", "November", "December", "Category", "Image", "Template", "Wikipedia", "References",
    "External", "links", "Retrieved", "redirect", "REDIRECT", "ISBN"
};

static const char *const xml[] = {
    "<page>", "</page>", "<text xml:space=\"preserve\">", "</text>",
    "<title>", "</title>", "<revision>", "</revision>",
    "<id>", "</id>", "<timestamp>", "</timestamp>", "<contributor>", "</contributor>",
    "<username>", "</username>", "<ip>", "</ip>", "<comment>", "</comment>",
    "<minor />", "<text />", "<redirect />", "<siteinfo>", "</siteinfo>",
    "<sitename>", "</sitename>", "<base>", "</base>", "<generator>", "</generator>",
    "<case>", "</case>", "<namespaces>", "</namespaces>", "</namespace>",
    "</mediawiki>", "<text>", "&amp;", "&lt;", "&gt;", "&quot;", "&apos;", "&nbsp;"
};

static uint32_t crc_table[256];

static void crc_init(void)
{
    for (unsigned i = 0; i < LENGTH(crc_table); ++i) {
        uint32_t c = i;
        for (unsigned j = 0; j < 8; ++j)
            c = (c >> 1) ^ ((c & 1u) ? UINT32_C(0xedb88320) : 0);
        crc_table[i] = c;
    }
}

static uint32_t crc_bytes(uint32_t crc, const unsigned char *p, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        crc = crc_table[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    return crc;
}

static int alnum_ascii(unsigned c)
{
    return (c >= '0' && c <= '9') || ((c | 32u) >= 'a' && (c | 32u) <= 'z');
}

static int reserved(unsigned c)
{
    return c <= SHORT_CODES || c == 0x10u || c == 0x11u;
}

/* Lookup also checks for exact duplicates while inserting frame entries. */
static size_t probe(const Dictionary *d, const unsigned char *s, size_t n)
{
    uint32_t h = UINT32_C(2166136261);
    for (size_t i = 0; i < n; ++i)
        h = (h ^ s[i]) * UINT32_C(16777619);
    size_t p = h & (SLOTS - 1u);
    while (d->slot[p]) {
        const Entry *e = &d->code[d->slot[p] - 1u];
        if (e->len == n && memcmp(e->bytes, s, n) == 0)
            break;
        p = (p + 1u) & (SLOTS - 1u);
    }
    return p;
}

static int add_entry(Dictionary *d, unsigned kind, const unsigned char *s, size_t n)
{
    if (d->count >= CAPACITY || n > MAX_ENTRY || n < 4u || !(d->flags & kind))
        return 0;
    if (kind == WORD) {
        for (size_t i = 0; i < n; ++i)
            if (!alnum_ascii(s[i])) return 0;
    } else if (kind == XML) {
        if (!((s[0] == '<' && s[n - 1] == '>') || (s[0] == '&' && s[n - 1] == ';')))
            return 0;
        for (size_t i = 0; i < n; ++i)
            if (s[i] < 0x20u || s[i] > 0x7eu) return 0;
    } else return 0;

    size_t p = probe(d, s, n);
    if (d->slot[p]) return 0;
    d->slot[p] = (uint16_t)(d->count + 1u);
    Entry *e = &d->code[d->count];
    e->kind = (unsigned char)kind;
    e->len = (unsigned char)n;
    memcpy(e->bytes, s, n);
    if (kind == XML)
        d->xml[d->nxml++] = (uint16_t)d->count;
    else if (n > d->word_max)
        d->word_max = n;
    ++d->count;
    return 1;
}

static int add_list(Dictionary *d, unsigned kind, const char *const *list, size_t a, size_t b)
{
    for (size_t i = a; i < b; ++i)
        if (!add_entry(d, kind, (const unsigned char *)list[i], strlen(list[i])))
            return 0;
    return 1;
}

static int default_dictionary(Dictionary *d)
{
    /* Give each arm four one-byte slots when used together. On its own an
     * arm uses all eight. The rest keep their original list order. */
    const size_t hot = d->flags == (WORD | XML) ? SHORT_CODES / 2u : SHORT_CODES;
    return (!(d->flags & XML) || add_list(d, XML, xml, 0, hot)) &&
           (!(d->flags & WORD) || add_list(d, WORD, words, 0, hot)) &&
           (!(d->flags & XML) || add_list(d, XML, xml, hot, LENGTH(xml))) &&
           (!(d->flags & WORD) || add_list(d, WORD, words, hot, LENGTH(words)));
}

/* Peek at most MAX_ENTRY+1 bytes; a partial final read stays available. */
static size_t ensure(Reader *r, size_t wanted)
{
    size_t available = r->end - r->pos;
    if (available < wanted && !r->eof && !r->bad) {
        if (available) memmove(r->data, r->data + r->pos, available);
        r->pos = 0;
        const size_t amount = fread(r->data + available, 1, BUFFER - available, r->file);
        r->end = available + amount;
        if (r->track) {
            if (UINT64_MAX - r->size < amount) r->bad = 1;
            else r->size += amount;
            r->crc = crc_bytes(r->crc, r->data + available, amount);
        }
        if (amount < BUFFER - available) {
            if (ferror(r->file)) r->bad = 1;
            if (feof(r->file)) r->eof = 1;
        }
        available += amount;
    }
    return available;
}

static int take(Reader *r)
{
    if (r->pos == r->end && !ensure(r, 1)) return EOF;
    return r->data[r->pos++];
}

static int flush(Writer *w)
{
    if (!w->used) return 1;
    if (w->track) {
        if (UINT64_MAX - w->size < w->used) return 0;
        w->size += w->used;
        w->crc = crc_bytes(w->crc, w->data, w->used);
    }
    if (fwrite(w->data, 1, w->used, w->file) != w->used) return 0;
    w->used = 0;
    return 1;
}

static int put(Writer *w, unsigned c)
{
    if (w->used == BUFFER && !flush(w)) return 0;
    w->data[w->used++] = (unsigned char)c;
    return 1;
}

static int put_block(Writer *w, const unsigned char *s, size_t n)
{
    if (n > BUFFER - w->used && !flush(w)) return 0;
    memcpy(w->data + w->used, s, n);
    w->used += n;
    return 1;
}

static int put_le(Writer *w, uint64_t v, unsigned n)
{
    for (unsigned i = 0; i < n; ++i, v >>= 8)
        if (!put(w, (unsigned)(v & 0xffu))) return 0;
    return 1;
}

static int get_le(Reader *r, uint64_t *v, unsigned n)
{
    *v = 0;
    for (unsigned i = 0; i < n; ++i) {
        int c = take(r);
        if (c == EOF) return 0;
        *v |= (uint64_t)c << (8u * i);
    }
    return 1;
}

static int write_header(Writer *w, const Dictionary *d)
{
    if (!put_block(w, (const unsigned char *)"STW1", 4) ||
        !put(w, d->flags) || !put_le(w, d->count, 2)) return 0;
    /* Even the maximum dictionary fits in an empty Writer buffer. */
    for (size_t i = 0; i < d->count; ++i) {
        const Entry *e = &d->code[i];
        if (!put(w, e->kind) || !put(w, e->len) || !put_block(w, e->bytes, e->len)) return 0;
    }
    return put_le(w, ~crc_bytes(UINT32_MAX, w->data, w->used), 4);
}

static int read_header(Reader *r, Dictionary *d)
{
    if (ensure(r, 7) < 7 || memcmp(r->data, "STW1", 4) != 0) return 0;
    d->flags = r->data[4];
    const size_t count = r->data[5] | ((size_t)r->data[6] << 8);
    if (d->flags & ~(WORD | XML) || count > CAPACITY) return 0;
    /* Parse without sliding, retaining all header bytes for its checksum. */
    size_t p = 7;
    unsigned actual = 0;
    for (size_t i = 0; i < count; ++i) {
        if (r->end - p < 2) return 0;
        unsigned kind = r->data[p++], len = r->data[p++];
        if (r->end - p < len || !add_entry(d, kind, r->data + p, len)) return 0;
        actual |= kind;
        p += len;
    }
    if (actual != d->flags) return 0;
    r->pos = p;
    const uint32_t expected = ~crc_bytes(UINT32_MAX, r->data, p);
    uint64_t stored;
    return get_le(r, &stored, 4) && stored == expected;
}

static int put_literal(Writer *w, unsigned c)
{
    return (!reserved(c) || put(w, 0)) && put(w, c);
}

static int put_token(Writer *w, size_t id)
{
    if (id < SHORT_CODES) return put(w, (unsigned)id + 1u);
    id -= SHORT_CODES;
    return put(w, 0x10u + (unsigned)(id >> 8)) && put(w, (unsigned)(id & 0xffu));
}

static int encode_stream(Reader *r, Writer *w, const Dictionary *d)
{
    if (!write_header(w, d)) return 0;
    int in_long_word = 0;
    while (ensure(r, 1)) {
        unsigned c = r->data[r->pos];
        if (d->word_max && alnum_ascii(c)) {
            if (!in_long_word) {
                const size_t have = ensure(r, d->word_max + 1u);
                const unsigned char *p = r->data + r->pos;
                size_t len = 1;
                while (len < have && len <= d->word_max && alnum_ascii(p[len])) ++len;
                if (len <= d->word_max) {
                    const size_t id = len >= 4u ? d->slot[probe(d, p, len)] : 0;
                    if (id ? !put_token(w, id - 1u) : !put_block(w, p, len)) return 0;
                } else {
                    if (!put_block(w, p, len)) return 0;
                    in_long_word = 1;
                }
                r->pos += len;
                continue;
            }
        } else {
            in_long_word = 0;
            if (d->nxml && (c == '<' || c == '&')) {
                size_t best = 0, match = 0;
                const size_t have = ensure(r, MAX_ENTRY);
                const unsigned char *p = r->data + r->pos;
                for (size_t i = 0; i < d->nxml; ++i) {
                    const Entry *e = &d->code[d->xml[i]];
                    if (e->len > best && e->len <= have && e->bytes[0] == c &&
                        memcmp(p, e->bytes, e->len) == 0) {
                        best = e->len;
                        match = d->xml[i];
                    }
                }
                if (best) {
                    if (!put_token(w, match)) return 0;
                    r->pos += best;
                    continue;
                }
            }
        }
        if (!put_literal(w, c)) return 0;
        ++r->pos;
    }
    return !r->bad && put(w, 0) && put(w, 0xffu) &&
           put_le(w, r->size, 8) && put_le(w, ~r->crc, 4);
}

static int decode_stream(Reader *r, Writer *w, Dictionary *d)
{
    if (!read_header(r, d)) return 0;
    for (;;) {
        const int c = take(r);
        if (c == EOF) return 0;
        if (c == 0) {
            const int tail = take(r);
            if (tail == 0xff) break;
            if (tail == EOF || !reserved((unsigned)tail) || !put(w, (unsigned)tail)) return 0;
        } else if (reserved((unsigned)c)) {
            size_t id;
            if (c <= (int)SHORT_CODES) id = (size_t)c - 1u;
            else {
                const int tail = take(r);
                if (tail == EOF) return 0;
                id = SHORT_CODES + (size_t)(c - 0x10) * 256u + (unsigned)tail;
            }
            if (id >= d->count || !put_block(w, d->code[id].bytes, d->code[id].len)) return 0;
        } else if (!put(w, (unsigned)c)) return 0;
    }
    uint64_t original_size, original_crc;
    return get_le(r, &original_size, 8) && get_le(r, &original_crc, 4) &&
           take(r) == EOF && !r->bad && flush(w) &&
           original_size == w->size && original_crc == (uint32_t)~w->crc;
}

int main(int argc, char **argv)
{
    int encode = 0;
    static Dictionary d;
    static Reader r;
    static Writer w;
    if (argc == 5 && strcmp(argv[1], "encode") == 0) {
        encode = 1;
        if (strcmp(argv[2], "xml") == 0) d.flags = XML;
        else if (strcmp(argv[2], "word") == 0) d.flags = WORD;
        else if (strcmp(argv[2], "both") == 0) d.flags = WORD | XML;
        else if (strcmp(argv[2], "none") != 0) goto usage;
    } else if (argc != 4 || strcmp(argv[1], "decode") != 0) goto usage;

    if (encode && !default_dictionary(&d)) {
        fputs("invalid built-in dictionary\n", stderr);
        return 1;
    }
    crc_init();
    const char *const in_path = argv[argc - 2];
    const char *const out_path = argv[argc - 1];
    r.file = fopen(in_path, "rb");
    if (!r.file) { perror(in_path); return 1; }
    w.file = fopen(out_path, "wbx");
    if (!w.file) { perror(out_path); fclose(r.file); return 1; }
    r.track = encode;
    w.track = !encode;
    r.crc = w.crc = UINT32_MAX;
    int ok = encode ? encode_stream(&r, &w, &d) : decode_stream(&r, &w, &d);
    if (ok && !flush(&w)) ok = 0;
    if (fclose(r.file) != 0) ok = 0;
    if (fclose(w.file) != 0) ok = 0;
    if (!ok) {
        if (remove(out_path) != 0) perror(out_path);
        fputs(encode ? "could not encode input\n" : "invalid STW1 frame or I/O failure\n", stderr);
        return 1;
    }
    return 0;

usage:
    fputs("usage: text_transform encode {xml|word|both|none} INPUT OUTPUT\n"
          "       text_transform decode INPUT OUTPUT\n", stderr);
    return 2;
}
