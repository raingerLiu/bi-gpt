#!/usr/bin/env python3
"""Corpus-free round-trip and byte-format tests for tools/text_transform.c."""
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


BUFFER = 65536
ESCAPED = set(range(9)) | {0x10, 0x11}
MODES = {'none': 0, 'word': 1, 'xml': 2, 'both': 3}
EXE = Path(sys.argv[1] if len(sys.argv) > 1 else 'tmp/text_transform').resolve()


def run(*args, code=0):
    result = subprocess.run([str(EXE), *map(str, args)], capture_output=True, timeout=20)
    assert result.returncode == code, (args, result.returncode, result.stderr)


def header(flags, entries):
    raw = b'STW1' + struct.pack('<BH', flags, len(entries))
    raw += b''.join(bytes((kind, len(word))) + word for kind, word in entries)
    return raw + struct.pack('<I', zlib.crc32(raw))


def trailer(data):
    return b'\x00\xff' + struct.pack('<QI', len(data), zlib.crc32(data))


def code_for(index):
    if index < 8:
        return bytes((index + 1,))
    index -= 8
    return bytes((0x10 + index // 256, index % 256))


def unpack_header(blob):
    assert blob[:4] == b'STW1'
    flags, count = struct.unpack_from('<BH', blob, 4)
    off = 7
    entries = []
    for _ in range(count):
        kind, length = blob[off:off + 2]
        entries.append((kind, blob[off + 2:off + 2 + length]))
        off += 2 + length
    assert header(flags, entries) == blob[:off + 4]
    return flags, entries, off + 4


def literal(data):
    return b''.join((b'\x00' if c in ESCAPED else b'') + bytes((c,)) for c in data)


def main(root):
    source, frame, output = (root / n for n in ('source', 'frame', 'output'))
    damaged, rejected = (root / n for n in ('damaged', 'must-not-exist'))
    rng = random.Random(3819)

    def roundtrip(data, mode, deterministic=False):
        source.write_bytes(data)
        run('encode', mode, source, frame)
        blob = frame.read_bytes()
        flags, entries, start = unpack_header(blob)
        assert flags == MODES[mode]
        assert set(kind for kind, _ in entries) == {kind for kind in (1, 2) if flags & kind}
        assert len({word for _, word in entries}) == len(entries)
        assert blob[-14:] == trailer(data)
        run('decode', frame, output)
        assert output.read_bytes() == data
        if deterministic:
            duplicate = root / 'duplicate'
            run('encode', mode, source, duplicate)
            assert duplicate.read_bytes() == blob
            duplicate.unlink()
            run('decode', frame, output, code=1)
            run('encode', mode, source, source, code=1)
            assert source.read_bytes() == data and output.read_bytes() == data
        frame.unlink()
        output.unlink()
        return {word: code_for(i) for i, (_, word) in enumerate(entries)}, blob[start:-14]

    for mode in MODES:
        for data in (b'', b'\x00', b'\xff', b'with', b'<page>', b'&lt;', b'&lt', b'<text',
                     b'\xc3\xa9\x00\x01\x10\x11\x12\xff', bytes(range(256)) * 3,
                     b'\x00\xff' * (BUFFER + 3), rng.randbytes(3 * BUFFER + 317)):
            roundtrip(data, mode, deterministic=data == b'')
        actual, payload = roundtrip(b'<page> with </page> &lt; state\n', mode, deterministic=True)
        parts = (b'<page>', b' ', b'with', b' ', b'</page>', b' ', b'&lt;', b' ', b'state', b'\n')
        assert payload == b''.join(actual.get(part, literal(part)) for part in parts)
        assert (len(payload) < sum(map(len, parts))) == (mode != 'none')

    _, payload = roundtrip(bytes(range(256)), 'none')
    assert payload == literal(bytes(range(256)))
    data = b'with with2 0with With WITH _with_ both-than caf\xc3\xa9with <page /> &ltx; &lt;'
    keys, payload = roundtrip(data, 'both')
    expected_parts = (keys[b'with'], b' with2 0with With WITH _', keys[b'with'], b'_ ', keys[b'both'], b'-',
                      keys[b'than'], b' caf\xc3\xa9', keys[b'with'], b' <page /> &ltx; ', keys[b'&lt;'])
    assert payload == b''.join(expected_parts)

    for token in (b'<text xml:space="preserve">', b'&quot;', b'with', b'international'):
        for before in (BUFFER - len(token), BUFFER - 2, BUFFER - 1, BUFFER, BUFFER + 1):
            for rest in (b'', b'!', b'\x00\xff'):
                prefix = b'!' * before
                keys, payload = roundtrip(prefix + token + rest, 'both')
                assert payload == prefix + keys[token] + literal(rest)
    huge_word = b'x' * (2 * BUFFER) + b'with'
    keys, payload = roundtrip(huge_word + b' with' + huge_word, 'both')
    assert payload == huge_word + b' with' + huge_word  # Neither embedded `with` is a whole word.
    _, payload = roundtrip(huge_word + b' with', 'both')
    assert payload == huge_word + b' ' + keys[b'with']
    for pad in (BUFFER - 13, BUFFER - 12, BUFFER - 11):
        # Empty dictionary header is 11 bytes; test escaped byte and terminator
        # spanning the decoder refill boundary as well as encoder boundaries.
        _, payload = roundtrip(b'a' * pad + b'\x00', 'none')
        assert payload.endswith(b'a\x00\x00')

    # Positively exercise dynamic dictionaries and arbitrary low bytes as
    # valid code tails, including FF and both two-byte marker values.
    custom_entries = [(1, f'CUSTOM{i:03}'.encode()) for i in range(520)]
    indices = [0, 7, 8, 8 + 0x10, 8 + 0x11, 8 + 0xff, 8 + 0x100, 519]
    custom_payload = b''.join(code_for(i) for i in indices)
    custom_original = b''.join(custom_entries[i][1] for i in indices)
    custom_header = header(1, custom_entries)
    custom = custom_header + custom_payload + trailer(custom_original)
    frame.write_bytes(custom)
    run('decode', frame, output)
    assert output.read_bytes() == custom_original
    frame.unlink()
    output.unlink()

    small = header(0, []) + b'test\x00\x00' + trailer(b'test\x00')
    no_entries = header(0, [])
    malformed = [small[:n] for n in range(len(small))] + [
        small + b'\x00', small + small, b'X' + small[1:],
        header(4, []) + trailer(b''), header(1, []) + trailer(b''),
        header(2, [(1, b'with')]) + trailer(b''), header(3, [(1, b'with')]) + trailer(b''),
        header(1, [(1, b'foo')]) + trailer(b''), header(1, [(1, b'abc-')]) + trailer(b''),
        header(1, [(1, b'x' * 64)]) + trailer(b''), header(2, [(2, b'<ab;')]) + trailer(b''),
        header(2, [(2, b'<a\x00>')]) + trailer(b''), header(2, [(3, b'<ab>')]) + trailer(b''),
        header(1, [(1, b'with'), (1, b'with')]) + trailer(b''),
        header(1, custom_entries + [(1, b'OVERFLOW')]) + trailer(b''),
        no_entries + b'\x00A' + trailer(b'A'), no_entries + b'\x01' + trailer(b''),
        no_entries + b'\x10\xff' + trailer(b''), no_entries + b'\x11',
        no_entries + b'A' + trailer(b'B'), no_entries + b'A' + trailer(b''),
        small[:7] + bytes([small[7] ^ 1]) + small[8:],
        custom_header[:-5] + bytes([custom_header[-5] ^ 1]) + custom[len(custom_header) - 4:],
        no_entries + b'a' * (2 * BUFFER) + trailer(b'b' * (2 * BUFFER)),
    ]
    for blob in malformed:
        damaged.write_bytes(blob)
        run('decode', damaged, rejected, code=1)
        assert not rejected.exists()
    run('encode', 'bogus', source, rejected, code=2)
    run('decode', 'xml', source, rejected, code=2)
    run('encode', 'none', root / 'missing', rejected, code=1)
    assert not rejected.exists()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='text-transform-') as temp:
        main(Path(temp))
    print('text transform tests passed')
