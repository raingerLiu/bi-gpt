#!/usr/bin/env python3
"""Exercise the file-level codec, without requiring either corpus."""
import random
import subprocess
import sys
import tempfile
from pathlib import Path


exe = Path(sys.argv[1] if len(sys.argv) > 1 else 'tmp/q3').resolve()


def run(*args, success=True):
    result = subprocess.run([str(exe), *map(str, args)], capture_output=True, timeout=20)
    assert (result.returncode == 0) == success, (args, result.returncode, result.stderr)
    return result


with tempfile.TemporaryDirectory(prefix='q3-codec-') as path:
    root = Path(path)
    source = root / 'in'
    rng = random.Random(3701)
    for i, (data, extra) in enumerate([
        (b'', []),
        (b'\x00', []),
        (bytes(range(256)) * 40, ['-G']),
        (b'caf\xc3\xa9 \x00\n' * 4096, ['-M']),
        (rng.randbytes(32768), ['--state-counts', '-A', '-i', '-l', '15', '--two-level']),
        (b'abcd' * 3072 + b'x' + b'abcd' * 2048, ['--credit-apm', '--long-match', '--state-counts']),
    ]):
        source.write_bytes(data)
        frame = root / f'{i}.bgq'
        out = root / f'{i}.out'
        args = ['-f', source, '-k', 8, '-t', 16, '-w', '-m', *extra]
        run(*args, '--encode', frame)
        duplicate = root / f'{i}.copy'
        run(*args, '--encode', duplicate)
        assert frame.read_bytes() == duplicate.read_bytes(), 'nondeterministic archive'
        run('-f', frame, '--decode', out)
        assert out.read_bytes() == data, 'round trip differs'
        run('-f', frame, '--decode', out, success=False)
        run(*args, '--encode', source, success=False)
        assert source.read_bytes() == data
    compressed = frame.read_bytes()
    bad = root / 'bad.bgq'
    rejected = root / 'must-not-exist'
    for damaged in [compressed[:15], compressed[:-1], compressed + b'\x00',
                    bytes([compressed[0] ^ 1]) + compressed[1:],
                    compressed[:-1] + bytes([compressed[-1] ^ 1]),
                    compressed[:100] + bytes([compressed[100] ^ 1]) + compressed[101:]]:
        bad.write_bytes(damaged)
        run('-f', bad, '--decode', rejected, success=False)
        assert not rejected.exists()
    run('-f', frame, '-t', 16, '--decode', rejected, success=False)
    run('-f', source, '-n', -1, '--encode', rejected, success=False)
    run('-f', source, '-k', 2, '-w', '-m', '--encode', rejected, success=False)
    run('-f', source, '-k', 8, '-t', 31, '--encode', rejected, success=False)
    for flag in ('--credit-l1', '--credit-apm'):
        run('-f', source, '-k', 8, '-t', 16, '-w', '-m', flag)
        run('-f', frame, flag, '--decode', rejected, success=False)
        run('-f', source, flag, '--two-level', success=False)
    run('-f', source, '--credit-l1', '--encode', rejected, success=False)
    run('-f', source, '--long-match', '--encode', rejected, success=False)
    run('-f', source, '-m', '--long-match', '-g', 1, success=False)
    run('-f', frame, '--long-match', '--decode', rejected, success=False)
    assert compressed[13] == 0xc3
    assert not rejected.exists()
print('q3 codec tests passed')
