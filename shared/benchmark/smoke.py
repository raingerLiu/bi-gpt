"""Local CPU smoke tests. Run with .venv/bin/python. No provider requests."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
           OMP_THREAD_LIMIT="2", OPENBLAS_NUM_THREADS="1")
PY = sys.executable


def run(*args, cwd=ROOT):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=cwd, env=ENV, check=True)


def main():
    run(PY, "tree/build.py", "--check")
    with tempfile.TemporaryDirectory(prefix="bi-gpt-smoke-") as temp:
        work = Path(temp)
        # Probes overwrite their output by default. Keep the original results intact.
        for folder in ("shared", "projects/a00-bitspec", "projects/a01-bit-bep", "projects/a02-zb5"):
            shutil.copytree(ROOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__"))
        ENV["LOOP_DATA"] = str(ROOT / "data")
        (work / "tmp").mkdir()
        for source in ["shared/bitops/bitgemv2.c", "shared/bitops/tmac_lut_probe.c",
                       "projects/a00-bitspec/src/bitslice_fwd_avx2_branchless_1bit.c",
                       "projects/a01-bit-bep/tests/wta_check.c"]:
            run("cc", "-std=gnu11", "-O3", "-march=native", source, "-o", "tmp/check", cwd=work)
            run("tmp/check", "check", cwd=work)
        run(PY, "projects/a00-bitspec/tests/bitslice_check.py", cwd=work)
        run(PY, "shared/evaluation/grade.py", "--oracle", cwd=work)
        run(PY, "shared/evaluation/grade_diag.py", "--resp", "shared/baseline/diag-qa.gpt2.resp.jsonl", cwd=work)
        run(PY, "shared/baseline/static_table.py", cwd=work)
        run(PY, "projects/a02-zb5/int_train_probe.py", cwd=work)
        for probe in sorted((work / "projects/a02-zb5").glob("probe_*.py")):
            run(PY, probe.relative_to(work), "--steps", "2", cwd=work)
        for probe in sorted((work / "projects/a02-zb5/experiments").glob("*.py")):
            options = ["--max-new", "1"] if probe.name.startswith("train_eval") else []
            run(PY, probe.relative_to(work), "--steps", "2", *options, cwd=work)
    run(PY, "projects/a03-boolean/check.py")
    for mode in ("--selftest", "--dry"):
        run(PY, "projects/a04-autoresearch/run_loop.py", mode)
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
