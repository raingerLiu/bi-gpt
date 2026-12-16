"""Isolated local checkouts for A04. The main index and user branches stay untouched."""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (".gitignore", "README.md", "index.html", "tree", "docs", "projects", "shared")
IDENTITY = ("-c", "user.name=bi-gpt-loop", "-c", "user.email=loop@bi-gpt.local")


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def prepare(wt, previous, focus_dir):
    """Seed from the current source tree. On later rounds keep the last accepted experiments."""
    git(ROOT, "clone", "--quiet", "--shared", "--no-checkout", str(ROOT), str(wt))
    git(wt, "remote", "remove", "origin")
    if previous:
        git(wt, "checkout", "--quiet", "--detach", previous)
    # A first checkout may precede a main-branch commit of the reorganization.
    # Only copy non-ignored source files. Never copy local data, agent or ledger state.
    files = git(ROOT, "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                "--", *SOURCES).split("\0")
    for name in files:
        src, dest = ROOT / name, wt / name
        if not src.is_file() or src.is_symlink():
            continue
        if previous and dest.exists() and name.startswith(("projects/", "shared/")) \
                and not name.startswith("projects/a04-autoresearch/"):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    git(wt, "add", "-A")
    if git(wt, "diff", "--cached", "--name-only"):
        git(wt, *IDENTITY, "commit", "-qm", "A04 local research baseline")
    if focus_dir and not (wt / focus_dir / "README.md").is_file():
        raise ValueError(f"缺少关注节点目录 {focus_dir}")
    (wt / "tmp").mkdir(exist_ok=True)
    return git(wt, "rev-parse", "HEAD")


def publish_local(wt, tag):
    """Retain a successful experiment locally, without rewriting existing tags."""
    commit = git(wt, "rev-parse", "HEAD")
    git(ROOT, "fetch", "--quiet", "--no-tags", "--no-write-fetch-head",
        str(wt), f"{commit}:refs/tags/{tag}")
    return commit
