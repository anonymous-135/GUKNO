"""The branch the job queues push their results to, and its separate worktree."""

from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "results/remote-queue"
WORKTREE = ROOT.parent / "GUKNO-remote-results"
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def git(*args, cwd=ROOT, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, text=True,
                          capture_output=True)


def ensure_worktree():
    if (WORKTREE / ".git").exists():
        return
    git("fetch", "origin", check=False)
    if git("ls-remote", "--exit-code", "--heads", "origin", BRANCH, check=False).returncode == 0:
        git("worktree", "add", "-B", BRANCH, str(WORKTREE), f"origin/{BRANCH}")
    else:
        git("worktree", "add", "--detach", str(WORKTREE))
        git("checkout", "--orphan", BRANCH, cwd=WORKTREE)
        git("rm", "-rfq", ".", cwd=WORKTREE, check=False)
