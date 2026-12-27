"""Commits the files Claude puts in your repositories, so they show up in GitHub Desktop.

Leave it running:  python auto_commit.py            watches the folder above this one
                   python auto_commit.py "G:\\some folder" --push

After saving files into a repository, Claude also leaves a small note there called
.claude-commit.json, listing those files and a commit message. This script commits
exactly those files and deletes the note. Your own unfinished changes are left alone.
Nothing is pushed to GitHub unless you add --push.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

NOTE = ".claude-commit.json"


def find_git():
    """Use installed git, or the copy that comes inside GitHub Desktop."""
    git = shutil.which("git")
    if git:
        return git
    desktop = Path(os.environ.get("LOCALAPPDATA", "")) / "GitHubDesktop"
    found = sorted(desktop.glob("app-*/resources/app/git/cmd/git.exe"),
                   key=lambda p: p.stat().st_mtime)
    if not found:
        sys.exit("Can't find git. Install GitHub Desktop, or git from git-scm.com.")
    return str(found[-1])


def run(git, repo, *args):
    done = subprocess.run([git, "-C", str(repo), *args], capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError((done.stderr or done.stdout).strip())
    return done.stdout.strip()


def read_note(note):
    data = json.loads(note.read_text(encoding="utf-8"))
    message, files = data["message"], data["files"]
    if not (isinstance(message, str) and message.strip() and isinstance(files, list)
            and files and all(isinstance(f, str) for f in files)):
        raise ValueError("the note needs a message and a list of files")
    repo = note.parent.resolve()
    for name in files:
        path = (repo / name).resolve()
        if repo not in path.parents or ".git" in path.relative_to(repo).parts:
            raise ValueError(f"{name} is outside the repository")
        if not path.is_file():
            raise ValueError(f"{name} isn't there")
    return message.strip(), files


def commit(git, note, push):
    repo = note.parent
    message, files = read_note(note)
    # ":(literal)" stops names with * or [ ] from matching other files.
    paths = [f":(literal){name}" for name in files]
    run(git, repo, "add", "--", *paths)
    if run(git, repo, "status", "--porcelain", "--", *paths):
        run(git, repo, "commit", "-m", message, "--", *paths)
        print(f"{repo.name}: committed {', '.join(files)}")
    else:
        print(f"{repo.name}: already up to date")
    note.unlink()
    if push:
        run(git, repo, "push")
        print(f"{repo.name}: pushed to GitHub")


def check(git, root, push, failed):
    """Commit for each note found. A note that failed is retried once it changes."""
    for note in [root / NOTE, *root.glob(f"*/{NOTE}")]:
        try:
            stamp = note.stat().st_mtime_ns
        except OSError:
            continue
        if failed.get(note) == stamp or not (note.parent / ".git").exists():
            continue
        try:
            commit(git, note, push)
        except (RuntimeError, ValueError, KeyError, TypeError, OSError) as error:
            failed[note] = stamp
            print(f"{note.parent.name}: couldn't finish: {error}")


def main():
    parser = argparse.ArgumentParser(description="Commit the files Claude saves.")
    parser.add_argument("folder", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent.parent,
                        help="folder that holds your repositories")
    parser.add_argument("--push", action="store_true", help="also push to GitHub")
    args = parser.parse_args()
    git, failed = find_git(), {}
    print(f"Watching {args.folder}\nCtrl+C stops.\n")
    try:
        while True:
            check(git, args.folder, args.push, failed)
            time.sleep(2)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
