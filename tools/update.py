"""Update this copy of Silhouette Maker in place.

Run by "Update Silhouette Maker.bat" (or `python tools/update.py`), with the
app closed. It downloads the newest release's zip from GitHub and writes its
files over this folder. The photos and silhouettes (`data`) and the installed
libraries (`.venv`) are not in the zip and are never touched, so nothing has
to be set up or downloaded again. Only the standard library is used.
"""
from __future__ import annotations

import io
import re
import socket
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ZIP_URL = "https://github.com/jamesccupps/silhouette-maker/releases/latest/download/Silhouette-Maker.zip"
PREFIX = "Silhouette-Maker/"  # the one folder every file in the zip sits in
KEEP = {"data", ".venv", ".python", ".test-data", ".git"}  # yours: never written, whatever a zip holds
BIGGEST = 200 * 1024 * 1024  # the real zip is a few MB; anything near this is not ours
PORT = 8777


class Stop(Exception):
    """Something to tell the person, in plain words. Nothing was changed."""


def version_in(text: str):
    """The version an app.py states, as numbers: (0, 7, 1). None if it states none."""
    m = re.search(r'^__version__\s*=\s*"(\d{1,4})\.(\d{1,4})\.(\d{1,4})"', text, re.M)
    return tuple(int(n) for n in m.groups()) if m else None


def dotted(v) -> str:
    return ".".join(map(str, v))


def files_in(zf: zipfile.ZipFile):
    """[(path inside the app folder, zip entry)] for every file to write.
    A zip with a file anywhere but inside PREFIX is refused whole."""
    out, total = [], 0
    for info in zf.infolist():
        name = info.filename
        if info.is_dir():
            continue
        rel = PurePosixPath(name[len(PREFIX):])
        if (not name.startswith(PREFIX) or "\\" in name or ":" in name or not rel.parts
                or rel.is_absolute() or ".." in rel.parts):
            raise Stop("The download is not a Silhouette Maker release. Nothing was changed.")
        if rel.parts[0] in KEEP:
            continue
        total += info.file_size
        if total > BIGGEST:
            raise Stop("The download is far bigger than a Silhouette Maker release. Nothing was changed.")
        out.append((rel, info))
    return out


def apply(data: bytes, root: Path):
    """Write a release zip over the app in `root`.
    -> (the version here before, the new one or None when this copy is already
    as new, whether requirements.txt changed). Everything is read and checked
    before the first file is written."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise Stop("The download did not arrive whole. Nothing was changed; try again.") from None
    with zf:
        todo = [(rel, zf.read(info)) for rel, info in files_in(zf)]
    by_name = {str(rel): body for rel, body in todo}
    new = version_in(by_name.get("app.py", b"").decode("utf-8", "replace"))
    if not new:
        raise Stop("The download is not a Silhouette Maker release. Nothing was changed.")
    try:
        old = version_in((root / "app.py").read_text(encoding="utf-8"))
    except OSError:
        old = None
    if old and new <= old:
        return old, None, False
    try:
        needs_before = (root / "requirements.txt").read_bytes()
    except OSError:
        needs_before = None
    for rel, body in todo:
        dest = root.joinpath(*rel.parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")  # written beside it, then swapped in whole
        part.write_bytes(body)
        part.replace(dest)
    return old, new, by_name.get("requirements.txt") != needs_before


def app_is_running() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=1):
            return True
    except OSError:
        return False


def download() -> bytes:
    req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "Silhouette-Maker"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read(BIGGEST + 1)
    except (urllib.error.URLError, OSError):
        raise Stop("GitHub could not be reached. Check the internet connection and try again. "
                   "Nothing was changed.") from None
    if len(data) > BIGGEST:
        raise Stop("The download is far bigger than a Silhouette Maker release. Nothing was changed.")
    return data


def main(root: Path) -> int:
    if (root / ".git").exists():
        print("This folder is a git clone. Update it with:  git pull")
        return 1
    if app_is_running():
        print("Silhouette Maker is running. Close its black window first, then run this again.")
        return 1
    print("Looking for the newest version...")
    try:
        old, new, needs_changed = apply(download(), root)
    except Stop as e:
        print(e)
        return 1
    except OSError as e:
        print(f"A file could not be written ({e}). Close anything that has the app's files open and run this again.")
        return 1
    if not new:
        print(f"You already have the newest version ({dotted(old)}).")
        return 0
    if needs_changed:
        print("This version needs newer libraries. Installing them (this can take a few minutes)...")
        ok = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r",
                             str(root / "requirements.txt")], cwd=root).returncode == 0
        if not ok:
            print("The libraries could not be installed. Run setup.bat in this folder, then start the app.")
            return 1
    print(f"Updated{' from ' + dotted(old) if old else ''} to {dotted(new)}. Your photos and silhouettes are untouched.")
    print("Start Silhouette Maker as usual.")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent.parent))
