"""The in-place updater (tools/update.py), fed zips made here. Nothing is downloaded."""
import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("update", Path(__file__).resolve().parent.parent / "tools" / "update.py")
update = importlib.util.module_from_spec(spec)
spec.loader.exec_module(update)


def release(version="0.9.0", extra=None, needs="flask\n"):
    files = {"Silhouette-Maker/app.py": f'__version__ = "{version}"\n',
             "Silhouette-Maker/requirements.txt": needs,
             "Silhouette-Maker/static/app.js": "// new page\n",
             "Silhouette-Maker/tools/update.py": "# new updater\n", **(extra or {})}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, body in files.items():
            z.writestr(name, body)
    return buf.getvalue()


@pytest.fixture
def copy(tmp_path):
    """An installed 0.8.0 with a photo and a library in it."""
    (tmp_path / "app.py").write_text('__version__ = "0.8.0"\n', encoding="utf-8")
    (tmp_path / "requirements.txt").write_bytes(b"flask\n")
    for name in ("data/abc/photo.jpg", ".venv/lib.txt", "static/app.js"):
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("mine", encoding="utf-8")
    return tmp_path


def test_a_newer_release_replaces_the_app_and_keeps_photos_and_libraries(copy):
    assert update.apply(release(), copy) == ((0, 8, 0), (0, 9, 0), False)
    assert update.version_in((copy / "app.py").read_text(encoding="utf-8")) == (0, 9, 0)
    assert (copy / "static/app.js").read_text(encoding="utf-8") == "// new page\n"
    assert (copy / "tools/update.py").exists()  # a folder this copy did not have yet
    assert (copy / "data/abc/photo.jpg").read_text(encoding="utf-8") == "mine"
    assert (copy / ".venv/lib.txt").read_text(encoding="utf-8") == "mine"
    assert not list(copy.rglob("*.part"))


@pytest.mark.parametrize("version", ["0.8.0", "0.7.9"])
def test_the_same_or_an_older_release_changes_nothing(copy, version):
    assert update.apply(release(version), copy) == ((0, 8, 0), None, False)
    assert (copy / "static/app.js").read_text(encoding="utf-8") == "mine"


def test_versions_compare_by_number(copy):
    assert update.apply(release("0.10.0"), copy)[1] == (0, 10, 0)


def test_changed_requirements_are_reported(copy):
    assert update.apply(release(needs="flask>=4\n"), copy)[2] is True


def test_a_zip_can_never_write_into_data_or_the_libraries(copy):
    data = release(extra={"Silhouette-Maker/data/abc/photo.jpg": "theirs", "Silhouette-Maker/.venv/lib.txt": "theirs",
                          "Silhouette-Maker/.python/python.exe": "theirs"})
    update.apply(data, copy)
    assert not (copy / ".python").exists()                       # the app's own Python is never a zip's to write
    assert (copy / "data/abc/photo.jpg").read_text(encoding="utf-8") == "mine"
    assert (copy / ".venv/lib.txt").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("name", ["evil.txt", "Silhouette-Maker/../evil.txt", "Silhouette-Maker/a/../../evil.txt",
                                  "/evil.txt", "Silhouette-Maker/C:/evil.txt", "Other/app.py"])
def test_a_zip_reaching_outside_the_app_folder_is_refused_whole(copy, name):
    with pytest.raises(update.Stop):
        update.apply(release(extra={name: "x"}), copy)
    assert (copy / "static/app.js").read_text(encoding="utf-8") == "mine"  # not even the good files
    assert not (copy.parent / "evil.txt").exists()


@pytest.mark.parametrize("data", [b"not a zip", release(extra={"Silhouette-Maker/app.py": "print('hello')\n"})])
def test_a_download_that_is_not_a_release_is_refused(copy, data):
    with pytest.raises(update.Stop):
        update.apply(data, copy)
    assert (copy / "static/app.js").read_text(encoding="utf-8") == "mine"


def test_a_git_clone_and_a_running_app_are_left_alone(copy, monkeypatch, capsys):
    monkeypatch.setattr(update, "download", lambda: pytest.fail("nothing may be downloaded"))
    monkeypatch.setattr(update, "app_is_running", lambda: True)
    assert update.main(copy) == 1 and "running" in capsys.readouterr().out
    (copy / ".git").mkdir()
    assert update.main(copy) == 1 and "git pull" in capsys.readouterr().out


def test_the_whole_run_with_a_stand_in_download(copy, monkeypatch, capsys):
    monkeypatch.setattr(update, "app_is_running", lambda: False)
    monkeypatch.setattr(update, "download", release)
    assert update.main(copy) == 0 and "Updated from 0.8.0 to 0.9.0" in capsys.readouterr().out
    assert update.main(copy) == 0 and "already have the newest version (0.9.0)" in capsys.readouterr().out
