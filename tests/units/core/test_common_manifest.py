"""core.common.manifest: reading ``unit.toml`` and resolving build inputs in a snapshot.

Regressions: a corrupt ``build.inputs`` index must be rejected with a controlled error instead of
widening the selection to the whole snapshot root, and an unreadable ``unit.toml`` must be a
per-file diagnostic instead of aborting discovery of every unit.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.common.ids import UnitId
from core.common.manifest import UnitSection, build_files, discover, load_manifest
from core.common.result import Failed, Ok
from tests.framework.support import manifest_toml


def unit(patterns: list[str]) -> UnitSection:
    return UnitSection(id=UnitId("pkg.a"), kind="logic", process=["worker"], entry="pkg.a.unit:Unit",
                       build_inputs=patterns)


def write(root: Path, *rels: str) -> None:
    for rel in rels:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n")


def test_a_blank_assets_line_is_rejected_instead_of_selecting_the_whole_root(tmp_path: Path) -> None:
    write(tmp_path, "assets/a.py", "other/b.py")
    directory = tmp_path / "units" / "pkgA"
    directory.mkdir(parents=True)
    (directory / "build.inputs").write_text("units\n\nowner\n")
    with pytest.raises(ValueError, match="invalid build input mount"):
        build_files(tmp_path, directory, unit(["**/*.py"]))


def test_a_blank_owner_line_is_rejected_instead_of_owning_the_whole_root(tmp_path: Path) -> None:
    write(tmp_path, "units/pkgA/a.py", "units/pkgB/b.py")
    directory = tmp_path / "units" / "pkgA"
    (directory / "build.inputs").write_text("units\nassets\n\n")
    with pytest.raises(ValueError, match="invalid build input mount"):
        build_files(tmp_path, directory, unit(["units/**/*.py"]))


def test_a_whitespace_only_entry_is_rejected(tmp_path: Path) -> None:
    write(tmp_path, "units/pkgA/a.py")
    directory = tmp_path / "units" / "pkgA"
    (directory / "build.inputs").write_text("units\nassets\n \n")
    with pytest.raises(ValueError, match="invalid build input mount"):
        build_files(tmp_path, directory, unit(["units/**/*.py"]))


@pytest.mark.parametrize("index", ["/abs\nassets\n", "units\n../up\n", "units\nassets\n../up\n"],
                         ids=["absolute-mount", "parent-assets", "parent-owner"])
def test_absolute_and_parent_entries_are_still_rejected(tmp_path: Path, index: str) -> None:
    directory = tmp_path / "u"
    directory.mkdir()
    (directory / "build.inputs").write_text(index)
    with pytest.raises(ValueError, match="invalid build input mount"):
        build_files(tmp_path, directory, unit(["**/*.py"]))


def test_only_owned_packages_are_selected_from_a_shared_namespace(tmp_path: Path) -> None:
    write(tmp_path, "units/pkgA/a.py", "units/pkgB/b.py", "assets/x.py")
    directory = tmp_path / "units" / "pkgA"
    (directory / "build.inputs").write_text("units\nassets\nunits/pkgA\n")
    assert build_files(tmp_path, directory, unit(["units/**/*.py"])) == {tmp_path / "units" / "pkgA" / "a.py"}


def test_a_two_line_index_parses_without_owners_and_selects_the_assets(tmp_path: Path) -> None:
    write(tmp_path, "assets/a.py", "units/pkgA/u.py")
    directory = tmp_path / "units" / "pkgA"
    (directory / "build.inputs").write_text("units\nassets\n")
    assert build_files(tmp_path, directory, unit(["**/*.py"])) == {tmp_path / "assets" / "a.py"}


@pytest.mark.parametrize("content", ["", "units\n"], ids=["empty", "one-line"])
def test_a_truncated_index_is_rejected_with_a_controlled_error(tmp_path: Path, content: str) -> None:
    directory = tmp_path / "u"
    directory.mkdir()
    (directory / "build.inputs").write_text(content)
    with pytest.raises(ValueError, match="invalid build input index"):
        build_files(tmp_path, directory, unit(["**/*.py"]))


def test_a_non_utf8_manifest_is_a_diagnostic_not_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "unit.toml"
    path.write_bytes(b"\xff\xfe\x00bad")
    r = load_manifest(path)
    assert isinstance(r, Failed)
    assert r.has_code("manifest.invalid")
    assert r.diagnostics[0].subject == str(path)


def test_an_unreadable_manifest_is_a_diagnostic(tmp_path: Path) -> None:
    r = load_manifest(tmp_path / "missing" / "unit.toml")
    assert isinstance(r, Failed)
    assert r.has_code("manifest.invalid")


def test_a_utf8_manifest_with_non_ascii_content_loads(tmp_path: Path) -> None:
    path = tmp_path / "unit.toml"
    path.write_text(manifest_toml("pkg.a", "pkg.a.unit:Unit") + "\n# 单元清单\n", encoding="utf-8")
    r = load_manifest(path)
    assert isinstance(r, Ok)
    assert r.value.id == "pkg.a"


def test_discover_reports_a_bad_file_and_keeps_the_good_units(tmp_path: Path) -> None:
    bad = tmp_path / "bad" / "unit.toml"
    bad.parent.mkdir()
    bad.write_bytes(b"\xff\xfe\x00bad")
    good = tmp_path / "good" / "unit.toml"
    good.parent.mkdir()
    good.write_text(manifest_toml("pkg.a", "pkg.a.unit:Unit"))
    manifests, problems = discover(tmp_path)
    assert [m.id for m in manifests] == ["pkg.a"]
    assert len(problems) == 1
    assert problems[0].code == "manifest.invalid"
    assert problems[0].subject == str(bad)
