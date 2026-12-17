"""Importing an entry from a Catalog Folder (#105): what is read, where its
packages and meshes are found, and why an entry can't be imported."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ..conftest import (
    FIXTURE_DIR,
    add_common_entry,
    catalog_clone,
    load_addon_module,
    uncloned,
)

folder = load_addon_module("catalog.folder")
source = load_addon_module("catalog.source")
loader = load_addon_module("io.loader")
resolve = load_addon_module("io.resolve")


@pytest.fixture
def clone(tmp_path) -> Path:
    return catalog_clone(tmp_path)


def _entry(root: Path, key: str):
    entry = folder.load(root).get(key)
    assert entry is not None, key
    return entry


def _rewrite(root: Path, key: str, **fields) -> None:
    """Change fields of one entry in ``root``'s index."""
    import json

    index = root / "catalog.json"
    data = json.loads(index.read_text(encoding="utf-8"))
    (record,) = [record for record in data["entries"] if record["id"] == key]
    record.update(fields)
    # Longer by a field's worth at least, so the cached load is read again.
    data["generated_from"] = data.get("generated_from", "") + " rewritten"
    index.write_text(json.dumps(data), encoding="utf-8")
    assert all(getattr(_entry(root, key), name) == value for name, value in fields.items())


def _link(link: Path, target: Path, kind: str) -> None:
    """Make ``link`` lead to ``target``: a symbolic link, or a Windows junction,
    which only a directory can be. Skips where neither can be made."""
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        if kind == "junction":
            if os.name != "nt" or not target.is_dir():
                pytest.skip("junctions are Windows directories")
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip(f"a {kind} can't be made here")


@pytest.fixture
def elsewhere(tmp_path, clone) -> Path:
    """A copy of the tool's repository outside the catalog."""
    import shutil

    outside = tmp_path / "elsewhere"
    shutil.copytree(clone / "src" / "tool_repo", outside)
    assert not outside.resolve().is_relative_to(clone.resolve())
    return outside


LINKS = ["symlink", "junction"]


class TestImportable:
    def test_an_entry_is_its_description_file(self, clone):
        found = source.importable(_entry(clone, "fixture_arm"))
        assert not found.problem
        assert found.path == clone / "src/robot_repo/fixture_robot/urdf/arm.urdf.xacro"
        assert found.xacro_args == ""

    def test_with_the_arguments_its_entry_names(self, clone):
        found = source.importable(_entry(clone, "fixture_named"))
        assert found.xacro_args == "name:=fixture_named segment_length:=0.25"

    def test_a_submodule_not_cloned_says_so_and_how_to(self, clone):
        found = source.importable(_entry(clone, "fixture_absent"))
        assert found.problem == "Fixture Absent: src/absent_repo isn't cloned"
        assert found.command.startswith(f'git -C "{clone.as_posix()}" ')
        assert found.command.endswith("submodule update --init -- src/absent_repo")
        # Anonymous HTTPS, as kinema_catalog's launcher clones: .gitmodules names
        # SSH URLs.
        assert 'url."https://github.com/".insteadOf=git@github.com:' in found.command

    def test_a_submodule_with_no_directory_isnt_cloned_either(self, clone):
        (clone / "src" / "absent_repo").rmdir()
        assert source.importable(_entry(clone, "fixture_absent")).problem.endswith(
            "isn't cloned"
        )

    def test_an_unpacked_zip_has_nothing_to_clone_with(self, tmp_path):
        root = catalog_clone(tmp_path, git=False)
        found = source.importable(_entry(root, "fixture_absent"))
        assert found.problem == f"Fixture Absent: src/absent_repo isn't in {root}"
        assert found.command == ""

    def test_a_package_from_another_submodule_isnt_asked_for_first(self, clone):
        """Only the import knows what a description needs: the package may be
        in the Package Search Paths, or named only where the render doesn't go."""
        add_common_entry(clone)
        assert not source.importable(_entry(clone, "fixture_arm")).problem

    def test_a_file_the_submodule_doesnt_have(self, clone):
        (clone / "src/tool_repo/urdf/tool.urdf").unlink()
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem == "Fixture Tool: no src/tool_repo/urdf/tool.urdf"

    @pytest.mark.parametrize(
        "submodule",
        [
            "absent; echo unexpected #", "absent && calc", "$(calc)", "a b", "a%PATH%",
            "absent\n", "absent\ncalc",
        ],
    )
    def test_a_submodule_a_shell_would_read_more_into_has_no_command(
        self, clone, submodule, monkeypatch
    ):
        """The command is pasted into a shell: one the catalog names is never
        anything but git's. Not cloned, whatever the system makes of the name:
        Windows refuses one with a newline before it is looked for."""
        _rewrite(clone, "fixture_absent", submodule=submodule)
        monkeypatch.setattr(source, "_has_files", lambda directory: False)
        found = source.importable(_entry(clone, "fixture_absent"))
        assert found.problem.endswith("isn't cloned")
        assert found.command == ""

    @pytest.mark.parametrize(
        "name",
        [
            "cat$HOME", "cat`x`", 'cat"x', "cat%x%", "cat!x", "cat\\", "cat\n",
            # PowerShell's double quotes, as well as its ASCII one.
            "cat\u201c; calc; #", "cat\u201d; calc; #", "cat\u201e; calc; #",
        ],
    )
    def test_nor_a_catalog_in_a_directory_a_shell_would_expand(self, tmp_path, name):
        if os.name == "nt" and "\\" in name:
            pytest.skip("a backslash separates directories on Windows")
        directory = tmp_path / name
        try:
            directory.mkdir()
        except OSError:
            pytest.skip(f"{name} can't be a directory's name here")
        found = source.importable(_entry(catalog_clone(directory), "fixture_absent"))
        assert found.problem.endswith("isn't cloned")
        assert found.command == ""

    def test_a_directory_with_spaces_has_its_command(self, tmp_path):
        directory = tmp_path / "my catalogs (2)"
        directory.mkdir()
        root = catalog_clone(directory)
        found = source.importable(_entry(root, "fixture_absent"))
        assert found.command.startswith(f'git -C "{root.as_posix()}" ')

    @pytest.mark.skipif(os.name != "nt", reason="a drive's top is Windows'")
    def test_a_catalog_at_a_drives_top_has_no_backslash_to_escape_its_quote(
        self, clone, monkeypatch
    ):
        """``"C:\\"`` is an unclosed quote in bash: the directory is written as
        git takes it everywhere, with forward slashes."""
        import dataclasses

        top = Path("C:\\")
        entry = dataclasses.replace(_entry(clone, "fixture_absent"), root=top)
        real = Path.exists
        monkeypatch.setattr(Path, "exists", lambda self: self == top / ".git" or real(self))
        monkeypatch.setattr(source, "_has_files", lambda directory: False)
        found = source.importable(entry)
        assert found.command.startswith('git -C "C:/" ')
        assert "\\" not in found.command

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("entry", "/etc/robot.urdf"),
            ("entry", "C:/robots/robot.urdf"),
            ("entry", "../elsewhere/robot.urdf"),
            ("entry", "src/tool_repo/../../../robot.urdf"),
            ("mesh_base", "/etc"),
            ("mesh_base", ".."),
            ("submodule", "../../elsewhere"),
        ],
    )
    def test_a_path_outside_the_catalog_isnt_followed(self, clone, field, value):
        _rewrite(clone, "fixture_tool", **{field: value})
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem == f"Fixture Tool: its {field} {value} is outside the catalog"

    def test_an_entry_through_a_link_out_of_the_catalog_isnt_followed(self, clone, elsewhere):
        _link(clone / "descriptions" / "tool.urdf", elsewhere / "urdf/tool.urdf", "symlink")
        _rewrite(clone, "fixture_tool", entry="descriptions/tool.urdf")
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem == (
            "Fixture Tool: its entry descriptions/tool.urdf leads outside the catalog "
            "through a link"
        )

    @pytest.mark.parametrize("kind", LINKS)
    def test_an_entry_in_a_linked_directory_out_of_the_catalog_isnt_followed(
        self, clone, elsewhere, kind
    ):
        _link(clone / "descriptions", elsewhere, kind)
        _rewrite(clone, "fixture_tool", entry="descriptions/urdf/tool.urdf")
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem == (
            "Fixture Tool: its entry descriptions/urdf/tool.urdf leads outside the catalog "
            "through a link"
        )

    @pytest.mark.parametrize("kind", LINKS)
    def test_a_mesh_base_through_a_link_out_of_the_catalog_isnt_followed(
        self, clone, elsewhere, kind
    ):
        _link(clone / "meshes_elsewhere", elsewhere, kind)
        _rewrite(clone, "fixture_tool", mesh_base="meshes_elsewhere")
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem == (
            "Fixture Tool: its mesh_base meshes_elsewhere leads outside the catalog "
            "through a link"
        )

    @pytest.mark.parametrize("kind", LINKS)
    def test_a_submodule_linked_out_of_the_catalog_isnt_followed(
        self, clone, elsewhere, kind
    ):
        _link(clone / "src" / "linked_repo", elsewhere, kind)
        _rewrite(
            clone, "fixture_tool", submodule="linked_repo", entry="src/linked_repo/urdf/tool.urdf",
            mesh_base="src/linked_repo",
        )
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem == (
            "Fixture Tool: its submodule linked_repo leads outside the catalog through a link"
        )

    @pytest.mark.parametrize("kind", LINKS)
    def test_a_link_that_stays_in_the_catalog_is_followed(self, clone, kind):
        _link(clone / "src" / "linked_repo", clone / "src" / "tool_repo", kind)
        _rewrite(
            clone, "fixture_tool", submodule="linked_repo", entry="src/linked_repo/urdf/tool.urdf",
            mesh_base="src/linked_repo",
        )
        found = source.importable(_entry(clone, "fixture_tool"))
        assert not found.problem
        assert found.path == clone / "src/linked_repo/urdf/tool.urdf"

    def test_links_in_a_loop_lead_to_no_file(self, clone):
        _link(clone / "loop_a", clone / "loop_b", "symlink")
        _link(clone / "loop_b", clone / "loop_a", "symlink")
        _rewrite(clone, "fixture_tool", entry="loop_a/tool.urdf")
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem == "Fixture Tool: no loop_a/tool.urdf"

    def test_a_path_that_cant_be_resolved_isnt_followed(self, clone, monkeypatch):
        """As one with a NUL in it, on Linux or macOS, where lstat refuses it."""
        _rewrite(clone, "fixture_tool", entry="src/tool_repo/urdf/to\x00ol.urdf")
        real = Path.resolve

        def resolve(self, strict=False):
            if "\x00" in str(self):
                raise ValueError("embedded null byte")
            return real(self, strict)

        monkeypatch.setattr(Path, "resolve", resolve)
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem.startswith("Fixture Tool: its entry src/tool_repo/urdf/to")
        assert found.problem.endswith("leads outside the catalog through a link")

    def test_a_catalog_reached_through_a_link_is_still_inside_itself(self, clone, tmp_path):
        _link(tmp_path / "linked_catalog", clone, "symlink")
        found = source.importable(_entry(tmp_path / "linked_catalog", "fixture_tool"))
        assert not found.problem

    def test_a_submodule_that_cant_be_looked_into_isnt_called_uncloned(
        self, clone, monkeypatch
    ):
        unreadable = clone / "src" / "tool_repo"
        real = Path.iterdir

        def iterdir(self):
            if self == unreadable:
                raise PermissionError(13, "Access is denied", str(self))
            return real(self)

        monkeypatch.setattr(Path, "iterdir", iterdir)
        found = source.importable(_entry(clone, "fixture_tool"))
        assert found.problem.startswith("Fixture Tool: src/tool_repo can't be read: ")
        assert "Access is denied" in found.problem
        assert found.command == ""


class TestUnresolved:
    """TurtleBot 4 includes Create 3's description, from another submodule:
    cloning its own isn't enough. Once the import has failed for the package,
    the index names its submodule through an entry whose path goes through it."""

    @staticmethod
    def _failed(root: Path):
        """fixture_arm, and the error its import fails with."""
        entry = _entry(root, "fixture_arm")
        error = loader.load_file(entry.path).error
        assert "fixture_common" in error
        return entry, error

    def test_names_the_submodule_and_the_command_to_clone_it(self, clone):
        add_common_entry(clone)
        found = source.unresolved(*self._failed(clone))
        assert found.problem == (
            "Fixture Arm: src/common_repo, for fixture_common, isn't cloned"
        )
        assert found.command.endswith("submodule update --init -- src/common_repo")

    def test_a_package_no_entry_places_is_left_to_the_import(self, clone):
        uncloned(clone, "common_repo")
        assert source.unresolved(*self._failed(clone)) is None

    def test_a_package_from_a_cloned_submodule_isnt_called_missing(self, clone):
        add_common_entry(clone, cloned=True)
        entry = _entry(clone, "fixture_arm")
        assert source.unresolved(entry, "Package not found: fixture_common") is None

    @pytest.mark.parametrize("kind", LINKS)
    def test_a_submodule_linked_out_of_the_catalog_isnt_looked_into(
        self, clone, tmp_path, kind, monkeypatch
    ):
        add_common_entry(clone)
        (clone / "src" / "common_repo").rmdir()
        outside = tmp_path / "empty_elsewhere"
        outside.mkdir()
        _link(clone / "src" / "common_repo", outside, kind)
        entry, error = self._failed(clone)
        looked = []
        real = Path.iterdir

        def iterdir(self):
            looked.append(self)
            return real(self)

        monkeypatch.setattr(Path, "iterdir", iterdir)
        assert source.unresolved(entry, error) is None
        assert clone / "src" / "common_repo" not in looked

    def test_another_failure_is_left_to_the_import(self, clone):
        add_common_entry(clone)
        entry = _entry(clone, "fixture_arm")
        assert source.unresolved(entry, "Could not parse arm.urdf.xacro: no robot") is None

    def test_in_an_unpacked_zip_it_names_what_is_missing(self, tmp_path):
        root = catalog_clone(tmp_path, git=False)
        add_common_entry(root)
        found = source.unresolved(*self._failed(root))
        assert found.problem == (
            f"Fixture Arm: src/common_repo, for fixture_common, isn't in {root}"
        )
        assert found.command == ""


class TestContaining:
    def test_an_entrys_file_is_in_its_catalog(self, clone):
        path = clone / "src/robot_repo/fixture_robot/urdf/arm.urdf.xacro"
        root, entry = folder.containing(path)
        assert root == clone.resolve()
        assert entry.id == "fixture_arm"

    def test_a_file_no_entry_names_is_still_in_the_catalog(self, clone):
        path = clone / "src/common_repo/fixture_common/urdf/common_materials.xacro"
        assert folder.containing(path) == (clone.resolve(), None)

    def test_a_file_in_no_catalog(self):
        assert folder.containing(FIXTURE_DIR / "arm6.urdf") is None

    def test_a_catalog_json_that_isnt_an_index_is_passed_over(self, clone):
        (clone / "src" / "robot_repo" / "catalog.json").write_text("{}", encoding="utf-8")
        path = clone / "src/robot_repo/fixture_robot/urdf/arm.urdf.xacro"
        assert folder.containing(path)[1].id == "fixture_arm"

    def test_an_entry_that_is_a_link_is_found_through_it(self, clone):
        """Its file resolves elsewhere in the catalog: the entry is still found,
        and with it the entry's mesh_base."""
        link = clone / "descriptions" / "tool.urdf"
        link.parent.mkdir()
        try:
            link.symlink_to(clone / "src/tool_repo/urdf/tool.urdf")
        except OSError:
            pytest.skip("symbolic links can't be made here")
        _rewrite(clone, "fixture_tool", entry="descriptions/tool.urdf")
        assert folder.containing(link)[1].id == "fixture_tool"
        assert resolve.mesh_base(link) == clone.resolve() / "src/tool_repo"


class TestWithin:
    @pytest.mark.parametrize(
        "path", ["src/a/b.urdf", "", ".", "src/a/../b.urdf", "descriptions/x.xacro"]
    )
    def test_inside(self, path):
        assert folder.within(path)

    @pytest.mark.parametrize(
        "path",
        ["/etc/x.urdf", "C:/x.urdf", "C:x.urdf", "\\\\server\\share\\x.urdf", "..", "a/../../x"],
    )
    def test_outside(self, path):
        assert not folder.within(path)


class TestPackages:
    def test_a_package_in_another_submodule_is_found(self, clone):
        """fixture_arm includes fixture_common, from common_repo: past the top of
        its own submodule."""
        result = loader.load_file(_entry(clone, "fixture_arm").path)
        assert result.error is None, result.error
        assert {"base_link", "link_1", "link_2"} <= set(result.model.links)

    def test_the_whole_src_is_searched(self, clone):
        path = clone / "src/robot_repo/fixture_robot/urdf/arm.urdf.xacro"
        assert resolve.catalog_sources(path) == [(clone / "src").resolve()]
        assert "fixture_common" in resolve.package_map(path)

    def test_not_twice_where_the_files_own_search_covers_it(self, clone):
        """A wrapper kept at the catalog's top, outside src/, is searched from the
        clone's top already."""
        wrapper = clone / "descriptions" / "wrapper.urdf"
        wrapper.parent.mkdir()
        wrapper.write_text("<robot name='w'/>", encoding="utf-8")
        assert resolve.package_search_root(wrapper) == clone.resolve()
        assert resolve.catalog_sources(wrapper, clone) == []

    def test_outside_a_catalog_nothing_is_added(self):
        assert resolve.catalog_sources(FIXTURE_DIR / "arm6.urdf") == []

    def test_the_entrys_arguments_reach_the_render(self, clone):
        entry = _entry(clone, "fixture_named")
        result = loader.load_file(entry.path, xacro_args=dict(entry.args))
        assert result.error is None, result.error
        assert result.model.name == "fixture_named"


class TestMeshBase:
    def test_a_relative_mesh_starts_at_the_entrys_mesh_base(self, clone):
        result = loader.load_file(_entry(clone, "fixture_tool").path)
        assert result.error is None, result.error
        (visual,) = result.model.links["tool_base"].visuals
        assert Path(visual.mesh_path) == (clone / "src/tool_repo/meshes/part.stl").resolve()
        assert Path(visual.mesh_path).is_file()

    def test_without_one_it_starts_at_the_file(self, clone):
        path = clone / "src/robot_repo/fixture_robot/urdf/arm.urdf.xacro"
        assert resolve.mesh_base(path) is None
        resolver = resolve.make_mesh_resolver(path)
        assert Path(resolver("meshes/x.stl")) == path.resolve().parent / "meshes" / "x.stl"

    def test_an_empty_mesh_base_is_the_catalogs_top(self, clone):
        _rewrite(clone, "fixture_tool", mesh_base="")
        assert resolve.mesh_base(clone / "src/tool_repo/urdf/tool.urdf") == clone.resolve()

    def test_one_outside_the_catalog_isnt_followed(self, clone):
        _rewrite(clone, "fixture_tool", mesh_base="../..")
        assert resolve.mesh_base(clone / "src/tool_repo/urdf/tool.urdf") is None

    def test_a_file_no_entry_names_has_none(self, clone):
        path = clone / "src/common_repo/fixture_common/urdf/common_materials.xacro"
        assert resolve.mesh_base(path) is None

    @pytest.mark.parametrize("kind", LINKS)
    def test_one_through_a_link_out_of_the_catalog_isnt_followed(self, clone, elsewhere, kind):
        _link(clone / "meshes_elsewhere", elsewhere, kind)
        _rewrite(clone, "fixture_tool", mesh_base="meshes_elsewhere")
        assert resolve.mesh_base(clone / "src/tool_repo/urdf/tool.urdf") is None

    @pytest.mark.parametrize("kind", LINKS)
    def test_one_through_a_link_inside_the_catalog_is_followed(self, clone, kind):
        _link(clone / "meshes_here", clone / "src" / "tool_repo", kind)
        _rewrite(clone, "fixture_tool", mesh_base="meshes_here")
        assert resolve.mesh_base(clone / "src/tool_repo/urdf/tool.urdf") == (
            clone.resolve() / "meshes_here"
        )

    @pytest.mark.parametrize("mesh_base, kept", [("src/tool_repo", True), ("", False)])
    def test_an_entry_naming_a_listed_file_keeps_its_mesh_base(self, clone, mesh_base, kept):
        """Meshes are found from the file's place, so one file has one mesh_base:
        an entry naming it with another is left out and named. This one sorts
        first, and would be the one found if it were listed."""
        import json

        index = clone / "catalog.json"
        data = json.loads(index.read_text(encoding="utf-8"))
        (tool,) = [record for record in data["entries"] if record["id"] == "fixture_tool"]
        data["entries"].append(
            dict(tool, id="another_tool", maker="Another", mesh_base=mesh_base)
        )
        index.write_text(json.dumps(data), encoding="utf-8")

        found = folder.load(clone)
        assert (found.get("another_tool") is not None) == kept
        assert any("another_tool names fixture_tool's file" in p for p in found.problems) != kept
        assert resolve.mesh_base(clone / "src/tool_repo/urdf/tool.urdf") == (
            clone / "src/tool_repo"
        ).resolve()
