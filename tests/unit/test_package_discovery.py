"""Where Kinema looks for ROS packages, and how far.

Two bugs met here, and the second is why the first could not be fixed alone.

`$(find <sibling>)` in a xacro failed outright: xacrodoc resolves the file's own
package and nothing beside it, so a KUKA arm reaching into `kuka_resources` for
its materials never loaded.

The obvious fix -- hand the search a few ancestor directories -- turns package
indexing into a full-disk scan for any description saved somewhere shallow,
because the ancestor list reaches the filesystem root. That does not fail; it
just never returns. So the root has to be bounded, and these are the bounds.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ..conftest import load_addon_module

resolve = load_addon_module("io.resolve")

FIXTURE_WS = Path(__file__).resolve().parents[1] / "fixtures" / "ros_ws"


class TestPackageSearchRoot:
    def test_a_package_resolves_to_its_parent(self):
        """Where siblings live. This is the whole fix in one assertion."""
        xacro = FIXTURE_WS / "fixture_robot" / "urdf" / "arm.urdf.xacro"
        assert resolve.package_search_root(xacro) == FIXTURE_WS

    def test_the_sibling_is_findable_from_there(self):
        xacro = FIXTURE_WS / "fixture_robot" / "urdf" / "arm.urdf.xacro"
        index = resolve._index_packages(resolve.package_search_root(xacro))
        assert "fixture_common" in index
        assert "fixture_robot" in index

    def test_it_stops_at_a_checkout_boundary(self, tmp_path):
        """Above a clone is somebody else's disk."""
        repo = tmp_path / "some_repo"
        (repo / ".git").mkdir(parents=True)
        (repo / "urdf").mkdir()
        robot = repo / "urdf" / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")
        assert resolve.package_search_root(robot) == repo

    def test_a_boundary_wins_over_a_containing_package(self, tmp_path):
        """A repo that is itself one package: its own directory is the root, not
        its parent, which would be wherever the user happened to clone it."""
        repo = tmp_path / "single_package_repo"
        (repo / ".git").mkdir(parents=True)
        (repo / "package.xml").write_text("<package/>", encoding="utf-8")
        (repo / "urdf").mkdir()
        robot = repo / "urdf" / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")
        assert resolve.package_search_root(robot) == repo

    def test_a_loose_file_uses_its_own_directory(self, tmp_path):
        """No package, no repo -- nothing to index, and certainly no reason to
        walk upwards looking."""
        robot = tmp_path / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")
        assert resolve.package_search_root(robot) == tmp_path

    def test_a_package_at_a_drive_root_yields_no_root_at_all(self, monkeypatch,
                                                             tmp_path):
        """A package unpacked at ``C:\\`` does have siblings -- every top-level
        folder on the drive. There is no honest answer, and returning the root
        would hand the caller exactly the full-drive scan this exists to
        prevent, so it returns None instead.

        Faked rather than acted out: creating a package at a real drive root to
        prove this would be a rude test.
        """
        root = Path(tmp_path.anchor)
        monkeypatch.setattr(
            resolve, "is_package_dir", lambda d: d == root / "robot_pkg"
        )
        monkeypatch.setattr(resolve, "_BOUNDARY_MARKERS", ())

        result = resolve.package_search_root(root / "robot_pkg" / "urdf")
        assert result is None

    def test_a_file_sitting_at_a_root_yields_none(self, monkeypatch, tmp_path):
        """A description saved directly at ``C:\\`` has nothing to search but
        the drive.

        With a *real* file, deliberately: the first version of this pointed at a
        ``C:\\robot.urdf`` that was never created, so ``is_file()`` was false,
        the walk started at the file path itself and the assertion never saw a
        root at all.
        """
        robot = tmp_path / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")
        monkeypatch.setattr(resolve, "is_package_dir", lambda d: False)
        monkeypatch.setattr(resolve, "_BOUNDARY_MARKERS", ())
        real_is_root = resolve._is_filesystem_root
        monkeypatch.setattr(
            resolve,
            "_is_filesystem_root",
            lambda d: real_is_root(d) or d == tmp_path,
        )
        assert resolve.package_search_root(robot) is None

    def test_walking_through_a_root_does_not_cancel_the_search(self, monkeypatch,
                                                               tmp_path):
        """Reaching a filesystem root on the way up says nothing about the file.

        On POSIX a loose file two levels down reaches ``/`` well inside the
        depth budget, so refusing there would decline to search the directory
        the file is actually sitting in. This never fired on Windows, where a
        temp path is already six levels deep -- the shape is simulated rather
        than waiting for a Linux CI run to find it.
        """
        directory = tmp_path / "robots"
        directory.mkdir()
        robot = directory / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")

        real_is_root = resolve._is_filesystem_root
        monkeypatch.setattr(
            resolve,
            "_is_filesystem_root",
            lambda d: real_is_root(d) or d == tmp_path.parent,
        )

        assert resolve.package_search_root(robot) == directory

    def test_it_never_returns_a_filesystem_root(self, tmp_path):
        """The bug that made this bounded. A root here means rglob over an
        entire drive: no error, no result, just a hang."""
        candidates = [
            FIXTURE_WS / "fixture_robot" / "urdf" / "arm.urdf.xacro",
            tmp_path / "robot.urdf",
            Path(tmp_path.anchor) / "robot.urdf",
            Path(tmp_path.anchor),
        ]
        for candidate in candidates:
            root = resolve.package_search_root(candidate)
            assert root is None or root != Path(root.anchor), (
                f"{candidate} -> filesystem root"
            )

    def test_a_directory_is_accepted_as_well_as_a_file(self):
        package = FIXTURE_WS / "fixture_robot"
        assert resolve.package_search_root(package) == FIXTURE_WS


class TestFileUris:
    """`file://` shapes, which differ by what sits in the authority.

    xacrodoc turns every `package://` into `file://<abs>` when it renders, so on
    Windows this is the path every mesh in every xacro robot takes.
    """

    def resolve_one(self, tmp_path, uri):
        robot = tmp_path / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")
        return resolve.make_mesh_resolver(robot)(uri)

    @pytest.mark.skipif(os.name != "nt", reason="drive letters are a Windows shape")
    @pytest.mark.parametrize("style", ["native", "posix"])
    def test_a_windows_path_in_the_authority(self, tmp_path, style):
        """xacrodoc's output, in both spellings it produces.

        The drive letter lands in the authority either way, and the split
        differs:

            file://C:\\pkg\\mesh.stl   netloc='C:\\pkg\\mesh.stl'  path=''
            file://C:/pkg/mesh.stl     netloc='C:'  path='/pkg/mesh.stl'

        Which appears depends on how the package was registered -- ``look_in``
        keeps the native path, ``update_package_cache`` normalises through
        ``as_posix``. Reading ``path`` alone handled neither: empty for the
        first, drive silently dropped from the second.
        """
        mesh = tmp_path / "meshes" / "base.stl"
        mesh.parent.mkdir()
        mesh.write_text("solid", encoding="utf-8")

        raw = mesh.as_posix() if style == "posix" else str(mesh)
        got = self.resolve_one(tmp_path, f"file://{raw}")
        assert Path(got) == mesh

    def test_a_well_formed_uri_still_works(self, tmp_path):
        mesh = tmp_path / "meshes" / "base.stl"
        mesh.parent.mkdir()
        mesh.write_text("solid", encoding="utf-8")
        got = self.resolve_one(tmp_path, mesh.as_uri())
        assert Path(got) == mesh

    def test_localhost_is_equivalent_to_no_authority(self, tmp_path):
        got = self.resolve_one(tmp_path, "file://localhost/tmp/mesh.stl")
        assert not str(got).lower().startswith("//localhost")
        assert "localhost" not in str(got)

    @pytest.mark.skipif(os.name != "nt", reason="UNC paths are a Windows shape")
    def test_a_real_authority_stays_a_unc_path(self, tmp_path):
        """`file://server/share/x` is `\\\\server\\share\\x`. Folding the
        authority into the path without the leading slashes would silently make
        it relative."""
        got = self.resolve_one(tmp_path, "file://server/share/mesh.stl")
        assert Path(got).as_posix().startswith("//server/share"), got


class TestIndexing:
    def test_indexing_is_bounded_to_the_root(self, tmp_path):
        """Packages outside the root must not appear, however near they are."""
        inside = tmp_path / "ws" / "pkg_inside"
        outside = tmp_path / "pkg_outside"
        for directory in (inside, outside):
            directory.mkdir(parents=True)
            (directory / "package.xml").write_text("<package/>", encoding="utf-8")

        index = resolve._index_packages(tmp_path / "ws")
        assert "pkg_inside" in index
        assert "pkg_outside" not in index

    def test_a_missing_root_is_not_an_error(self, tmp_path):
        assert resolve._index_packages(tmp_path / "nope") == {}


class TestMeshResolverStillWorks:
    """The resolver is the other caller of the bounded root, and the one that
    was silently exposed: it is lazy, so the drive scan only started once a
    package:// mesh needed resolving."""

    def test_it_resolves_across_sibling_packages(self):
        xacro = FIXTURE_WS / "fixture_robot" / "urdf" / "arm.urdf.xacro"
        resolver = resolve.make_mesh_resolver(xacro)
        found = resolver("package://fixture_common/urdf/common_materials.xacro")
        assert Path(found).is_file(), found

    def test_a_filesystem_root_among_the_extras_is_skipped(self, tmp_path,
                                                           monkeypatch):
        """The preference accepts any directory, which is a way to hand the
        indexer a whole drive after all the trouble taken to bound the automatic
        root -- and now on the main thread, since the import blocks. Browsing to
        C:\\ in the path picker must not produce an add-on that never returns.
        """
        robot = tmp_path / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")

        scanned = []
        real_index = resolve._index_packages
        monkeypatch.setattr(
            resolve,
            "_index_packages",
            lambda root: (scanned.append(root), real_index(root))[1],
        )

        root = Path(tmp_path.anchor)
        resolve.package_map(robot, extra_search_paths=[root])
        assert root not in scanned, f"indexed the filesystem root {root}"

    def test_a_normal_extra_path_is_still_scanned(self, tmp_path):
        extra = tmp_path / "elsewhere" / "extra_pkg"
        extra.mkdir(parents=True)
        (extra / "package.xml").write_text("<package/>", encoding="utf-8")
        robot = tmp_path / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")

        found = resolve.package_map(
            robot, extra_search_paths=[tmp_path / "elsewhere"]
        )
        assert found.get("extra_pkg") == extra

    def test_extra_search_paths_are_still_honoured(self, tmp_path):
        """Explicit caller-supplied roots are scanned even though the automatic
        one is now a single directory."""
        extra_pkg = tmp_path / "elsewhere" / "extra_pkg"
        (extra_pkg / "meshes").mkdir(parents=True)
        (extra_pkg / "package.xml").write_text("<package/>", encoding="utf-8")
        mesh = extra_pkg / "meshes" / "part.dae"
        mesh.write_text("<COLLADA/>", encoding="utf-8")

        robot = tmp_path / "robot.urdf"
        robot.write_text("<robot name='r'/>", encoding="utf-8")

        resolver = resolve.make_mesh_resolver(
            robot, extra_search_paths=[tmp_path / "elsewhere"]
        )
        assert Path(resolver("package://extra_pkg/meshes/part.dae")) == mesh


@pytest.mark.parametrize("depth", [1, 3, 6, 9])
def test_search_root_is_cheap_at_any_depth(tmp_path, depth):
    """Not a timing test -- a shape test. The failure mode was a root returned
    from a deep walk, and it costs nothing to assert the walk terminates
    somewhere sane regardless of how deep the file sits."""
    directory = tmp_path
    for level in range(depth):
        directory = directory / f"level_{level}"
    directory.mkdir(parents=True)
    robot = directory / "robot.urdf"
    robot.write_text("<robot name='r'/>", encoding="utf-8")

    root = resolve.package_search_root(robot)
    assert root is not None, (
        "a file nested under a temp directory has a perfectly good directory to "
        "search; walking past the filesystem root on the way must not cancel it"
    )
    assert root != Path(root.anchor)
    assert tmp_path in root.parents or root == tmp_path or root == directory



def test_missing_mesh_never_searches_by_basename(tmp_path, monkeypatch):
    robot = tmp_path / "robot.urdf"
    robot.touch()
    other = tmp_path / "other"
    other.mkdir()
    (other / "link.stl").touch()
    resolver = resolve.make_mesh_resolver(robot)
    monkeypatch.setattr(Path, "rglob", lambda *args: pytest.fail("unexpected tree scan"))
    for name in ("link.stl", "missing.stl"):
        assert Path(resolver(name)) == tmp_path / name
    assert Path(resolver("other/link.stl")) == other / "link.stl"
