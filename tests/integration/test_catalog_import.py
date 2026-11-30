"""Importing from a Catalog Folder, in Blender (#105): a pick from the search
is a rig, and the folder can be added to the Asset Browser."""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

import pytest

pytest.importorskip("bpy")

import bpy  # noqa: E402

from ..conftest import (  # noqa: E402
    FIXTURE_DIR,
    add_common_entry,
    catalog_clone,
    load_addon_module,
)

builder = load_addon_module("rig.builder")
import_robot = load_addon_module("ops.import_robot")


@pytest.fixture
def props(addon, clean_scene):
    kinema = bpy.context.scene.kinema
    before = {name: getattr(kinema, name) for name in import_robot.SETTING_NAMES}
    kinema.catalog_pick = ""
    kinema.catalog_pick_folder = ""
    yield kinema
    # Read again: an undo in the test leaves the scene a new one.
    kinema = bpy.context.scene.kinema
    for name, value in before.items():
        setattr(kinema, name, value)
    kinema.catalog_pick = ""
    kinema.catalog_pick_folder = ""


@pytest.fixture
def preferences(addon, props):
    found = importlib.import_module(f"{addon.__name__}.prefs").get_prefs()
    before = found.catalog_folder
    yield found
    found.catalog_folder = before


@pytest.fixture
def search_paths(preferences):
    """The preferences' Package Search Paths, emptied of any added here."""
    found = preferences.search_paths
    before = len(found)
    yield found
    while len(found) > before:
        found.remove(len(found) - 1)


@pytest.fixture
def clone(preferences, tmp_path) -> Path:
    root = catalog_clone(tmp_path)
    preferences.catalog_folder = str(root)
    return root


def _rigs() -> list:
    return [
        obj for obj in bpy.context.scene.objects
        if obj.type == "ARMATURE" and builder.PROP_SOURCE in obj
    ]


class TestPick:
    def test_a_pick_is_a_rig(self, clone):
        """The search's two clicks: open it, and pick."""
        assert bpy.ops.kinema.browse_catalog(robot_key="fixture_arm") == {"FINISHED"}
        (rig,) = _rigs()
        assert Path(rig[builder.PROP_SOURCE]) == (
            clone / "src/robot_repo/fixture_robot/urdf/arm.urdf.xacro"
        )

    def test_the_solver_reloads_it_with_no_folder_set(self, clone, preferences):
        """Its packages are found from the file's place, not the preferences:
        fixture_arm needs one from another submodule."""
        manager = load_addon_module("solver.manager")
        bpy.ops.kinema.browse_catalog(robot_key="fixture_arm")
        (rig,) = _rigs()
        preferences.catalog_folder = ""
        urdf = manager._load_source_urdf(rig)
        assert {"joint_1", "joint_2"} <= {joint.name for joint in urdf.robot.joints}

    def test_with_the_arguments_its_entry_names(self, clone, props):
        """Not the sidebar's, which are for a file imported by hand; and kept on
        the rig, for the reload."""
        props.xacro_args = "name:=not_this"
        bpy.ops.kinema.browse_catalog(robot_key="fixture_named")
        (rig,) = _rigs()
        assert rig[builder.PROP_ROBOT_NAME] == "fixture_named"
        assert rig[builder.PROP_XACRO_ARGS] == "name:=fixture_named segment_length:=0.25"

    def test_with_the_sidebars_import_options(self, clone, props):
        props.create_tcp = False
        bpy.ops.kinema.browse_catalog(robot_key="fixture_arm")
        (rig,) = _rigs()
        assert not rig.get(builder.PROP_TCP_BONE)

    def test_an_end_effector_comes_with_its_mesh(self, clone):
        """Named relative to its repository's top, as its mesh_base says."""
        bpy.ops.kinema.browse_catalog(robot_key="fixture_tool")
        (rig,) = _rigs()
        meshes = [obj for obj in rig.children_recursive if obj.type == "MESH"]
        assert meshes
        assert all(obj.data.vertices for obj in meshes)

    def test_a_submodule_not_cloned_says_how_to_clone_it(self, clone, props):
        with pytest.raises(
            RuntimeError,
            match="src/absent_repo isn't cloned: the command to clone it is on the clipboard",
        ):
            bpy.ops.kinema.browse_catalog(robot_key="fixture_absent")
        assert not _rigs()
        # Still the pick, to import once cloned.
        assert import_robot.picked_entry(bpy.context).id == "fixture_absent"

    def test_a_package_in_another_submodule_not_cloned_says_which(self, clone):
        """As TurtleBot 4 needs create3_sim: the import fails, and the pick says
        which submodule to clone, as for its own."""
        add_common_entry(clone)
        with pytest.raises(
            RuntimeError,
            match=(
                "Fixture Arm: src/common_repo, for fixture_common, isn't cloned: "
                "the command to clone it is on the clipboard"
            ),
        ):
            bpy.ops.kinema.browse_catalog(robot_key="fixture_arm")
        assert not _rigs()

    def test_a_package_in_the_search_paths_needs_no_clone(
        self, clone, search_paths, tmp_path
    ):
        add_common_entry(clone)
        workspace = tmp_path / "workspace"
        shutil.copytree(
            FIXTURE_DIR / "catalog_import/src/common_repo", workspace
        )
        search_paths.add().path = str(workspace)
        bpy.ops.kinema.browse_catalog(robot_key="fixture_arm")
        assert len(_rigs()) == 1

    def test_another_failure_is_reported_as_it_was(self, clone):
        (clone / "src/robot_repo/fixture_robot/urdf/arm.urdf.xacro").write_text(
            "<robot", encoding="utf-8"
        )
        with pytest.raises(RuntimeError) as raised:
            bpy.ops.kinema.browse_catalog(robot_key="fixture_arm")
        assert "clipboard" not in str(raised.value)
        assert not _rigs()

    def test_import_imports_the_pick_again(self, clone):
        bpy.ops.kinema.browse_catalog(robot_key="fixture_tool")
        assert bpy.ops.kinema.import_catalog_pick() == {"FINISHED"}
        assert len(_rigs()) == 2

    def test_import_needs_a_pick_from_the_folder(self, clone, preferences):
        assert not bpy.ops.kinema.import_catalog_pick.poll()
        bpy.ops.kinema.browse_catalog(robot_key="fixture_tool")
        assert bpy.ops.kinema.import_catalog_pick.poll()
        preferences.catalog_folder = ""
        assert not bpy.ops.kinema.import_catalog_pick.poll()

    def test_the_panel_offers_to_import_the_pick(self, clone):
        panel = load_addon_module("ui.panel")
        bpy.ops.kinema.browse_catalog(robot_key="fixture_tool")
        calls = []
        from .test_browse_catalog import _Recorder

        panel._draw_catalog(_Recorder(calls), bpy.context)
        assert ("kinema.import_catalog_pick",) in [
            args for name, args, _kwargs in calls if name == "operator"
        ]


class TestUndo:
    """Run as a click runs them, for the undo step: one Blender pushes only for
    an operator run that way, and never for one called from Python."""

    @pytest.mark.parametrize("run", ["search", "import"])
    def test_an_import_is_one_step(self, clone, run):
        """Measured with an edit pushed just before: without the step, Ctrl+Z
        took the robot and the edit, and Ctrl+Shift+Z didn't bring it back."""
        if run == "import":
            bpy.ops.kinema.browse_catalog(robot_key="fixture_tool")
        bpy.ops.ed.undo_push(message="start")
        bpy.context.scene["kinema_test_edit"] = 1
        bpy.ops.ed.undo_push(message="an edit")
        before = len(_rigs())
        if run == "search":
            result = bpy.ops.kinema.browse_catalog("EXEC_DEFAULT", True, robot_key="fixture_tool")
        else:
            result = bpy.ops.kinema.import_catalog_pick("EXEC_DEFAULT", True)
        assert result == {"FINISHED"}
        assert len(_rigs()) == before + 1, "precondition: imported"

        bpy.ops.ed.undo()
        assert len(_rigs()) == before
        assert bpy.context.scene.get("kinema_test_edit") == 1, "the edit before it undone too"
        bpy.ops.ed.redo()
        assert len(_rigs()) == before + 1
        del bpy.context.scene["kinema_test_edit"]


class TestAssetLibrary:
    @pytest.fixture
    def libraries(self, preferences):
        """The profile's libraries, as they were after: one the tests add is
        removed, and one there before, a Kinema Catalog say, has its settings
        back, as has the path Kinema registered its own at."""
        libraries = bpy.context.preferences.filepaths.asset_libraries
        registered = preferences.catalog_library_path
        names = ("name", "path", "import_method")
        before = {
            library.as_pointer(): {name: getattr(library, name) for name in names}
            for library in libraries
        }
        yield libraries
        for library in list(libraries):
            kept = before.get(library.as_pointer())
            if kept is None:
                libraries.remove(library)
            else:
                for name, value in kept.items():
                    setattr(library, name, value)
        preferences.catalog_library_path = registered

    def _ours(self):
        library = load_addon_module("prefs").catalog_library()
        assert library is not None
        return library

    def test_it_adds_the_folder_as_a_library(self, clone, libraries):
        count = len(libraries)
        assert bpy.ops.kinema.add_catalog_library() == {"FINISHED"}
        assert len(libraries) == count + 1
        library = self._ours()
        assert library.name == load_addon_module("prefs").CATALOG_LIBRARY
        assert Path(library.path) == clone
        # Appended, so what is dropped is objects to pose, not an instance.
        assert library.import_method == "APPEND"

    def test_once_only_and_moved_with_the_folder(self, clone, preferences, libraries, tmp_path):
        count = len(libraries)
        bpy.ops.kinema.add_catalog_library()
        moved = tmp_path / "moved"
        moved.mkdir()
        preferences.catalog_folder = str(moved)
        bpy.ops.kinema.add_catalog_library()
        assert len(libraries) == count + 1
        assert Path(self._ours().path) == moved

    def test_a_library_of_the_users_with_its_name_is_left_alone(
        self, clone, libraries, tmp_path
    ):
        """Kinema's is the one at the path it gave it: the user's keeps its
        folder and its import method, and Kinema's is added beside it."""
        prefs = load_addon_module("prefs")
        theirs = tmp_path / "their_assets"
        theirs.mkdir()
        mine = libraries.new(name=prefs.CATALOG_LIBRARY, directory=str(theirs))
        mine.import_method = "LINK"
        pointer = mine.as_pointer()

        bpy.ops.kinema.add_catalog_library()
        (mine,) = [library for library in libraries if library.as_pointer() == pointer]
        assert mine.name == prefs.CATALOG_LIBRARY
        assert Path(mine.path) == theirs and mine.import_method == "LINK"
        ours = self._ours()
        assert ours.as_pointer() != pointer
        assert Path(ours.path) == clone and ours.import_method == "APPEND"

    def test_the_preferences_say_it_is_added(self, clone, preferences, libraries):
        from .test_browse_catalog import _texts

        assert not any("Asset Browser" in text for text in _texts(preferences._draw_catalog_folder))
        bpy.ops.kinema.add_catalog_library()
        assert "In the Asset Browser as Kinema Catalog" in _texts(
            preferences._draw_catalog_folder
        )

    def test_it_needs_a_folder(self, preferences, libraries):
        preferences.catalog_folder = ""
        assert not bpy.ops.kinema.add_catalog_library.poll()
