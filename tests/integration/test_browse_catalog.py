"""The catalog search: what it lists, from the Catalog Folder only, and what the
panel shows with a folder and without one (#105, #173)."""

from __future__ import annotations

import pytest

pytest.importorskip("bpy")

import bpy  # noqa: E402

from ..conftest import load_addon_module  # noqa: E402

import_robot = load_addon_module("ops.import_robot")


@pytest.fixture
def props(addon, clean_scene):
    scene = bpy.context.scene
    scene.kinema.catalog_pick = ""
    scene.kinema.catalog_pick_folder = ""
    yield scene.kinema
    scene.kinema.catalog_pick = ""
    scene.kinema.catalog_pick_folder = ""


@pytest.fixture
def preferences(addon, props):
    import importlib

    found = importlib.import_module(f"{addon.__name__}.prefs").get_prefs()
    before = found.catalog_folder
    yield found
    found.catalog_folder = before


def item_keys(props) -> set[str]:
    return {key for key, _label, _description in import_robot._catalog_items(None, bpy.context)}


class _Recorder:
    """Anything drawn on a layout, recorded as (call, args, kwargs)."""

    def __init__(self, calls):
        self.__dict__["calls"] = calls

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return _Recorder(self.calls)

        return call

    def __setattr__(self, name, value):
        self.calls.append(("set", (name, value), {}))


def _texts(draw, *args) -> list[str]:
    calls = []
    draw(_Recorder(calls), *args)
    return [kwargs.get("text", "") for name, _args, kwargs in calls if name == "label"]


def _pick(key: str) -> None:
    """Pick ``key`` from the Catalog Folder, as the search does. These fixtures
    hold no description files, so the import that follows the pick fails; the
    pick stays, to import again once the files are there."""
    with pytest.raises(RuntimeError, match="isn't in"):
        bpy.ops.kinema.browse_catalog(robot_key=key)


def _operators(draw, *args) -> list:
    """The operators ``draw`` puts on a layout, each with what is set on it."""
    calls = []
    draw(_Recorder(calls), *args)
    found = []
    for name, args_, _kwargs in calls:
        if name == "operator":
            found.append([args_[0], {}])
        elif name == "set" and found:
            found[-1][1][args_[0]] = args_[1]
    return [(idname, settings) for idname, settings in found]


class TestWithoutACatalogFolder:
    """There is nothing to search: Kinema ships no list of its own (#173)."""

    @pytest.fixture
    def unset(self, preferences):
        preferences.catalog_folder = ""
        return preferences

    def test_the_search_is_greyed_out_and_says_why(self, unset):
        assert not bpy.ops.kinema.browse_catalog.poll()
        with pytest.raises(RuntimeError, match="Set a Catalog Folder in Kinema's preferences"):
            bpy.ops.kinema.browse_catalog(robot_key="")

    def test_nothing_is_listed(self, unset, props):
        assert item_keys(props) == {""}

    def test_the_panel_says_what_the_folder_is_and_where_to_get_it(self, unset):
        panel = load_addon_module("ui.panel")
        texts = _texts(panel._draw_catalog, bpy.context)
        assert texts == [
            "No Catalog Folder set.",
            "It's a clone of kinema_catalog, from",
            "github.com/ebgenius/kinema_catalog",
        ]

    def test_the_panel_opens_the_preferences_to_set_it(self, unset, addon):
        panel = load_addon_module("ui.panel")
        operators = _operators(panel._draw_catalog, bpy.context)
        assert ("preferences.addon_show", {"module": addon.__name__}) in operators
        # The add-on that button opens, and an operator that takes it.
        assert bpy.context.preferences.addons.get(addon.__name__) is not None
        assert "module" in bpy.ops.preferences.addon_show.get_rna_type().properties
        assert ("kinema.browse_catalog", {}) in operators

    def test_a_pick_is_no_pick_without_its_folder(self, unset, props):
        props.catalog_pick = "ur5e"
        props.catalog_pick_folder = ""
        assert import_robot.picked_entry(bpy.context) is None

    def test_the_preferences_say_so(self, unset):
        assert "Not set: there is no catalog to search." in _texts(unset._draw_catalog_folder)

    def test_a_folder_without_an_index_lists_nothing_and_says_so(
        self, preferences, tmp_path, props
    ):
        preferences.catalog_folder = str(tmp_path)
        assert not bpy.ops.kinema.browse_catalog.poll()
        with pytest.raises(RuntimeError, match="The Catalog Folder lists nothing"):
            bpy.ops.kinema.browse_catalog(robot_key="")
        assert item_keys(props) == {""}
        panel = load_addon_module("ui.panel")
        assert "Catalog Folder: nothing to list there" in _texts(
            panel._draw_catalog, bpy.context
        )
        texts = _texts(preferences._draw_catalog_folder)
        assert "Nothing to list here." in texts
        assert any("no catalog.json here or one level down" in text for text in texts)


class TestCatalogFolder:
    """With a Catalog Folder set, the search lists its index (#105)."""

    @pytest.fixture
    def clone(self, preferences, fixture_dir):
        preferences.catalog_folder = str(fixture_dir / "catalog_folder" / "clone")
        return preferences

    def test_the_search_is_offered(self, clone):
        assert bpy.ops.kinema.browse_catalog.poll()

    def test_the_popup_lists_the_folders_entries(self, clone, props):
        assert item_keys(props) == {"irb1200", "so100", "aura", "ur5e", "gripper_2f"}

    def test_an_item_shows_kind_format_and_licence(self, clone):
        items = {key: (label, text) for key, label, text in
                 import_robot._catalog_items(None, bpy.context)}
        assert items["gripper_2f"] == (
            "Two-Finger Gripper (end effector · urdf)",
            "gripper_2f · urdf — End Effector · gripper · parallel · BSD-3-Clause",
        )

    def test_a_robots_row_names_its_category_and_format(self, clone):
        labels = {key: label for key, label, _ in import_robot._catalog_items(None, bpy.context)}
        assert labels["ur5e"] == "Universal Robots UR5e (arm · xacro)"
        assert labels["so100"] == "Standard Open Arm SO-100 (arm · urdf)"

    def test_unpacked_zips_are_listed_together(self, preferences, fixture_dir, props):
        preferences.catalog_folder = str(fixture_dir / "catalog_folder" / "zips")
        assert item_keys(props) == {"irb1200", "ur5e", "gripper_2f"}

    def test_picking_records_the_folders_entry(self, clone, props, fixture_dir):
        _pick("ur5e")
        assert props.catalog_pick == "ur5e"
        entry = import_robot.picked_entry(bpy.context)
        assert entry.path == (
            fixture_dir / "catalog_folder" / "clone"
            / "src/Universal_Robots_ROS2_Description/urdf/ur.urdf.xacro"
        )

    def test_an_id_the_folder_doesnt_list_isnt_pickable(self, clone):
        with pytest.raises(TypeError):
            # Not one of the enum's items.
            bpy.ops.kinema.browse_catalog(robot_key="panda_description")

    def test_the_panel_shows_the_pick_from_the_folder(self, clone, props):
        panel = load_addon_module("ui.panel")
        _pick("aura")
        texts = _texts(panel._draw_catalog, bpy.context)
        assert texts[0] == "Catalog Folder: 5 entries"
        assert "Comau AURA (arm · xacro)" in texts
        assert "Robot · arm · MIT" in texts
        assert any("BSD-2-Clause" in text for text in texts)
        assert any(text.endswith("aura_robot.urdf.xacro") for text in texts)
        assert "No Catalog Folder set." not in texts
        assert "preferences.addon_show" not in [
            idname for idname, _ in _operators(panel._draw_catalog, bpy.context)
        ]

    def test_the_file_shown_goes_through_its_unpacked_zip(
        self, preferences, fixture_dir, props
    ):
        preferences.catalog_folder = str(fixture_dir / "catalog_folder" / "zips")
        _pick("ur5e")
        panel = load_addon_module("ui.panel")
        assert (
            "universal_robots/src/Universal_Robots_ROS2_Description/urdf/ur.urdf.xacro"
            in _texts(panel._draw_catalog, bpy.context)
        )

    def test_a_pick_belongs_to_the_folder_it_was_picked_from(
        self, clone, preferences, fixture_dir, props
    ):
        """A pick is no pick once another folder is searched, even where its id is
        in both, nor while none is set."""
        _pick("ur5e")
        assert import_robot.picked_entry(bpy.context).id == "ur5e"
        preferences.catalog_folder = str(fixture_dir / "catalog_folder" / "zips")
        assert import_robot.picked_entry(bpy.context) is None
        preferences.catalog_folder = ""
        assert import_robot.picked_entry(bpy.context) is None
        preferences.catalog_folder = str(fixture_dir / "catalog_folder" / "clone")
        assert import_robot.picked_entry(bpy.context).id == "ur5e"

    def test_the_items_outlive_the_call(self, clone):
        """Blender reads a dynamic enum's strings after its callback returns."""
        items = import_robot._catalog_items(None, bpy.context)
        assert items is import_robot._CATALOG_ITEMS
        assert len(items) == 5

    def test_the_preferences_say_what_was_found(self, clone):
        assert "5 entries from 1 catalog.json" in _texts(clone._draw_catalog_folder)
