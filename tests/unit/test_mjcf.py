"""MJCF reading. Pure Python -- runs without Blender."""

from __future__ import annotations

import numpy as np
import pytest

from ..conftest import load_addon_module

mjcf = load_addon_module("io.mjcf")


@pytest.fixture(scope="module")
def arm(fixture_dir):
    return mjcf.model_from_mjcf(fixture_dir / "mjcf_arm.xml")


class TestStructure:
    def test_reads_the_model_name(self, arm):
        assert arm.name == "mjcf_arm"

    def test_root_is_the_world(self, arm):
        assert arm.root_link == "world"

    def test_every_hinge_becomes_an_actuated_joint(self, arm):
        assert [j.name for j in arm.actuated_joints] == ["j1", "j2", "j3", "j4"]

    def test_a_body_without_joints_is_welded(self, arm):
        """'tool' has no <joint>, so it must arrive as a fixed attachment."""
        tool = next(j for j in arm.joints if j.child_link == "tool")
        assert tool.joint_type == "fixed"

    def test_multi_joint_body_expands_into_a_chain(self, arm):
        """URDF allows one joint per link, so a 2-DoF wrist needs an
        intermediate link between its two hinges."""
        assert "wrist__j3" in arm.links
        assert "wrist" in arm.links
        j4 = next(j for j in arm.joints if j.name == "j4")
        assert j4.parent_link == "wrist__j3"


class TestAngles:
    def test_degree_limits_are_converted_to_radians(self, arm):
        """MuJoCo defaults to degrees and URDF to radians -- getting this wrong
        scales every joint limit by 57."""
        j1 = next(j for j in arm.joints if j.name == "j1")
        assert j1.lower == pytest.approx(-np.pi / 2)
        assert j1.upper == pytest.approx(np.pi / 2)

    def test_euler_attribute_is_read_in_degrees(self, arm):
        """The wrist body is rotated 30 degrees about Z."""
        rotation = arm.link_frames()["wrist"][:3, :3]
        assert rotation[0, 0] == pytest.approx(np.cos(np.radians(30)), abs=1e-9)


class TestDefaults:
    def test_class_defaults_override_the_root_default(self, arm):
        """Root default range is +-90; the 'wrist' class narrows it to +-45."""
        j3 = next(j for j in arm.joints if j.name == "j3")
        assert j3.upper == pytest.approx(np.radians(45))

    def test_root_default_applies_where_no_class_is_named(self, arm):
        j1 = next(j for j in arm.joints if j.name == "j1")
        assert j1.upper == pytest.approx(np.radians(90))

    def test_axis_on_the_element_beats_the_default(self, arm):
        j2 = next(j for j in arm.joints if j.name == "j2")
        assert np.allclose(j2.axis, [0, 1, 0])


class TestJointPivotOffset:
    def test_pivot_offset_still_places_the_body_frame_correctly(self, arm):
        """MuJoCo pivots about the joint's own pos and leaves the body frame
        alone; a URDF joint's child frame *is* the pivot. 'upper' sits 0.3 along
        x from 'shoulder' with its pivot pulled back to the shoulder, so the
        body frame must still land at x = 0.3."""
        frames = arm.link_frames()
        assert np.allclose(
            frames["upper"][:3, 3], frames["shoulder"][:3, 3] + [0.3, 0, 0]
        )

    def test_the_pivot_itself_sits_at_the_parent(self, arm):
        """j2's pos of -0.3 puts its rotation axis back at the shoulder."""
        pivot = arm.joint_frames()["j2"]
        shoulder = arm.link_frames()["shoulder"]
        assert np.allclose(pivot[:3, 3], shoulder[:3, 3], atol=1e-9)


class TestGeometry:
    def test_box_half_extents_become_full_extents(self, arm):
        box = arm.links["base"].visuals[0]
        assert box.primitive[0] == "box"
        assert box.primitive[1]["size"] == pytest.approx([0.1, 0.1, 0.1])

    def test_capsules_become_cylinders(self, arm):
        """Blender has no capsule primitive, and the caps are cosmetic here."""
        visual = arm.links["shoulder"].visuals[0]
        assert visual.primitive[0] == "cylinder"
        assert visual.primitive[1]["length"] == pytest.approx(0.2)

    def test_class_geometry_defaults_apply(self, arm):
        visual = arm.links["wrist"].visuals[0]
        assert visual.primitive[0] == "sphere"
        assert visual.primitive[1]["radius"] == pytest.approx(0.03)

    def test_rgba_becomes_a_material_colour(self, arm):
        visual = arm.links["shoulder"].visuals[0]
        assert visual.material_color == pytest.approx((0.5, 0.5, 0.9, 1.0))


class TestCollisionGroups:
    """MJCF has no visual/collision distinction; ``group`` is the convention.

    Groups 3 to 5 are what MuJoCo Menagerie and most published models use.
    These geoms used to be dropped on the floor -- a model's hulls vanished
    silently. They are kept now, in the list the rig builder hides by default.
    """

    def test_a_grouped_geom_becomes_a_collision(self, arm):
        """Written straight on the geom."""
        collisions = arm.links["tool"].collisions
        assert [c.primitive[0] for c in collisions] == ["sphere"]
        assert [v.primitive[0] for v in arm.links["tool"].visuals] == ["box"]

    def test_the_group_can_come_from_a_class_default(self, arm):
        """How Menagerie writes it: set once on a class, not on every geom."""
        collisions = arm.links["base"].collisions
        assert [c.primitive[0] for c in collisions] == ["box"]
        assert collisions[0].primitive[1]["size"] == pytest.approx([0.12, 0.12, 0.12])

    def test_ungrouped_geometry_stays_visual(self, arm):
        """The only safe default: a model that groups nothing must still import."""
        assert [v.primitive[0] for v in arm.links["shoulder"].visuals] == ["cylinder"]
        assert arm.links["shoulder"].collisions == []


class TestErrors:
    def test_non_mjcf_file_is_rejected(self, fixture_dir):
        with pytest.raises(mjcf.MjcfError, match="not an MJCF"):
            mjcf.model_from_mjcf(fixture_dir / "arm3.urdf")

    def test_missing_file_is_rejected(self, fixture_dir):
        with pytest.raises(mjcf.MjcfError, match="no such file"):
            mjcf.model_from_mjcf(fixture_dir / "nope.xml")

    def test_ball_joint_is_rejected_clearly(self, tmp_path):
        """A 3-DoF spherical joint has no honest single-axis bone equivalent."""
        path = tmp_path / "ball.xml"
        path.write_text(
            '<mujoco model="b"><worldbody><body name="a">'
            '<joint name="j" type="ball"/></body></worldbody></mujoco>',
            encoding="utf-8",
        )
        with pytest.raises(mjcf.MjcfError, match="ball"):
            mjcf.model_from_mjcf(path)


class TestFloatingBase:
    def test_freejoint_becomes_a_fixed_attachment(self, tmp_path):
        """Every legged MJCF model has a floating base. Blender's Root bone is
        already a free control, so expanding it into six IK joints would hand
        an animator a control they would only ever move by hand."""
        path = tmp_path / "floating.xml"
        path.write_text(
            '<mujoco model="f"><worldbody>'
            '<body name="base" pos="0 0 0.5"><freejoint/>'
            '<geom type="box" size="0.1 0.1 0.1"/>'
            '<body name="leg" pos="0.1 0 0"><joint name="hip" axis="0 1 0"/>'
            '<geom type="capsule" size="0.02 0.1"/></body>'
            "</body></worldbody></mujoco>",
            encoding="utf-8",
        )
        model = mjcf.model_from_mjcf(path)
        base = next(j for j in model.joints if j.child_link == "base")
        assert base.joint_type == "fixed"
        assert [j.name for j in model.actuated_joints] == ["hip"]
        assert np.allclose(model.link_frames()["base"][:3, 3], [0, 0, 0.5])


class TestEffort:
    @staticmethod
    def _joint(tmp_path, attributes: str, default: str = ""):
        path = tmp_path / "effort.xml"
        path.write_text(
            f'<mujoco model="e"><default>{default}</default><worldbody>'
            f'<body name="a"><joint name="j" axis="0 0 1" {attributes}/>'
            '<geom type="box" size="0.1 0.1 0.1"/></body></worldbody></mujoco>',
            encoding="utf-8",
        )
        return next(j for j in mjcf.model_from_mjcf(path).joints if j.name == "j")

    def test_the_actuator_force_range_is_the_effort(self, tmp_path):
        joint = self._joint(tmp_path, 'actuatorfrcrange="-87 87"')
        assert joint.effort == pytest.approx(87.0)

    @pytest.mark.parametrize(("bounds", "effort"), [("-20 50", 50.0), ("-60 50", 60.0)])
    def test_the_larger_bound_is_taken(self, tmp_path, bounds, effort):
        joint = self._joint(tmp_path, f'actuatorfrcrange="{bounds}"')
        assert joint.effort == pytest.approx(effort)

    def test_a_range_turned_off_is_no_effort(self, tmp_path):
        joint = self._joint(
            tmp_path, 'actuatorfrcrange="-87 87" actuatorfrclimited="false"'
        )
        assert joint.effort is None

    def test_a_class_default_applies(self, tmp_path):
        joint = self._joint(tmp_path, "", default='<joint actuatorfrcrange="-12 12"/>')
        assert joint.effort == pytest.approx(12.0)

    def test_no_range_is_no_effort(self, tmp_path):
        assert self._joint(tmp_path, "").effort is None


#: Every way a value is inherited, as MuJoCo Menagerie's models write them.
INHERITED = """
<mujoco model="inherited">
  <compiler angle="degree"/>
  <default>
    <joint axis="1 0 0"/>
    <geom type="capsule" size="0.02 0.1"/>
    <default class="arm">
      <joint axis="0 1 0" range="-100 100"/>
      <default class="elbow"><joint range="-30 150" pos="0.05 0 0"/></default>
      <default class="hull"><geom type="box" size="0.01 0.02 0.03" group="3"/></default>
    </default>
    <default class="wrist"><joint axis="0 0 1" type="slide" range="-0.2 0.2"/></default>
  </default>
  <worldbody>
    <body name="base" childclass="arm">
      <joint name="shoulder"/>
      <geom size="0.05"/>
      <body name="upper" pos="0 0 0.3" euler="0 20 10">
        <joint name="elbow" class="elbow"/>
        <geom class="hull" pos="0 0 0.1" zaxis="1 1 0"/>
        <body name="fore" pos="0.3 0 0" childclass="wrist">
          <joint name="slide"/>
          <geom fromto="0 0 0 0.1 0.2 -0.3" size="0.015"/>
          <body name="hand" pos="0 0 0.1" xyaxes="0 1 0 -1 0.5 0">
            <joint name="lift"/>
            <joint name="roll" class="main"/>
            <geom type="box" size="0.04" fromto="0 0 0 0.1 0.2 0.1"/>
          </body>
        </body>
      </body>
    </body>
    <body name="other"><joint name="alone"/><geom size="0.03"/></body>
  </worldbody>
</mujoco>
"""


def _write(tmp_path, text):
    path = tmp_path / "model.xml"
    path.write_text(text, encoding="utf-8")
    return path


def _primitives(link):
    """Each primitive as MuJoCo sizes it, with its placement."""
    for visual in link.visuals + link.collisions:
        kind, values = visual.primitive
        if kind == "box":
            size = [side / 2 for side in values["size"]]
        else:
            size = [values["radius"], values["length"] / 2]
        yield size, visual.origin


class TestInheritedDefaults:
    """A ``<default>`` class reaches elements through ``class``, ``childclass`` and
    the class it is nested in (#241)."""

    @pytest.fixture
    def model(self, tmp_path):
        return mjcf.model_from_mjcf(_write(tmp_path, INHERITED))

    @pytest.fixture
    def joints(self, model):
        return {joint.name: joint for joint in model.actuated_joints}

    def test_a_childclass_reaches_the_joints_in_its_body(self, joints):
        assert np.allclose(joints["shoulder"].axis, [0, 1, 0])
        assert np.degrees(joints["shoulder"].upper) == pytest.approx(100)

    def test_a_nested_class_is_found_and_inherits(self, joints):
        assert np.allclose(joints["elbow"].axis, [0, 1, 0])
        assert np.degrees([joints["elbow"].lower, joints["elbow"].upper]) == pytest.approx(
            [-30, 150]
        )

    def test_the_nearest_childclass_wins_and_passes_down(self, joints):
        for name in ("slide", "lift"):
            assert joints[name].joint_type == "prismatic"
            assert joints[name].upper == pytest.approx(0.2)

    def test_a_childclass_stops_at_its_body(self, joints):
        assert np.allclose(joints["alone"].axis, [1, 0, 0])
        assert joints["alone"].lower is None

    def test_a_floating_base_can_inherit_its_type(self, tmp_path):
        model = mjcf.model_from_mjcf(_write(tmp_path, """
            <mujoco><default><default class="floating"><joint type="free"/></default></default>
            <worldbody><body name="base" childclass="floating"><joint/><geom size="0.1"/>
              <body name="leg"><joint name="hip" type="hinge"/><geom size="0.1"/></body>
            </body></worldbody></mujoco>"""))
        assert [joint.name for joint in model.actuated_joints] == ["hip"]
        base = next(joint for joint in model.joints if joint.child_link == "base")
        assert base.joint_type == "fixed"

    def test_main_names_the_root_class(self, joints):
        assert joints["roll"].joint_type == "revolute"
        assert np.allclose(joints["roll"].axis, [1, 0, 0])

    def test_a_nested_class_can_mark_a_collision(self, model):
        assert len(model.links["upper"].collisions) == 1
        assert not model.links["upper"].visuals

    def test_everything_agrees_with_mujoco_off_the_rest_pose(self, model, tmp_path):
        mujoco = pytest.importorskip("mujoco")
        truth = mujoco.MjModel.from_xml_path(str(_write(tmp_path, INHERITED)))
        data = mujoco.MjData(truth)
        data.qpos[:] = [0.4, -0.3, 0.1, -0.15, 0.7, 0.5]
        mujoco.mj_kinematics(truth, data)

        placed, by_parent = {model.root_link: np.eye(4)}, model.joints_by_parent()
        waiting = [model.root_link]
        while waiting:
            for joint in by_parent.get(parent := waiting.pop(), ()):
                move = np.eye(4)
                if joint.is_actuated:
                    index = truth.joint(joint.name).id
                    value = data.qpos[index]
                    if joint.joint_type == "prismatic":
                        move[:3, 3] = joint.axis * value
                    else:
                        move[:3, :3] = mjcf._axis_angle_to_matrix(joint.axis, value)
                    assert bool(truth.jnt_limited[index]) == (joint.lower is not None)
                    if joint.lower is not None:
                        assert np.allclose(truth.jnt_range[index], [joint.lower, joint.upper])
                placed[joint.child_link] = placed[parent] @ joint.origin @ move
                waiting.append(joint.child_link)

        for index in range(1, truth.nbody):
            body = truth.body(index)
            assert np.allclose(placed[body.name][:3, 3], data.xpos[index])
            assert np.allclose(placed[body.name][:3, :3], data.xmat[index].reshape(3, 3))
            ((size, origin),) = _primitives(model.links[body.name])
            geom = body.geomadr[0]
            turn = np.zeros(9)
            mujoco.mju_quat2Mat(turn, truth.geom_quat[geom])
            assert np.allclose(size, truth.geom_size[geom][: len(size)])
            assert np.allclose(origin[:3, 3], truth.geom_pos[geom])
            assert np.allclose(origin[:3, :3], turn.reshape(3, 3), atol=1e-6)

    @pytest.mark.parametrize(
        ("inherited", "own"),
        [
            ('quat="1 0 0 1"', 'euler="30 0 0"'),
            ('euler="30 0 0"', 'quat="1 0 0 1"'),
            ('euler="30 0 0"', 'zaxis="1 0 0"'),
            ('zaxis="1 0 0"', 'axisangle="0 1 1 40"'),
            ("", 'size="0.5"'),
        ],
    )
    def test_an_attribute_over_an_inherited_one_reads_as_mujoco(self, tmp_path, inherited, own):
        mujoco = pytest.importorskip("mujoco")
        path = _write(tmp_path, f"""
            <mujoco><default><geom type="box" size="0.1 0.2 0.3" {inherited}/></default>
            <worldbody><body name="a"><geom {own}/></body></worldbody></mujoco>""")
        truth = mujoco.MjModel.from_xml_path(str(path))
        ((size, origin),) = _primitives(mjcf.model_from_mjcf(path).links["a"])
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, truth.geom_quat[0])
        assert np.allclose(size, truth.geom_size[0])
        assert np.allclose(origin[:3, :3], turn.reshape(3, 3), atol=1e-6)

    @pytest.mark.parametrize(
        ("attributes", "scale"),
        [("", 0.5), ('class="small"', 0.001), ('class="small" scale="2 2 2"', 2.0)],
    )
    def test_a_mesh_inherits_its_scale(self, tmp_path, attributes, scale):
        model = mjcf.model_from_mjcf(_write(tmp_path, f"""
            <mujoco><default><mesh scale="0.5 0.5 0.5"/><default class="set">
              <default class="small"><mesh scale="0.001 0.001 0.001"/></default></default>
            </default><asset><mesh name="m" file="m.stl" {attributes}/></asset>
            <worldbody><body name="a"><geom type="mesh" mesh="m"/></body></worldbody></mujoco>"""))
        assert np.allclose(model.links["a"].visuals[0].scale, scale)


def test_nested_frames_transform_bodies_joints_and_geoms(tmp_path):
    path = tmp_path / "frames.xml"
    path.write_text("""
    <mujoco>
      <default><default class="slides"><joint type="slide" axis="1 0 0"/>
        <geom group="3"/></default></default>
      <worldbody>
        <frame pos="3 0 0" euler="0 0 90"><frame pos="1 0 0">
          <geom type="sphere" size=".1" pos="1 0 0"/>
          <body name="base" pos="0 0 2">
            <frame pos="0 1 0" euler="0 0 90" childclass="slides">
              <joint name="rail" pos="1 0 0"/>
              <geom type="box" pos="2 0 0" size=".1 .1 .1"/>
              <body name="tip" pos="3 0 0"/>
            </frame>
            <geom type="sphere" size=".1"/>
          </body>
        </frame></frame>
      </worldbody>
    </mujoco>""")
    model = mjcf.model_from_mjcf(path)
    assert np.allclose(model.links["world"].visuals[0].origin[:3, 3], [3, 2, 0])
    rail = model.joints[0]
    assert rail.joint_type == "prismatic"
    assert np.allclose(rail.axis, [0, 1, 0])
    assert np.allclose(rail.origin[:3, 3], [1, 1, 2])
    frames = model.link_frames()
    assert np.allclose(frames["base"][:3, 3], [3, 1, 2])
    assert np.allclose(frames["tip"][:3, 3], [-1, 1, 2])
    base = model.links["base"]
    assert np.allclose(base.collisions[0].origin[:3, 3], [0, 3, 0])
    assert np.allclose(base.visuals[0].origin, np.eye(4))
