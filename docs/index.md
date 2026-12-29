# Animate a robot in Blender

Kinema builds a Blender armature from a robot description. Animate each joint by hand,
direct the tool with an IK target, or teach a repeatable job. All three start with
the same rig.

[Install Kinema 0.7.0](getting-started/install.md){ .md-button .md-button--primary }
[Load your first robot](getting-started/first-robot.md){ .md-button }

[![UR5e above its shoulder, elbow and wrist curves in Blender’s Graph Editor](assets/images/kinema_graph_editor.png)](tutorials/animate-by-hand.md)

## What do you want to direct?

<div class="grid cards" markdown>

-   :material-chart-bell-curve: **The performance**

    ---

    Give a reach weight, let the wrist follow late, or hold a pose for a reaction.
    Make a complete shot with six keys per joint and Blender’s curve handles.
    Waypoints and optimization are optional.

    [:material-arrow-right: Animate by hand](tutorials/animate-by-hand.md)

-   :material-target: **The tool**

    ---

    Follow a prop or aim a camera. Key a target in Pose Mode, choose an elbow
    configuration and shape the timing of the reach.

    [:material-arrow-right: Animate an IK target](tutorials/animate-ik.md)

-   :material-map-marker-path: **The operation**

    ---

    Teach a pick and retract. Set the frames for each move, keep a descent
    straight and check the result against joint limits.

    [:material-arrow-right: Teach a job](tutorials/teach-a-job.md)

-   :material-source-branch: **A mix of both**

    ---

    Keep the original Action, reuse poses from selected keys or take a generated
    move into the Graph Editor for a final pass.

    [:material-arrow-right: Work with takes](tutorials/takes.md)

</div>

## Already have a scene?

- [Set the tool tip](concepts/tcp.md) or [attach a prop](reference/sidebar.md#bones).
- [Add a rail](tutorials/external-axes.md) or [check the motion](tutorials/check-motion.md).
- [Bake for delivery](tutorials/bake.md) or [diagnose a playback problem](troubleshooting.md).

The screenshots show Kinema **0.7.0** in Blender **5.2.5 LTS** on a Universal Robots UR5e.
