"""Order Live IK solves by the poses Blender needs to place each target (#109)."""

from __future__ import annotations

from .rig import builder


def _sources(owner):
    """Object and bone targets, including the weighted list on Armature."""
    for constraint in owner.constraints:
        if constraint.mute or not constraint.influence:
            continue
        for link in getattr(constraint, "targets", (constraint,)):
            target = getattr(link, "target", None)
            if target is not None and getattr(link, "weight", 1.0):
                yield target, getattr(link, "subtarget", "")


def _leaders(rig, active):
    """Follow a grip through empties, parents and constraints to a driven joint.

    A reference to another robot's base or its IK control alone doesn't read
    its solved pose. Only meeting a joint makes that robot a prerequisite.
    """
    name = rig.get(builder.PROP_IK_BONE)
    if not name:
        return
    todo = [(rig, name)]
    seen = set()
    while todo:
        obj, name = todo.pop()
        if (obj, name) in seen:
            continue
        seen.add((obj, name))
        bone = obj.pose.bones.get(name) if name and obj.pose else None
        if bone:
            if obj.original in active and builder.PROP_JOINT_TYPE in bone.bone:
                yield obj.original
                continue
            todo.extend(_sources(bone))
            todo.append((obj, bone.parent.name if bone.parent else ""))
        else:
            todo.extend(_sources(obj))
            if obj.parent:
                todo.append((obj.parent, obj.parent_bone if obj.parent_type == "BONE" else ""))


def plan(rigs, *, bake=None):
    """Return batches of original objects, and a reason for each blocked solve.

    Only visit the selected robot's prerequisites for Bake. Rebuild the plan
    each frame since constraint influences and the Live IK switches can animate.
    Evaluated objects may expire on the very first graph update.
    """
    active = {rig.original: rig for rig in rigs}
    if bake is not None:
        active[bake] = bake
    levels = {}
    blocked = {}
    path = []

    def visit(rig):
        if rig in levels or rig in blocked:
            return
        if rig in path:
            cycle = path[path.index(rig):]
            blocked[rig] = "IK cycle: " + " -> ".join(r.name for r in [*cycle, rig])
            return
        path.append(rig)
        level = 0
        for leader in _leaders(active[rig], active):
            visit(leader)
            if leader in blocked:
                blocked[rig] = blocked[leader]
                break
            level = max(level, levels[leader] + 1)
        path.pop()
        if rig not in blocked:
            levels[rig] = level

    for rig in active if bake is None else [bake]:
        visit(rig)
    batches = [[] for _ in range(max(levels.values(), default=-1) + 1)]
    for rig, level in levels.items():
        if rig != bake:
            batches[level].append(rig)
    return batches, blocked
