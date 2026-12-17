"""PyRoki-backed IK: the reason Kinema bundles a 118 MB dependency.

Blender's own IK and the damped-least-squares fallback both treat inverse
kinematics as "invert the Jacobian and hope". PyRoki poses it as a nonlinear
least-squares problem, which buys three things that matter for animating real
robots:

* **Joint limits are constraints, not clamps.** A damped-least-squares solver
  presses a joint against its stop and truncates the step; PyRoki finds a
  different arm configuration that satisfies the limits instead.
* **Singularities are penalised, not stumbled into.** The optional
  manipulability cost uses the Yoshikawa index, so the solver actively avoids
  the degenerate configurations where a wrist flips through half a turn to
  achieve a millimetre of tool motion.
* **Continuous joints keep their turns.** Seeding from the current pose means
  successive viewport solves stay on the same IK branch instead of jumping.

Everything here is lazy: importing JAX costs seconds, and the first solve pays
a JIT compile. Both are deliberately kept off Blender's startup path -- see
:mod:`kinema.runtime`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import POSITION_TOLERANCE, ROTATION_TOLERANCE, SolverError, SolveResult
from .chain import pose_error

NAME = "PyRoki"

#: Cost weights. Position is weighted above orientation because a tool that is
#: in the right place with a slightly wrong twist reads as correct, while the
#: reverse does not.
POSITION_WEIGHT = 50.0
ORIENTATION_WEIGHT = 10.0
#: Bias toward the seed, keeping successive viewport solves on the same IK
#: branch. Tuned empirically on UR5e over 20 random reachable targets: 0.001
#: holds 20/20 convergence at 0.0001 mm, while 0.01 starts to fight the pose
#: cost and pushes the 90th-percentile error up an order of magnitude.
REST_WEIGHT = 0.001
#: Manipulability weight. The Yoshikawa residual is 1/(manipulability + 1e-6),
#: which is *large* in ordinary configurations -- easily 10-20 before scaling.
#: It therefore needs a far smaller weight than the pose cost, not a comparable
#: one: at 0.02 it swamps the pose term entirely (14/20 converged, 0.32 mm
#: median), while 1e-4 keeps 20/20 at 0.0001 mm and still steers away from
#: singular configurations. Costs roughly 2.5x the solve time.
MANIPULABILITY_WEIGHT = 1e-4
#: Default pull of the elbow swivel, against POSITION_WEIGHT's 50 for the tool.
#:
#: A soft cost competing with the pose cost, not a null-space projection. What
#: keeps it from costing the tool is where it pulls: the swivel's goal is a
#: point on the circle the elbow can actually reach (see ``solver/swivel.py``),
#: so on an arm with a spherical shoulder and wrist both costs are met at once.
#: Measured on the arm7 fixture, swinging through +-1.5 rad, beside the free
#: elbow target this replaced, which was dragged out of reach:
#:
#:     strength               0.5     2.0     5.0     10.0    20.0
#:     swivel, tool error     0.0003  0.0003  0.0003  0.0003  0.0003  mm
#:     free target, tool      0.04    0.55    3.3     11.4    30.7    mm
#:
#: The swivel holds the elbow within 0.02 deg of its angle at 0.5 and exactly
#: from 2 up. An arm whose links are offset, like the Panda, only approximates
#: the circle and has not been measured.
ELBOW_WEIGHT = 2.0
#: How hard a held joint is kept where the animator put it: a rail, a gantry
#: axis, a turntable. Far above POSITION_WEIGHT on purpose -- when the tool
#: cannot be reached with the rail where it is, the rail is the one that was
#: placed by hand, so the tool is the one that gives.
HOLD_WEIGHT = 1000.0

#: A joint's range where it has none of its own. PyRoki holds every joint to a
#: range, and its URDF parser gives an unlimited continuous joint [-pi, pi]: a
#: spindle wound past half a turn was pulled back, and the arm moved to make
#: up for it. 1e4 rad is over 1500 turns, and still exact in float32.
UNBOUNDED = 1.0e4
#: A joint's top speed where none is given. Kinema reads 0 as "not given";
#: PyRoki would read it as "may not move".
UNLIMITED_SPEED = 1.0e4


@dataclass
class PyrokiSolver:
    """A compiled IK problem for one robot and one target link."""

    robot: object
    actuated_names: tuple[str, ...]
    target_link_index: int
    target_link_name: str
    #: The jitted solves this solver has used, keyed by which optional costs are
    #: in the problem: (manipulability, elbow goal). Each combination is a
    #: separate JAX kernel and a separate compile, which is why the key is not
    #: just a bool any more. The kernels themselves are every solver's:
    #: :data:`_kernels`.
    #:
    #: Held joints are deliberately *not* in the key. Their cost is in every
    #: kernel with zero weights when nothing is held, so ticking a rail costs
    #: no compile -- only a different array.
    _compiled: dict = field(default_factory=dict)

    @property
    def dof(self) -> int:
        return len(self.actuated_names)

    def _solver(self, avoid_singularities: bool, with_elbow: bool = False):
        key = (bool(avoid_singularities), bool(with_elbow))
        if key not in self._compiled:
            self._compiled[key] = _kernel(*key)
        return self._compiled[key]

    def solve(
        self,
        q_seed: np.ndarray,
        target: np.ndarray,
        *,
        avoid_singularities: bool = True,
        elbow: tuple[int, np.ndarray, float] | None = None,
        held: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, int]:
        """Solve for the full actuated vector. ``target`` is a 4x4 in base frame.

        Returns the vector and how many iterations the solve took.

        ``held`` is an optional ``(mask, values)`` over the full actuated vector:
        joints to keep at those values, weighted by :data:`HOLD_WEIGHT`.

        ``elbow`` is an optional ``(link index, position, weight)`` pulling one
        further link toward a point. It is a *soft* goal weighted far below the
        tool's, so on a redundant arm it mostly selects among the configurations
        that already reach the tool -- but it is a competing cost, not a
        null-space projection, so a strong pull toward a point the elbow cannot
        reach does move the tool. See :data:`ELBOW_WEIGHT`.
        """
        solve_fn, jnp = self._solver(avoid_singularities, elbow is not None)

        rotation = np.asarray(target[:3, :3], dtype=np.float64)
        quaternion = _matrix_to_wxyz(rotation)
        # Passed even when unused: the traced function takes a fixed signature,
        # and `with_elbow` -- part of the compile key -- decides whether the
        # cost that reads them is in the problem at all.
        index, position, weight = elbow or (0, np.zeros(3), 0.0)
        if held is None:
            held_values, held_weights = np.asarray(q_seed), np.zeros(self.dof)
        else:
            mask, held_values = held
            held_weights = np.asarray(mask, dtype=float) * HOLD_WEIGHT

        result, iterations = solve_fn(
            self.robot,
            jnp.array(quaternion, dtype=jnp.float32),
            jnp.array(target[:3, 3], dtype=jnp.float32),
            jnp.array(self.target_link_index, dtype=jnp.int32),
            jnp.array(q_seed, dtype=jnp.float32),
            jnp.array(index, dtype=jnp.int32),
            jnp.array(position, dtype=jnp.float32),
            jnp.array(weight, dtype=jnp.float32),
            jnp.array(held_values, dtype=jnp.float32),
            jnp.array(held_weights, dtype=jnp.float32),
        )
        return np.asarray(result, dtype=np.float64), int(iterations)

    def link_index(self, name: str) -> int | None:
        """Index of a URDF link by name, for an elbow goal. None if absent."""
        names = tuple(self.robot.links.names)
        return names.index(name) if name in names else None

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """Target-link pose for ``q``, as a 4x4 -- used to measure residuals."""
        from .. import runtime

        stack = runtime.load_solver_stack()
        poses = np.asarray(self.robot.forward_kinematics(stack["jnp"].array(q, dtype="float32")))
        return _wxyz_xyz_to_matrix(poses[self.target_link_index])

    def warm_up(self) -> None:
        """Trigger JIT compilation ahead of the first interactive solve."""
        identity = np.eye(4)
        identity[:3, 3] = (0.3, 0.0, 0.3)
        self.solve(np.zeros(self.dof), identity)


#: The IK kernels, shared by every solver: (manipulability, elbow goal, the
#: jax_dataclasses module it was made with) ->
#: (jitted solve, jnp). One function for every robot, so JAX traces it once per
#: robot *shape* -- its joints and links -- and a rig built again, or another
#: rig of the same robot, reuses the trace instead of tracing and lowering anew.
_kernels: dict = {}


def forget() -> None:
    """Drop the shared IK kernels and joint variable classes: a new file, or unregistering."""
    _kernels.clear()
    _joint_vars.clear()


def _kernel(avoid_singularities: bool, with_elbow: bool):
    from .. import runtime

    stack = runtime.load_solver_stack()
    if stack is None:
        raise SolverError(runtime.solver_error() or "JAX stack unavailable")

    jnp, jdc, jaxlie, jaxls, pk = (
        stack["jnp"], stack["jdc"], stack["jaxlie"], stack["jaxls"], stack["pyroki"]
    )
    key = (avoid_singularities, with_elbow, jdc)
    if key in _kernels:
        return _kernels[key]

    @jdc.jit
    def _solve(
        robot, target_wxyz, target_position, link_index, seed,
        elbow_index, elbow_position, elbow_weight,
        held_values, held_weights,
    ):
        joint_var = robot.joint_var_cls(0)
        costs = [
            pk.costs.pose_cost(
                robot,
                joint_var,
                jaxlie.SE3.from_rotation_and_translation(
                    jaxlie.SO3(target_wxyz), target_position
                ),
                link_index,
                pos_weight=POSITION_WEIGHT,
                ori_weight=ORIENTATION_WEIGHT,
            ),
            # A constraint, not a penalty: this is the headline difference
            # from the NumPy fallback.
            pk.costs.limit_constraint(robot, joint_var),
            # Keeps successive viewport solves on the same IK branch.
            pk.costs.rest_cost(joint_var, seed, REST_WEIGHT),
            # Held joints: the same residual with a per-joint weight, zero
            # everywhere nothing is held. Always present, so holding one
            # changes an array rather than the problem's shape.
            pk.costs.rest_cost(joint_var, held_values, held_weights),
        ]
        if avoid_singularities:
            costs.append(
                pk.costs.manipulability_cost(
                    robot, joint_var, link_index, MANIPULABILITY_WEIGHT
                )
            )
        if with_elbow:
            # The same pose cost, with the orientation half switched off:
            # a position-only goal, which is all an elbow target means.
            # Its rotation is ignored, so identity is as good as anything.
            costs.append(
                pk.costs.pose_cost(
                    robot,
                    joint_var,
                    jaxlie.SE3.from_rotation_and_translation(
                        jaxlie.SO3(jnp.array([1.0, 0.0, 0.0, 0.0])), elbow_position
                    ),
                    elbow_index,
                    pos_weight=elbow_weight,
                    ori_weight=0.0,
                )
            )

        problem = jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
        solution, summary = problem.analyze().solve(
            initial_vals=jaxls.VarValues.make([joint_var.with_value(seed)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
            return_summary=True,
        )
        # How many steps it took, for the readout: part of the kernel's
        # result, so it costs nothing a solve doesn't already compute.
        return solution[joint_var], summary.iterations

    _kernels[key] = (_solve, jnp)
    return _kernels[key]


# --------------------------------------------------------------------------
# small conversions (kept in NumPy so they work before JAX is loaded)
# --------------------------------------------------------------------------
def _matrix_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Rotation matrix to a (w, x, y, z) quaternion, jaxlie's convention."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        # Pick the largest diagonal element for numerical stability.
        i = int(np.argmax(np.diag(rotation)))
        j, k = (i + 1) % 3, (i + 2) % 3
        scale = np.sqrt(1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k]) * 2.0
        w = (rotation[k, j] - rotation[j, k]) / scale
        components = [0.0, 0.0, 0.0]
        components[i] = 0.25 * scale
        components[j] = (rotation[j, i] + rotation[i, j]) / scale
        components[k] = (rotation[k, i] + rotation[i, k]) / scale
        x, y, z = components
    quaternion = np.array([w, x, y, z], dtype=np.float64)
    return quaternion / (np.linalg.norm(quaternion) or 1.0)


def _wxyz_xyz_to_matrix(wxyz_xyz: np.ndarray) -> np.ndarray:
    """jaxlie's packed (w,x,y,z,x,y,z) SE3 representation to a 4x4."""
    w, x, y, z = wxyz_xyz[:4]
    matrix = np.eye(4)
    matrix[:3, :3] = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix[:3, 3] = wxyz_xyz[4:7]
    return matrix


# --------------------------------------------------------------------------
# limits
# --------------------------------------------------------------------------
_LIMIT_FIELDS = (
    ("lower_limits", "upper_limits", "velocity_limits"),
    ("lower_limits_all", "upper_limits_all", "velocity_limits_all"),
)


def with_limits(robot, limits: dict[str, tuple[float, float, float]]):
    """``robot`` with the named joints' ranges and top speeds replaced.

    ``limits`` maps a joint name to ``(lower, upper, velocity)``; joints it
    does not name keep the description's values.

    PyRoki keeps each limit as an array twice over: once per actuated joint,
    which its velocity costs read, and once over every joint, which its limit
    constraint reads. Replacing values leaves the arrays' shapes alone, so a
    solve compiled for the old values runs on the new without compiling again.
    """
    from .. import runtime

    stack = runtime.load_solver_stack()
    if stack is None:
        raise SolverError(runtime.solver_error() or "JAX stack unavailable")
    jnp, jdc = stack["jnp"], stack["jdc"]

    joints = robot.joints
    replaced = {}
    for names, fields in (
        (joints.actuated_names, _LIMIT_FIELDS[0]),
        (joints.names, _LIMIT_FIELDS[1]),
    ):
        index = {name: i for i, name in enumerate(names)}
        arrays = [np.array(getattr(joints, field), dtype=np.float32) for field in fields]
        for name, values in limits.items():
            if name in index:
                for array, value in zip(arrays, values, strict=True):
                    array[index[name]] = value
        replaced.update(
            {field: jnp.asarray(array) for field, array in zip(fields, arrays, strict=True)}
        )
    return jdc.replace(robot, joints=jdc.replace(joints, **replaced))


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------
#: PyRoki's joint variable classes, one per default configuration.
_joint_vars: dict = {}


def _shared_joint_var(stack, robot):
    """``robot`` with the joint variable class every robot with its defaults shares.

    ``Robot.from_urdf`` defines a new class each time, and the robot carries it
    as a static field, which JAX compares by identity. So every robot built --
    each rig, each rebuild of one -- was new to every kernel it went through,
    which traced and lowered again, and JAX kept each of those traces. One
    class per default configuration makes a robot built again the same robot.
    """
    jnp, jdc, jaxls = stack["jnp"], stack["jdc"], stack["jaxls"]
    default = np.asarray(robot.joint_var_cls.default_factory())
    key = (default.shape, str(default.dtype), default.tobytes(), jaxls)
    shared = _joint_vars.get(key)
    if shared is None:
        value = jnp.asarray(default)

        class JointVar(jaxls.Var, default_factory=lambda: value): ...

        shared = _joint_vars[key] = JointVar
    return jdc.replace(robot, joint_var_cls=shared)


def build(urdf, target_link_name: str) -> PyrokiSolver:
    """Compile a solver for ``urdf`` targeting ``target_link_name``."""
    from .. import runtime

    stack = runtime.load_solver_stack()
    if stack is None:
        raise SolverError(runtime.solver_error() or "JAX stack unavailable")

    robot = _shared_joint_var(stack, stack["pyroki"].Robot.from_urdf(urdf))
    names = tuple(robot.links.names)
    if target_link_name not in names:
        raise SolverError(
            f"link '{target_link_name}' is not in the robot ({len(names)} links)"
        )

    return PyrokiSolver(
        robot=robot,
        actuated_names=tuple(robot.joints.actuated_names),
        target_link_index=names.index(target_link_name),
        target_link_name=target_link_name,
    )


def measure(
    solver: PyrokiSolver, q: np.ndarray, target: np.ndarray, iterations: int
) -> SolveResult:
    """Wrap a solved configuration in a :class:`SolveResult` with real errors, and the
    iterations :meth:`PyrokiSolver.solve` took."""
    error = pose_error(solver.forward_kinematics(q), target)
    position_error = float(np.linalg.norm(error[:3]))
    rotation_error = float(np.linalg.norm(error[3:]))
    return SolveResult(
        q=q,
        converged=(
            position_error < POSITION_TOLERANCE * 10
            and rotation_error < ROTATION_TOLERANCE * 10
        ),
        position_error=position_error,
        rotation_error=rotation_error,
        iterations=int(iterations),
        backend=NAME,
    )
