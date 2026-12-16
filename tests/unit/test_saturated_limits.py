"""Saturated limits in the NumPy fallback: a joint at its limit sits the step out."""

from __future__ import annotations

import numpy as np
import pytest

from ..conftest import load_addon_module

chain_mod = load_addon_module("solver.chain")
numpy_backend = load_addon_module("solver.numpy_backend")


def _two_rails():
    """A short rail and a long one, both along Y, then a planar two-link arm.

    The two rails move the tool along Y alike, so either can do the other's
    share: the simplest redundant chain. The short one runs out at 0.1 m.
    """
    rest = np.stack([np.eye(4) for _ in range(4)])
    rest[2][0, 3] = 0.4
    rest[3][0, 3] = 0.4
    tool = np.eye(4)
    tool[0, 3] = 0.4
    return chain_mod.Chain(
        bone_names=["short_rail", "long_rail", "j1", "j2"],
        is_revolute=np.array([False, False, True, True]),
        rest_relative=rest,
        tool_offset=tool,
        lower=np.array([-0.1, -1.5, -np.pi, -np.pi]),
        upper=np.array([0.1, 1.5, np.pi, np.pi]),
        limited=np.ones(4, dtype=bool),
    )


#: 0.5 m along Y: more than the short rail's 0.1, so the long rail has to take the rest.
GOAL_Q = np.array([0.1, 0.4, 0.9, -1.1])
SEED = np.array([0.0, 0.0, 0.5, -0.5])


def test_a_joint_at_its_limit_leaves_its_share_to_the_others():
    """Clamped, the short rail is given half of every step and keeps only what
    takes it to its limit, so the error halves each iteration: six aren't enough.
    Saturated, it sits out a step that would take it past, and the long rail
    takes the whole of it."""
    chain = _two_rails()
    target = chain.forward(GOAL_Q)

    clamped = numpy_backend.solve(chain, SEED, target, max_iterations=6)
    saturated = numpy_backend.solve(chain, SEED, target, max_iterations=6, saturate=True)

    assert not clamped.converged, "precondition: clamped, six iterations fall short"
    assert clamped.q[0] == pytest.approx(0.1), "precondition: the short rail at its limit"
    assert saturated.converged
    assert np.allclose(chain.forward(saturated.q), target, atol=1e-4)
    assert -0.1 <= saturated.q[0] <= 0.1
    assert saturated.q[0] + saturated.q[1] == pytest.approx(0.5, abs=1e-4)


def test_a_solve_that_meets_no_limit_is_unchanged():
    """Saturating changes nothing until a step would take a joint past its limit."""
    chain = _two_rails()
    target = chain.forward(np.array([0.05, 0.05, 0.9, -1.1]))

    clamped = numpy_backend.solve(chain, SEED, target)
    saturated = numpy_backend.solve(chain, SEED, target, saturate=True)

    assert clamped.converged
    assert np.array_equal(saturated.q, clamped.q)
    assert saturated.iterations == clamped.iterations


def test_a_held_joint_stays_held():
    """Held joints are left out from the start, and stay exactly as seeded."""
    chain = _two_rails()
    held = np.array([False, True, False, False])
    seed = SEED.copy()
    seed[1] = 0.4

    result = numpy_backend.solve(
        chain, seed, chain.forward(GOAL_Q), held=held, saturate=True
    )

    assert result.q[1] == 0.4
    assert result.converged
    assert result.q[0] == pytest.approx(0.1, abs=1e-4)
