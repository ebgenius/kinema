"""Common types for Kinema's IK backends.

NumPy provides damped least squares for explicit NumPy solves, deferred
compiles and failures. PyRoki handles joint limits in the nonlinear solve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SolveResult:
    """Outcome of one IK solve."""

    q: np.ndarray
    converged: bool
    position_error: float
    rotation_error: float
    iterations: int
    backend: str

    @property
    def summary(self) -> str:
        return (
            f"{self.backend}: {'converged' if self.converged else 'no solution'} "
            f"({self.position_error * 1000:.2f} mm, "
            f"{np.degrees(self.rotation_error):.2f}°, {self.iterations} it)"
        )


#: Convergence thresholds. A tenth of a millimetre and a hundredth of a degree
#: are already well below what a render can show; tighter just burns iterations.
POSITION_TOLERANCE = 1e-4
ROTATION_TOLERANCE = 1e-4


class SolverError(RuntimeError):
    """A backend could not be prepared (missing dependency, bad rig)."""
