"""Optional fixed-height deployment constraint. Does not alter simulation state."""
import numpy as np


def project_height(pva, height):
    """Project world [p;v;a] (...,3,3) onto a horizontal reference plane."""
    out = np.asarray(pva, dtype=float).copy()
    if height is not None:
        out[..., 0, 2] = height
        out[..., 1:, 2] = 0.
    return out


def height_acceleration(height, measured_z, measured_vz, kp=6.2, kd=4., limit=4.):
    """READY in NetworkControl follows acceleration, so z needs explicit feedback."""
    return float(np.clip(kp*(height-measured_z)-kd*measured_vz, -limit, limit))


def height_metrics(z, height, tolerance):
    z = np.asarray(z, dtype=float)
    error = np.abs(z-height)
    return dict(fixed_height_m=float(height), height_tolerance_m=float(tolerance),
                height_min_m=float(z.min()), height_max_m=float(z.max()),
                height_max_error_m=float(error.max()), height_rmse_m=float(np.sqrt(np.mean(error**2))),
                height_violation_samples=int(np.count_nonzero(error>tolerance)),
                height_violation=int(np.any(error>tolerance)))
