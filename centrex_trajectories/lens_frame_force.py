"""Force activation in the same tilted coordinates as a finite lens bore.

The field's fitted axial span and validity radius can differ from the physical
electrode bore. Pass a separate :class:`TiltedBore` to ``volumes`` for physical
rejection; this region only limits where the fitted force is evaluated.
"""

from __future__ import annotations

from typing import Any

from .volume_geometry import TiltedBore, _parameter, _torch

__all__ = ["LensFrameSegment"]


class LensFrameSegment:
    """Apply ``force`` inside a finite, tilted lens-frame field region.

    ``region`` supplies the frame, local axial bounds, and a radius within
    which the fitted transverse polynomial is trusted. Its radius is a field
    validity guard, not a physical collision surface. Use a second, mechanical
    ``TiltedBore`` in ``volumes`` to reject electrode contacts.
    """

    def __init__(self, force: Any, region: TiltedBore):
        if not isinstance(region, TiltedBore):
            raise TypeError("region must be a TiltedBore")
        self.force = force
        self.region = region

    def lab_z_bounds(self):
        """Conservative global-z bounds for the propagation scheduler."""
        return self.region.lab_z_bounds()

    def acceleration(self, time: Any, state: Any):
        """Evaluate the fitted force only within its lens-frame validity region."""
        torch = _torch()
        local = self.region.lens_frame_state(state)
        start = _parameter(self.region.start, state)
        stop = _parameter(self.region.stop, state)
        radius = _parameter(self.region.radius, state)
        active = (
            (local[:, 2] >= start)
            & (local[:, 2] <= stop)
            & (local[:, :2].square().sum(dim=1) <= radius.square())
        )

        # Keep inactive rows inside the field fit's valid transverse domain
        # before evaluating the force. Masking only the returned acceleration
        # still allows an off-axis polynomial to overflow at RK stage states.
        safe_local_z = local[:, 2].clamp(min=start, max=stop)
        tilt = _parameter(self.region.tilt, state)
        cy = _parameter(self.region.y, state)
        cx = _parameter(self.region.x, state)
        pivot = _parameter(self.region.pivot_z, state)
        safe_position = torch.stack(
            (
                cx.expand_as(safe_local_z),
                cy + torch.sin(tilt) * safe_local_z,
                pivot + torch.cos(tilt) * safe_local_z,
            ),
            dim=1,
        )
        safe_state = torch.cat((safe_position, state[:, 3:]), dim=1)
        evaluated_state = torch.where(active[:, None], state, safe_state)
        acceleration = self.force.acceleration(time, evaluated_state)
        return torch.where(active[:, None], acceleration, torch.zeros_like(acceleration))
