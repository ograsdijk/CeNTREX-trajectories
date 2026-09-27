"""Memory-light pointwise plate margin candidate for inverse workloads.

This module is an isolated profiling candidate; the production geometry keeps
its ordinary PyTorch implementation until benchmark and parity results justify
adoption. It computes the same signed distance to the union of the legacy pair
of semi-infinite-x plates, with a custom first-order backward that recomputes
compact masks instead of retaining the original expression graph.
"""

from __future__ import annotations

from typing import Any

import torch
from .volume_geometry import PlateElectrodes


class _PlateMargin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, center_x, center_y, start, stop, width, separation):
        params = (center_x, center_y, start, stop, width, separation)
        converted = tuple(torch.as_tensor(p, dtype=state.dtype, device=state.device) for p in params)
        cx, cy, z_start, z_stop, plate_width, plate_separation = converted

        dy = (state[:, 1] - cy).abs() - plate_width / 2
        z_center = (z_start + z_stop) / 2
        dz = (state[:, 2] - z_center).abs() - (z_stop - z_start) / 2
        half_gap = plate_separation / 2

        def sdf(qx):
            q = torch.stack((qx, dy, dz), dim=1)
            outside = torch.linalg.vector_norm(torch.clamp_min(q, 0), dim=1)
            inside = torch.minimum(torch.amax(q, dim=1), torch.zeros_like(q[:, 0]))
            return outside + inside

        right = sdf(cx + half_gap - state[:, 0])
        left = sdf(state[:, 0] - (cx - half_gap))
        margin = torch.minimum(right, left)
        ctx.param_is_tensor = tuple(isinstance(p, torch.Tensor) for p in params)
        ctx.param_spec = tuple(
            (p.device, p.dtype) if isinstance(p, torch.Tensor) else None for p in params
        )
        ctx.save_for_backward(state, *converted, right, left)
        return margin

    @staticmethod
    def backward(ctx, grad_output):
        state, cx, cy, z_start, z_stop, width, separation, right, left = ctx.saved_tensors
        half_gap = separation / 2
        dy = (state[:, 1] - cy).abs() - width / 2
        z_center = (z_start + z_stop) / 2
        dz = (state[:, 2] - z_center).abs() - (z_stop - z_start) / 2
        qx_right = cx + half_gap - state[:, 0]
        qx_left = state[:, 0] - (cx - half_gap)

        def box_sdf_gradient(qx):
            q = torch.stack((qx, dy.expand_as(qx), dz.expand_as(qx)), dim=1)
            positive = torch.clamp_min(q, 0)
            outside_norm = torch.linalg.vector_norm(positive, dim=1, keepdim=True)
            outside_gradient = positive / outside_norm.clamp_min(torch.finfo(state.dtype).tiny)
            outside_gradient = torch.where(outside_norm > 0, outside_gradient, torch.zeros_like(q))

            maximum = torch.amax(q, dim=1, keepdim=True)
            tied = q == maximum
            tie_count = tied.sum(dim=1, keepdim=True).clamp_min(1)
            inside_gradient = tied.to(state.dtype) / tie_count
            # torch.minimum(max(q), 0) shares its derivative at equality.
            inside_factor = torch.where(maximum < 0, 1.0, torch.where(maximum == 0, 0.5, 0.0))
            return outside_gradient + inside_factor * inside_gradient

        grad_right_q = box_sdf_gradient(qx_right)
        grad_left_q = box_sdf_gradient(qx_left)
        right_weight = torch.where(right < left, 1.0, torch.where(right == left, 0.5, 0.0))
        left_weight = 1.0 - right_weight
        gqx_right = grad_output * right_weight * grad_right_q[:, 0]
        gqx_left = grad_output * left_weight * grad_left_q[:, 0]
        gy = grad_output * (
            right_weight * grad_right_q[:, 1] + left_weight * grad_left_q[:, 1]
        ) * torch.sign(state[:, 1] - cy)
        gdz = grad_output * (
            right_weight * grad_right_q[:, 2] + left_weight * grad_left_q[:, 2]
        )
        z_sign = torch.sign(state[:, 2] - z_center)
        gz = gdz * z_sign

        grad_state = torch.zeros_like(state)
        grad_state[:, 0] = -gqx_right + gqx_left
        grad_state[:, 1] = gy
        grad_state[:, 2] = gz

        param_grads = (
            (gqx_right - gqx_left).sum(),
            -gy.sum(),
            (gdz * (0.5 - 0.5 * z_sign)).sum(),
            (gdz * (-0.5 - 0.5 * z_sign)).sum(),
            -0.5 * (
                grad_output
                * (
                    right_weight * grad_right_q[:, 1]
                    + left_weight * grad_left_q[:, 1]
                )
            ).sum(),
            0.5 * (gqx_right + gqx_left).sum(),
        )
        returned = []
        for gradient, is_tensor, spec in zip(param_grads, ctx.param_is_tensor, ctx.param_spec):
            if not is_tensor:
                returned.append(None)
            else:
                device, dtype = spec
                returned.append(gradient.to(device=device, dtype=dtype))
        return (grad_state, *returned)


def optimized_plate_margin(state: Any, plate: Any):
    """Evaluate ``PlateElectrodes.signed_margin`` with a memory-light backward.

    This candidate preserves the first-order signed-distance gradients away
    from nondifferentiable geometric ties. It is intended for profiling and
    parity testing before any production integration.
    """
    if getattr(state, "ndim", None) != 2 or state.shape[1] != 6:
        raise ValueError("state must have shape [N, 6]")
    return _PlateMargin.apply(
        state, plate.x, plate.y, plate.start, plate.stop, plate.width, plate.separation
    )


class MemoryLightPlateElectrodes(PlateElectrodes):
    """Opt-in plate geometry with a recomputing first-order margin backward.

    Forward values and first-order gradients match :class:`PlateElectrodes`,
    including equal-distance tie sharing. The backward is intended for
    first-order inverse optimization; higher-order gradient behavior is not a
    supported contract. The default :class:`PlateElectrodes` implementation is
    unchanged.
    """

    def signed_margin(self, state: Any):
        self._check_state(state)
        return optimized_plate_margin(state, self)
