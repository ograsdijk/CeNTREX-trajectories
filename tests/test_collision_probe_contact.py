"""Contact localization for the finite-probe collision fallback."""

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.differentiable import ForceComponent, propagate_z_hard  # noqa: E402
from centrex_trajectories.volume_geometry import Bore  # noqa: E402


class ConstantButUnclassifiedForce(ForceComponent):
    """Constant acceleration that deliberately uses the general force path."""

    def acceleration(self, time, state):
        acceleration = torch.zeros_like(state[:, 3:6])
        acceleration[:, 0] = -8.0
        return acceleration


class WrappedBore:
    """Custom geometry exercises Hermite probing instead of analytic events."""

    def __init__(self):
        self.bore = Bore(0.0, 0.0, 0.0, 1.0, 0.5)
        self.start, self.stop = self.bore.start, self.bore.stop

    def signed_margin(self, state):
        return self.bore.signed_margin(state)


def test_probe_bracket_is_refined_to_first_wall_contact_state():
    # RK4 gives x(z) = 4z(1-z) exactly in one step. The trajectory crosses
    # the wall twice while both endpoints are clear; the first contact is
    # inside a coarse probe interval and must be localized from that bracket.
    state = torch.tensor([[0.0, 0.0, 0.0, 4.0, 0.0, 1.0]], dtype=torch.float64)
    result = propagate_z_hard(
        state,
        1.0,
        steps_per_m=1,
        forces=(ConstantButUnclassifiedForce(),),
        volumes=(WrappedBore(),),
        collision_substeps=8,
    )

    contact_z = (1.0 - 2.0**-0.5) / 2.0
    assert result.hard_survival.tolist() == [False]
    assert result.rejection_kind.tolist() == [2]
    assert result.rejection_z.item() == pytest.approx(contact_z, abs=1e-8)
    assert result.rejection_state[0, 0].item() == pytest.approx(0.5, abs=1e-8)
    assert result.rejection_state[0, 2].item() == pytest.approx(contact_z, abs=1e-8)
