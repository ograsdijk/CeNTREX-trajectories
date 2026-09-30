"""Checks for generic device-native random sampling primitives."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from centrex_trajectories.source_generation import sample_normal, sample_uniform  # noqa: E402


def test_device_native_sampling_is_seeded_and_respects_requested_shape_dtype():
    generator_a = torch.Generator(device="cpu").manual_seed(321)
    generator_b = torch.Generator(device="cpu").manual_seed(321)
    normal_a = sample_normal((128, 2), std=0.5, dtype=torch.float32, generator=generator_a)
    normal_b = sample_normal((128, 2), std=0.5, dtype=torch.float32, generator=generator_b)
    assert normal_a.shape == (128, 2)
    assert normal_a.device.type == "cpu"
    assert normal_a.dtype == torch.float32
    torch.testing.assert_close(normal_a, normal_b, rtol=0.0, atol=0.0)

    uniform = sample_uniform(128, low=120.0, high=180.0, generator=torch.Generator().manual_seed(4))
    assert uniform.shape == (128,)
    assert uniform.min() >= 120.0
    assert uniform.max() < 180.0


def test_tensor_distribution_parameters_keep_reparameterized_gradients():
    mean = torch.tensor(-0.2, dtype=torch.float64, requires_grad=True)
    std = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    normal = sample_normal(
        32, mean=mean, std=std,
        generator=torch.Generator().manual_seed(12),
    )
    mean_grad, std_grad = torch.autograd.grad(normal.sum(), (mean, std))
    torch.testing.assert_close(mean_grad, torch.tensor(32.0, dtype=torch.float64))
    assert torch.isfinite(std_grad)

    low = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    high = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
    uniform = sample_uniform(
        32, low=low, high=high,
        generator=torch.Generator().manual_seed(13),
    )
    low_grad, high_grad = torch.autograd.grad(uniform.sum(), (low, high))
    assert low_grad > 0
    assert high_grad > 0
    torch.testing.assert_close(low_grad + high_grad, torch.tensor(32.0, dtype=torch.float64))


def test_sampling_validates_scalar_bounds_shapes_and_generator_device():
    with pytest.raises(ValueError, match="std"):
        sample_normal(4, std=-1.0)
    with pytest.raises(ValueError, match="high bound"):
        sample_uniform(4, low=2.0, high=1.0)
    with pytest.raises(ValueError, match="cannot broadcast"):
        sample_normal((2, 3), mean=torch.ones(4))
    with pytest.raises(ValueError, match="generator is on"):
        sample_normal(4, device="meta", generator=torch.Generator(device="cpu"))
