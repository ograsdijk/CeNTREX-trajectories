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


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("sample", (sample_normal, sample_uniform))
def test_samples_do_not_depend_on_the_number_of_threads(sample, dtype):
    threads = torch.get_num_threads()
    try:
        draws = []
        for count in (1, 3, 8):
            torch.set_num_threads(count)
            generator = torch.Generator().manual_seed(7)
            draws.append(sample((70_001, 3), dtype=dtype, generator=generator))
    finally:
        torch.set_num_threads(threads)
    assert torch.equal(draws[0], draws[1]) and torch.equal(draws[0], draws[2])
    # No block repeats another one, and the next draw differs
    blocks = draws[0].flatten()[: 3 * 65_536].reshape(3, -1)
    assert not (blocks[0] == blocks[1]).all() and not (blocks[1] == blocks[2]).all()
    assert not torch.equal(sample((70_001, 3), dtype=dtype, generator=generator), draws[2])


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_samples_follow_the_requested_distribution(dtype):
    from scipy import stats

    generator = torch.Generator().manual_seed(11)
    normal = sample_normal((200_000, 2), mean=1.5, std=0.4, dtype=dtype, generator=generator)
    uniform = sample_uniform((200_000, 2), low=2.0, high=5.0, dtype=dtype, generator=generator)
    for column in range(2):
        assert stats.kstest((normal[:, column].numpy() - 1.5) / 0.4, "norm").pvalue > 1e-3
        assert stats.kstest((uniform[:, column].numpy() - 2) / 3, "uniform").pvalue > 1e-3
    for samples in (normal, uniform):
        assert abs(torch.corrcoef(samples.T.double())[0, 1]) < 0.01


def test_sampling_uses_the_global_seed_and_accepts_empty_and_half_precision_shapes():
    torch.manual_seed(5)
    first = sample_normal(10)
    torch.manual_seed(5)
    assert torch.equal(first, sample_normal(10))
    assert not torch.equal(first, sample_normal(10))
    assert sample_uniform((0, 6)).shape == (0, 6)
    assert sample_normal(()).shape == ()
    assert sample_uniform(8, dtype=torch.float16).dtype == torch.float16


def test_sampling_validates_scalar_bounds_shapes_and_generator_device():
    with pytest.raises(ValueError, match="std"):
        sample_normal(4, std=-1.0)
    with pytest.raises(ValueError, match="high bound"):
        sample_uniform(4, low=2.0, high=1.0)
    with pytest.raises(ValueError, match="cannot broadcast"):
        sample_normal((2, 3), mean=torch.ones(4))
    with pytest.raises(ValueError, match="generator is on"):
        sample_normal(4, device="meta", generator=torch.Generator(device="cpu"))
