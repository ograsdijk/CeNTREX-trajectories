"""Run the tests of the propagators with a chosen default backend."""

from centrex_trajectories import propagate_z, propagate_z_hard


def pytest_addoption(parser):
    parser.addoption(
        "--backend", choices=("auto", "torch", "rust"), default="auto",
        help="default backend of propagate_z and propagate_z_hard during the tests",
    )


def pytest_configure(config):
    for function in (propagate_z, propagate_z_hard):
        function.__kwdefaults__["backend"] = config.getoption("--backend")
