import torch

from gengifs.flow import euler_ode, flow_targets, sample_timesteps


def test_timesteps_in_unit_interval():
    t = sample_timesteps(100, torch.device("cpu"))
    assert t.shape == (100,)
    assert torch.all(t >= 0) and torch.all(t <= 1)


def test_flow_targets_endpoints():
    x0 = torch.zeros(2, 3, 4, 4)
    noise = torch.ones(2, 3, 4, 4)
    t = torch.tensor([0.0, 1.0])
    xt, velocity = flow_targets(x0, t, noise=noise)
    assert torch.allclose(xt[0], torch.zeros_like(xt[0]))
    assert torch.allclose(xt[1], torch.ones_like(xt[1]))
    assert torch.allclose(velocity, torch.ones_like(velocity))


def test_euler_integrates_constant_velocity():
    shape = (2, 3, 4, 4)
    velocity = torch.full(shape, 0.5)

    def model_fn(x, t):
        return velocity

    out = euler_ode(
        model_fn,
        shape,
        steps=4,
        device="cpu",
        generator=torch.Generator().manual_seed(0),
    )
    expected = torch.randn(shape, generator=torch.Generator().manual_seed(0)) - 0.5
    assert torch.allclose(out, expected, atol=1e-5)
