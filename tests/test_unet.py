import torch

from gengifs.unet import UNet


def _model(**kwargs):
    defaults = dict(
        image_size=16,
        base_channels=32,
        channel_mult=(1, 2),
        num_res_blocks=1,
        attention_resolutions=(8,),
        num_classes=3,
        text_dim=8,
        time_dim=64,
    )
    defaults.update(kwargs)
    return UNet(**defaults)


def test_unet_shape_and_conditioning():
    model = _model()
    x = torch.randn(2, 3, 16, 16)
    t = torch.rand(2)
    y = torch.tensor([0, 1])
    text = torch.randn(2, 8)

    out = model(x, t, y=y, text=text)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()

    other = model(x, t, y=y, text=torch.randn(2, 8))
    assert not torch.allclose(out, other)


def test_unet_defaults_without_conditioning():
    model = UNet(image_size=16, base_channels=32, channel_mult=(1, 2), num_classes=0, text_dim=0)
    out = model(torch.randn(1, 3, 16, 16), torch.rand(1))
    assert out.shape == (1, 3, 16, 16)


def test_unet_null_conditions_match_explicit_nulls():
    model = _model()
    x = torch.randn(2, 3, 16, 16)
    t = torch.rand(2)
    null_y = torch.full((2,), 3, dtype=torch.long)
    null_text = torch.zeros(2, 8)
    implicit = model(x, t, y=None, text=None)
    explicit = model(x, t, y=null_y, text=null_text)
    assert torch.allclose(implicit, explicit)


def test_default_model_is_small():
    model = UNet(image_size=64)
    params = sum(p.numel() for p in model.parameters())
    assert 10_000_000 < params < 80_000_000, params
