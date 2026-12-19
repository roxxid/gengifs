from PIL import Image

from gengifs import cli


def _make_dataset(tmp_path):
    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    (src / "b").mkdir(parents=True)
    pixels = [
        ("a/0", (255, 0, 0)),
        ("a/1", (200, 0, 0)),
        ("b/0", (0, 255, 0)),
        ("b/1", (0, 200, 0)),
    ]
    for name, color in pixels:
        Image.new("RGB", (8, 8), color).save(src / f"{name}.png")
    data = tmp_path / "data.npz"
    assert cli.main(["prepare", "--source", str(src), "--out", str(data), "--size", "8"]) == 0
    return data


def test_train_and_sample_end_to_end(tmp_path):
    data = _make_dataset(tmp_path)
    out = tmp_path / "run"
    assert (
        cli.main(
            [
                "train",
                "--data",
                str(data),
                "--out",
                str(out),
                "--base-channels",
                "8",
                "--channel-mult",
                "1",
                "2",
                "--num-res-blocks",
                "1",
                "--attention-resolutions",
                "4",
                "--time-dim",
                "32",
                "--batch-size",
                "2",
                "--steps",
                "2",
                "--log-every",
                "1",
                "--save-every",
                "2",
                "--device",
                "cpu",
                "--no-amp",
                "--seed",
                "0",
            ]
        )
        == 0
    )
    ckpt = out / "ckpt_latest.pt"
    assert ckpt.exists()

    png = tmp_path / "grid.png"
    assert (
        cli.main(
            [
                "sample",
                "--ckpt",
                str(ckpt),
                "--num",
                "2",
                "--class-id",
                "0",
                "--steps",
                "2",
                "--guidance",
                "2.0",
                "--seed",
                "0",
                "--device",
                "cpu",
                "--out",
                str(png),
            ]
        )
        == 0
    )
    assert png.exists()
    assert Image.open(png).size == (16, 8)
