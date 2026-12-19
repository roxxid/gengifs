import numpy as np
from PIL import Image

from gengifs.data import SpriteDataset, prepare_images


def _write_fixture(src):
    (src / "cats").mkdir(parents=True)
    (src / "dogs").mkdir(parents=True)
    Image.new("RGBA", (8, 8), (255, 0, 0, 128)).save(src / "cats" / "a.png")
    Image.new("RGB", (16, 16), (0, 255, 0)).save(src / "dogs" / "b.png")


def test_prepare_and_load(tmp_path):
    src = tmp_path / "src"
    _write_fixture(src)
    out = prepare_images(src, tmp_path / "data.npz", size=8)

    with np.load(out) as data:
        assert data["images"].shape == (2, 8, 8, 3)
        assert data["images"].dtype == np.uint8
        assert sorted(data["labels"].tolist()) == [0, 1]
        assert sorted(data["classes"].tolist()) == ["cats", "dogs"]

    dataset = SpriteDataset(out, hflip=False)
    assert len(dataset) == 2
    item = dataset[0]
    assert item["image"].shape == (3, 8, 8)
    assert item["image"].min() >= -1.0 and item["image"].max() <= 1.0
    assert item["label"] in (0, 1)


def test_prepare_with_captions(tmp_path):
    src = tmp_path / "src"
    _write_fixture(src)
    out = prepare_images(
        src,
        tmp_path / "data.npz",
        size=8,
        captions={"cats/a.png": "a red cat", "b.png": "a green dog"},
    )
    with np.load(out) as data:
        assert list(data["captions"]) == ["a red cat", "a green dog"]


def test_dataset_reads_text_embeddings_and_model(tmp_path):
    src = tmp_path / "src"
    _write_fixture(src)
    out = prepare_images(src, tmp_path / "data.npz", size=8)
    with np.load(out) as data:
        payload = {key: data[key] for key in data.files}
    payload["text_emb"] = np.zeros((2, 4), dtype=np.float32)
    payload["text_model"] = np.array("some-clip", dtype=str)
    np.savez_compressed(out, **payload)

    dataset = SpriteDataset(out, hflip=False)
    assert dataset.text is not None and dataset.text.shape == (2, 4)
    assert dataset.text_model == "some-clip"
    assert dataset[0]["text"].shape == (4,)
