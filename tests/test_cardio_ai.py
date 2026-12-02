import cv2
import numpy as np
import pytest

from cardio_ai.config import CLASSES, IMG_HEIGHT, IMG_WIDTH, MODEL_PATH
from cardio_ai.data import build_groups, unique_indices
from cardio_ai.preprocessing import preprocess, quality_warning


def fake_ecg(header=""):
    page = np.full((786, 1106, 3), 255, np.uint8)
    cv2.rectangle(page, (34, 142), (1082, 752), (255, 170, 170), 2)
    for x in range(40, 1080, 8):
        cv2.line(page, (x, 144), (x, 750), (250, 215, 215), 1)
    for y in (230, 380, 530, 680):
        points = [(x, y - (40 if x % 70 < 4 else 0)) for x in range(70, 1050)]
        cv2.polylines(page, [np.array(points, np.int32)], False, (0, 0, 0), 2)
    cv2.putText(page, header, (34, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return page


def test_shape_and_panel():
    result = preprocess(fake_ecg())
    assert result.image.shape == (IMG_HEIGHT, IMG_WIDTH)
    assert result.panel_found and quality_warning(result) is None


def test_header_is_invisible_to_the_model():
    a, b = preprocess(fake_ecg("ID 111111")), preprocess(fake_ecg("ID 987654"))
    assert np.array_equal(a.image, b.image)


def test_grid_is_removed():
    grid_only = np.full((400, 700, 3), 255, np.uint8)
    grid_only[:, ::8] = (250, 215, 215)
    assert preprocess(grid_only).ink_ratio == 0


def test_channel_formats():
    page = fake_ecg()
    rgba = np.dstack([page, np.full(page.shape[:2], 255, np.uint8)])
    assert np.array_equal(preprocess(page).image, preprocess(rgba).image)
    gray = preprocess(cv2.cvtColor(page, cv2.COLOR_RGB2GRAY))
    assert not gray.panel_found and quality_warning(gray)


def test_blank_image_warns_and_tiny_image_fails():
    assert quality_warning(preprocess(np.full((500, 700, 3), 255, np.uint8)))
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10, 3), np.uint8))


def test_noise_is_flagged():
    noise = np.random.default_rng(0).integers(0, 255, (500, 700, 3), dtype=np.uint8)
    assert quality_warning(preprocess(noise))


def test_groups_are_transitive():
    groups = build_groups(4, [(0, 1)], [(1, 2)])
    assert groups[0] == groups[1] == groups[2] != groups[3]


def test_deduplication(tmp_path):
    files = []
    for name, content in (("a", b"1"), ("b", b"1"), ("c", b"2")):
        files.append(tmp_path / name)
        files[-1].write_bytes(content)
    assert unique_indices(files, np.array([0, 0, 1])).tolist() == [0, 2]
    with pytest.raises(ValueError):
        unique_indices(files, np.array([0, 1, 1]))


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="modèle absent")
def test_model_returns_real_probabilities():
    from cardio_ai.inference import ECGClassifier
    classifier = ECGClassifier()
    prediction = classifier.predict(fake_ecg())
    raw = classifier.model.predict(
        preprocess(fake_ecg()).image[None, ..., None].astype("float32"), verbose=0)[0]
    # régression : un second softmax écraserait les scores sous 0,475
    np.testing.assert_allclose(list(prediction.probabilities.values()), raw, atol=1e-3)
    assert list(prediction.probabilities) == CLASSES
    assert prediction.heatmap.ndim == 3
