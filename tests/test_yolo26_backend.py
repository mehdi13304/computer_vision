"""Tests unitaires et API pour l'intégration du pipeline YOLO26n (computer vision/)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from api.schemas import PredictionResponse
from src.yolo26_backend import get_yolo26_status, run_yolo26_pipeline

NAMES_CLS = {0: "broken_large", 1: "broken_small", 2: "contamination", 3: "good"}


def _png_bytes(size: tuple[int, int] = (200, 200), color=(240, 240, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._arr = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __len__(self) -> int:
        return len(self._arr)


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeModel:
    def __init__(self, result) -> None:
        self._result = result

    def predict(self, **kwargs):
        return [self._result]


def _make_cls_result(probs_list: list[float]):
    arr = np.array(probs_list, dtype=np.float32)
    top1 = int(np.argmax(arr))
    probs = SimpleNamespace(top1=top1, data=_FakeTensor(arr))
    return SimpleNamespace(probs=probs, names=NAMES_CLS)


def _make_seg_result(confs: list[float], masks: list[np.ndarray] | None = None):
    if not confs:
        return SimpleNamespace(boxes=None, masks=None)
    boxes = _FakeBoxes(
        xyxy=_FakeTensor(np.array([[10, 10, 80, 80]] * len(confs), dtype=np.float32)),
        conf=_FakeTensor(np.array(confs, dtype=np.float32)),
        cls=_FakeTensor(np.zeros(len(confs), dtype=np.int64)),
    )
    mask_obj = SimpleNamespace(data=_FakeTensor(np.stack(masks, axis=0))) if masks is not None else None
    return SimpleNamespace(boxes=boxes, masks=mask_obj)


def test_yolo26_pipeline_defective_with_mask():
    raw_mask = np.zeros((64, 64), dtype=np.float32)
    raw_mask[16:48, 16:48] = 1.0

    cls_model = _FakeModel(_make_cls_result([0.05, 0.10, 0.80, 0.05]))
    seg_model = _FakeModel(_make_seg_result([0.72], [raw_mask]))

    label, score, defect_type, mask_img, overlay_img = run_yolo26_pipeline(
        _png_bytes((200, 200)),
        cls_model=cls_model,
        seg_model=seg_model,
    )

    assert label == 1
    assert defect_type == "contamination"
    # max(1 - P(good)=0.95, seg_conf=0.72) == 0.95
    assert score == pytest.approx(0.95, abs=1e-5)
    assert mask_img.shape == (200, 200, 3)
    assert set(np.unique(mask_img).tolist()) == {0, 255}
    fg = mask_img[..., 0] > 0
    assert overlay_img[fg, 2].mean() > overlay_img[fg, 0].mean()


def test_yolo26_pipeline_healthy_clears_mask():
    raw_mask = np.ones((32, 32), dtype=np.float32)
    cls_model = _FakeModel(_make_cls_result([0.01, 0.02, 0.01, 0.96]))
    seg_model = _FakeModel(_make_seg_result([0.60], [raw_mask]))

    label, score, defect_type, mask_img, overlay_img = run_yolo26_pipeline(
        _png_bytes((160, 160)),
        cls_model=cls_model,
        seg_model=seg_model,
    )

    assert label == 0
    assert defect_type == "good"
    assert score == pytest.approx(0.04, abs=1e-5)
    assert mask_img.max() == 0
    assert overlay_img.shape == (160, 160, 3)


def test_yolo26_pipeline_missing_cls_weights_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="YOLO26n"):
        run_yolo26_pipeline(
            _png_bytes(),
            cls_weights=tmp_path / "missing_cls.pt",
            seg_weights=tmp_path / "missing_seg.pt",
        )


def test_get_yolo26_status_reports_keys(tmp_path):
    status = get_yolo26_status(
        cls_weights=tmp_path / "cls.pt",
        seg_weights=tmp_path / "seg.pt",
    )
    assert status["available"] is False
    assert status["cls_weights_exists"] is False
    assert status["seg_weights_exists"] is False


def test_api_predict_yolo26_returns_same_schema(monkeypatch):
    mask = np.zeros((100, 100, 3), dtype=np.uint8)
    mask[20:60, 20:60] = 255
    overlay = np.full((100, 100, 3), 120, dtype=np.uint8)

    monkeypatch.setattr(
        "api.predictor.run_yolo26_pipeline",
        lambda b: (1, 0.91, "broken_large", mask, overlay),
    )

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert "yolo26" in health.json()["models"]

    resp = client.post(
        "/predict?model=yolo26",
        files={"image": ("test.png", _png_bytes((100, 100)), "image/png")},
    )
    assert resp.status_code == 200
    parsed = PredictionResponse(**resp.json())
    assert parsed.status == "defective"
    assert parsed.anomaly_score == pytest.approx(0.91, abs=1e-5)
    assert parsed.defect_type == "broken_large"
    assert parsed.mask is not None
    assert parsed.image is not None
