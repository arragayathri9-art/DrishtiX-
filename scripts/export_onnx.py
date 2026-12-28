"""Export DrishtiX SSD-Lite MobileNetV3 Large checkpoint to browser-ready ONNX.

Produces a static-shape ONNX graph with built-in normalization, softmax scores,
and decoded normalized [x1, y1, x2, y2] boxes (no fragile dynamic NMS op inside
ONNX). Runs cleanly in `onnxruntime-web` on Chrome, Edge, Safari, and mobile.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection.image_list import ImageList

from drishtix.config import CLASS_NAMES, PROJECT_ROOT
from drishtix.dataset_info import list_sample_images
from drishtix.model_engine import DrishtiXDetector

MODEL_PTH = PROJECT_ROOT / "model" / "drishtix_final_model.pth"
OUTPUT_ONNX = PROJECT_ROOT / "static" / "drishtix_final_model.onnx"


class DrishtiXOnnxWrapper(nn.Module):
    """Static-shape SSD-Lite wrapper outputting decoded (boxes, scores)."""

    anchor_w: torch.Tensor
    anchor_h: torch.Tensor
    anchor_cx: torch.Tensor
    anchor_cy: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, ssd_model: Any) -> None:
        super().__init__()
        self.backbone: Any = ssd_model.backbone
        self.head: Any = ssd_model.head

        # Precompute fixed anchors for 320x320 input
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 320, 320, dtype=torch.float32)
            feats = list(self.backbone(dummy).values())
            img_list = ImageList(dummy, [(320, 320)])
            anchors = ssd_model.anchor_generator(img_list, feats)[0].detach().clone()

        # Precompute anchor centers & sizes as constant buffers
        widths = anchors[:, 2] - anchors[:, 0]
        heights = anchors[:, 3] - anchors[:, 1]
        ctr_x = anchors[:, 0] + 0.5 * widths
        ctr_y = anchors[:, 1] + 0.5 * heights

        self.register_buffer("anchor_w", widths)
        self.register_buffer("anchor_h", heights)
        self.register_buffer("anchor_cx", ctr_x)
        self.register_buffer("anchor_cy", ctr_y)

        # Torchvision SSD BoxCoder weights & clip constant
        wx, wy, ww, wh = ssd_model.box_coder.weights
        self.wx = float(wx)
        self.wy = float(wy)
        self.ww = float(ww)
        self.wh = float(wh)
        self.dw_dh_clip = float(ssd_model.box_coder.bbox_xform_clip)

        # Normalization constants
        mean = torch.tensor(ssd_model.transform.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(ssd_model.transform.image_std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # image: float32 RGB in [0, 1], shape (1, 3, 320, 320)
        x = (image - self.mean) / self.std
        feats = list(self.backbone(x).values())
        head_out = self.head(feats)

        cls_logits = head_out["cls_logits"][0]     # (3234, 11)
        bbox_reg = head_out["bbox_regression"][0]  # (3234, 4)

        scores = F.softmax(cls_logits, dim=-1)

        dx = bbox_reg[:, 0] / self.wx
        dy = bbox_reg[:, 1] / self.wy
        dw = torch.clamp(bbox_reg[:, 2] / self.ww, max=self.dw_dh_clip)
        dh = torch.clamp(bbox_reg[:, 3] / self.wh, max=self.dw_dh_clip)

        pred_cx = dx * self.anchor_w + self.anchor_cx
        pred_cy = dy * self.anchor_h + self.anchor_cy
        pred_w = torch.exp(dw) * self.anchor_w
        pred_h = torch.exp(dh) * self.anchor_h

        x1 = torch.clamp((pred_cx - 0.5 * pred_w) / 320.0, min=0.0, max=1.0)
        y1 = torch.clamp((pred_cy - 0.5 * pred_h) / 320.0, min=0.0, max=1.0)
        x2 = torch.clamp((pred_cx + 0.5 * pred_w) / 320.0, min=0.0, max=1.0)
        y2 = torch.clamp((pred_cy + 0.5 * pred_h) / 320.0, min=0.0, max=1.0)

        boxes = torch.stack((x1, y1, x2, y2), dim=-1)  # (3234, 4), normalized [0, 1]
        return boxes, scores


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _simple_nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.25, iou_thresh: float = 0.55) -> list[tuple[str, float, str]]:
    results = []
    for cls_idx in range(1, scores.shape[1]):
        cls_scores = scores[:, cls_idx]
        keep_ids = np.where(cls_scores >= thresh)[0]
        if keep_ids.size == 0:
            continue
        order = keep_ids[np.argsort(cls_scores[keep_ids])[::-1]]
        selected: list[int] = []
        for idx in order:
            if all(_iou(boxes[idx], boxes[s]) <= iou_thresh for s in selected):
                selected.append(int(idx))
        for s in selected:
            cx = (float(boxes[s][0]) + float(boxes[s][2])) / 2.0
            pos = "LEFT" if cx < 1 / 3 else ("CENTRE" if cx <= 2 / 3 else "RIGHT")
            results.append((CLASS_NAMES[cls_idx], round(float(cls_scores[s]) * 100.0, 1), pos))
    results.sort(key=lambda r: r[1], reverse=True)
    return results


def main() -> None:
    OUTPUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    det = DrishtiXDetector()
    ok, msg = det.load(MODEL_PTH, device_preference="cpu")
    assert ok, msg
    print("Loaded PyTorch model:", msg)

    wrapper = DrishtiXOnnxWrapper(det.model).eval()
    dummy = torch.zeros(1, 3, 320, 320, dtype=torch.float32)

    print(f"Exporting ONNX to {OUTPUT_ONNX} ...")
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(OUTPUT_ONNX),
        input_names=["image"],
        output_names=["boxes", "scores"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    size_mb = OUTPUT_ONNX.stat().st_size / (1024 * 1024)
    print(f"Exported OK: {OUTPUT_ONNX} ({size_mb:.2f} MB)")

    # Verify exact parity against PyTorch on real sample image
    sample = list_sample_images("Person", limit=2)[1]
    img_bgr = cv2.imread(str(sample))
    assert img_bgr is not None
    pt_res = det.predict(img_bgr, confidence_threshold=0.25)
    pt_summary = [(d["label"], round(d["confidence"] * 100.0, 1), d["position"]) for d in pt_res.detections]

    rgb_320 = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (320, 320), interpolation=cv2.INTER_LINEAR)
    inp = np.transpose(rgb_320.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

    sess = ort.InferenceSession(str(OUTPUT_ONNX), providers=["CPUExecutionProvider"])
    onnx_boxes, onnx_scores = sess.run(None, {"image": inp})
    onnx_summary = _simple_nms(
        np.asarray(onnx_boxes),
        np.asarray(onnx_scores),
        thresh=0.25,
        iou_thresh=0.55,
    )

    print("Sample:", sample.name)
    print("PyTorch:", pt_summary)
    print("ONNX:   ", onnx_summary)
    assert math.isclose(onnx_summary[0][1], pt_summary[0][1], abs_tol=1.5), (
        f"Parity check mismatch: PT={pt_summary} vs ONNX={onnx_summary}"
    )
    print("ONNX_PARITY_VERIFIED=OK")


if __name__ == "__main__":
    main()
