"""Lightweight YOLO11n viewport locator for the auction board.

The fixed ``1280x720`` ROI table assumes a clean 16:9 game frame.  Real
captures are often a phone screencast (``scrcpy``) with a title bar and a
task-bar, or a multi-screen desktop where the game is only one window.  Both
resize the board into a different sub-rectangle, which silently breaks every
ROI lookup.

``data/models/zzz_yolo11n_v2_1.onnx`` was trained on those raw captures.  This
module turns its six classes into a viewport transform:

* ``board_grid`` is the anchor (the model is weak on the confirmation screen,
  so callers must treat a missing board as "no transform" and fall back to the
  legacy resize);
* ``clue_card`` / ``final_bid_panel`` must sit to the right of the board and
  ``player_avatar`` to the left, which removes the false positives from the
  web page that shares a multi-screen desktop;
* when at least two avatars or clue cards survive, missed slots are completed
  on an equidistant y-step grid, so one weak detection cannot skew the scale.

Only inference is used: no input injection and no game memory access.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CLASS_NAMES: Tuple[str, ...] = (
    "board_grid",
    "revealed_item",
    "dashed_anchor",
    "clue_card",
    "final_bid_panel",
    "player_avatar",
)

# Canonical 720p geometry (see data/roi_config.json and vision.GRID_XS/YS).
BOARD_REF: Tuple[float, float, float, float] = (177.5, 157.5, 718.5, 609.5)
CLUE_CARD_CENTERS_X: float = (775 + 1185) / 2.0
CLUE_CARD_CENTERS_Y: Tuple[float, ...] = (230.0, 370.0, 510.0)
AVATAR_CENTERS_X: float = (20 + 270) / 2.0
AVATAR_CENTERS_Y: Tuple[float, ...] = (191.0, 327.0, 463.0, 601.0)

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "models" / "zzz_yolo11n_v2_1.onnx"
)


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    label: str
    synthetic: bool = False

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass(frozen=True)
class ViewportTransform:
    """Crop rectangle in source pixels plus the scale that fills 720p."""

    x0: float
    y0: float
    x1: float
    y1: float
    sx: float
    sy: float
    board_score: float = 0.0
    source_size: Tuple[int, int] = (0, 0)
    completed_avatars: int = 0
    completed_cards: int = 0

    @classmethod
    def identity(cls, size: Tuple[int, int] = (720, 1280)) -> "ViewportTransform":
        h, w = size[:2]
        return cls(0.0, 0.0, float(w), float(h), w / 1280.0, h / 720.0)

    @property
    def meaningful(self) -> bool:
        """A plain resize is already correct for a 16:9 frame."""
        w = self.x1 - self.x0
        h = self.y1 - self.y0
        return (
            abs(self.sx - 1.0) > 0.02
            or abs(self.sy - 1.0) > 0.02
            or self.x0 > 2.0
            or self.y0 > 2.0
            or abs(w - 1280.0) > 4.0
            or abs(h - 720.0) > 4.0
        )

    def crop(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        x0 = max(0, min(w - 1, int(round(self.x0))))
        y0 = max(0, min(h - 1, int(round(self.y0))))
        x1 = max(x0 + 2, min(w, int(round(self.x1))))
        y1 = max(y0 + 2, min(h, int(round(self.y1))))
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        interp = cv2.INTER_AREA if crop.shape[1] > 1280 else cv2.INTER_LINEAR
        return cv2.resize(crop, (1280, 720), interpolation=interp)

    def map_point(self, x: float, y: float) -> Tuple[float, float]:
        return (x - self.x0) * 1280.0 / max(1e-6, self.x1 - self.x0), (
            (y - self.y0) * 720.0 / max(1e-6, self.y1 - self.y0)
        )

    def as_dict(self) -> Dict[str, float]:
        return {
            "x0": round(self.x0, 2),
            "y0": round(self.y0, 2),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "sx": round(self.sx, 4),
            "sy": round(self.sy, 4),
            "board_score": round(self.board_score, 4),
            "completed_avatars": self.completed_avatars,
            "completed_cards": self.completed_cards,
        }


def _letterbox(
    frame: np.ndarray, size: int = 640
) -> Tuple[np.ndarray, float, int, int]:
    h, w = frame.shape[:2]
    r = min(size / max(1, w), size / max(1, h))
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, r, pad_x, pad_y


def _nms(boxes: Sequence[Box], iou_thr: float = 0.45) -> List[Box]:
    if not boxes:
        return []
    xywh = [[b.x0, b.y0, b.w, b.h] for b in boxes]
    scores = [b.score for b in boxes]
    keep = cv2.dnn.NMSBoxes(xywh, scores, 0.05, iou_thr)
    if keep is None or len(keep) == 0:
        return []
    idx = np.array(keep).reshape(-1).tolist()
    return [boxes[i] for i in idx]


def complete_equidistant(
    boxes: Sequence[Box],
    *,
    max_count: int,
    y_min: float,
    y_max: float,
    label: str,
) -> List[Box]:
    """Fill missed slots by extrapolating the median y-step.

    Real detections are kept as-is; synthetic slots carry ``score=0`` and are
    only used for geometry/telemetry, never as evidence of a seat being present.
    """
    real = [b for b in boxes if not b.synthetic]
    if len(real) < 2 or max_count <= 0:
        return list(boxes)
    ordered = sorted(real, key=lambda b: b.cy)
    diffs = [b.cy - a.cy for a, b in zip(ordered, ordered[1:]) if b.cy - a.cy > 4]
    if not diffs:
        return list(boxes)
    step = float(np.median(diffs))
    if step <= 4:
        return list(boxes)
    width = float(np.median([b.w for b in ordered]))
    height = float(np.median([b.h for b in ordered]))
    xs = float(np.median([b.cx for b in ordered]))
    ys = [b.cy for b in ordered]

    def _fits(y: float) -> bool:
        return y_min <= y <= y_max and all(abs(y - other) > step * 0.55 for other in ys)

    y = ys[-1] + step
    while len(ys) < max_count and _fits(y):
        ys.append(y)
        y += step
    y = ys[0] - step
    while len(ys) < max_count and _fits(y):
        ys.insert(0, y)
        y -= step
    ys = ys[:max_count]
    out = list(boxes)
    for y in ys:
        if any(abs(y - b.cy) < step * 0.55 for b in out):
            continue
        out.append(
            Box(
                x0=xs - width / 2,
                y0=y - height / 2,
                x1=xs + width / 2,
                y1=y + height / 2,
                score=0.0,
                label=label,
                synthetic=True,
            )
        )
    return out


def _filter_by_side(boxes: Sequence[Box], board: Box) -> Tuple[List[Box], List[Box]]:
    """Apply the two mandatory side rules from the raw-capture audit."""
    right: List[Box] = []
    left: List[Box] = []
    for box in boxes:
        if box.label in ("clue_card", "final_bid_panel"):
            if box.cx > board.x1 and box.y1 > board.y0 - 80 and box.y0 < board.y1 + 80:
                right.append(box)
        elif box.label == "player_avatar":
            if (
                box.cx < board.x0
                and box.y1 > board.y0 - 160
                and box.y0 < board.y1 + 160
            ):
                left.append(box)
    return right, left


def _refine_with_cards(
    scale_x: float,
    scale_y: float,
    x0: float,
    y0: float,
    cards: Sequence[Box],
) -> Tuple[float, float, float, float]:
    """Nudge the crop so detected card centres match the canonical rows."""
    if not cards:
        return scale_x, scale_y, x0, y0
    mapped = [(b.cy - y0) / max(1e-6, scale_y) for b in cards]
    targets = sorted(CLUE_CARD_CENTERS_Y)
    residuals = []
    for cy in mapped:
        nearest = min(targets, key=lambda t: abs(t - cy))
        if abs(nearest - cy) <= 45:
            residuals.append(nearest - cy)
    if not residuals:
        return scale_x, scale_y, x0, y0
    shift = float(np.median(residuals)) * scale_y
    return scale_x, scale_y, x0, y0 + shift


class YoloLocator:
    """ONNX locator; degrades to ``available=False`` when the model is absent."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        *,
        conf: float = 0.20,
        iou: float = 0.45,
        imgsz: int = 640,
        threads: int = 2,
    ) -> None:
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.threads = threads
        self.session = None
        self.provider = ""
        self.error = ""
        self._load()

    @property
    def available(self) -> bool:
        return self.session is not None

    def _load(self) -> None:
        if os.environ.get("ZZZ_DISABLE_YOLO", "").strip() in ("1", "true", "yes"):
            self.error = "disabled by ZZZ_DISABLE_YOLO"
            return
        if not self.model_path.exists():
            self.error = "missing model: %s" % self.model_path
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(self.threads))
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            available = ort.get_available_providers()
            wanted = [
                p
                for p in ("DmlExecutionProvider", "CPUExecutionProvider")
                if p in available
            ]
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=wanted
            )
            self.provider = self.session.get_providers()[0]
        except Exception as exc:  # pragma: no cover - environment dependent
            self.session = None
            self.error = "%s: %s" % (type(exc).__name__, exc)

    def raw_boxes(self, frame_bgr: np.ndarray) -> List[Box]:
        if self.session is None or frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        canvas, r, pad_x, pad_y = _letterbox(frame_bgr, self.imgsz)
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None])
        inp = self.session.get_inputs()[0].name
        out = self.session.run(None, {inp: blob})[0]
        arr = np.asarray(out)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T  # (8400, 4 + classes)
        if arr.shape[0] == 0 or arr.shape[1] <= 4:
            return []
        # Vectorised confidence/class gate: ~8.4k candidate rows are reduced
        # to a handful before any Box object is allocated.
        cls_scores = arr[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(arr.shape[0]), cls_ids]
        mask = (scores >= self.conf) & (cls_ids < len(CLASS_NAMES))
        if not mask.any():
            return []
        kept = arr[mask]
        kept_ids = cls_ids[mask]
        kept_scores = scores[mask]
        boxes: List[Box] = []
        for row, cls_id, score in zip(kept, kept_ids, kept_scores):
            cx, cy, bw, bh = (float(v) for v in row[:4])
            boxes.append(
                Box(
                    x0=(cx - bw / 2 - pad_x) / r,
                    y0=(cy - bh / 2 - pad_y) / r,
                    x1=(cx + bw / 2 - pad_x) / r,
                    y1=(cy + bh / 2 - pad_y) / r,
                    score=float(score),
                    label=CLASS_NAMES[int(cls_id)],
                )
            )
        boxes = _nms(boxes, self.iou)
        out_boxes = []
        for b in boxes:
            out_boxes.append(
                Box(
                    x0=max(0.0, min(w - 1.0, b.x0)),
                    y0=max(0.0, min(h - 1.0, b.y0)),
                    x1=max(0.0, min(float(w), b.x1)),
                    y1=max(0.0, min(float(h), b.y1)),
                    score=b.score,
                    label=b.label,
                )
            )
        return out_boxes

    def locate(self, frame_bgr: np.ndarray) -> Optional[ViewportTransform]:
        """Return the source->720p viewport, or ``None`` when the board is unseen."""
        if not self.available or frame_bgr is None:
            return None
        h, w = frame_bgr.shape[:2]
        if w == 1280 and h == 720:
            return ViewportTransform.identity()
        boxes = self.raw_boxes(frame_bgr)
        boards = [b for b in boxes if b.label == "board_grid"]
        if not boards:
            return None
        board = max(boards, key=lambda b: b.score * b.w * b.h)
        if board.w < 60 or board.h < 60:
            return None
        right, left = _filter_by_side(boxes, board)
        cards = [b for b in right if b.label == "clue_card"]
        avatars = [b for b in left if b.label == "player_avatar"]

        sx = board.w / (BOARD_REF[2] - BOARD_REF[0])
        sy = board.h / (BOARD_REF[3] - BOARD_REF[1])
        if sx <= 0 or sy <= 0:
            return None
        x0 = board.x0 - BOARD_REF[0] * sx
        y0 = board.y0 - BOARD_REF[1] * sy

        cards_full = complete_equidistant(
            cards,
            max_count=3,
            y_min=board.y0 - 120,
            y_max=board.y1 + 120,
            label="clue_card",
        )
        avatars_full = complete_equidistant(
            avatars,
            max_count=4,
            y_min=board.y0 - 180,
            y_max=board.y1 + 180,
            label="player_avatar",
        )
        sx, sy, _x0_refined, y0 = _refine_with_cards(sx, sy, x0, y0, cards)
        x0 = board.x0 - BOARD_REF[0] * sx

        x1 = x0 + 1280.0 * sx
        y1 = y0 + 720.0 * sy

        # Reject absurd crops: the board must stay inside the frame and the
        # viewport should not be larger than ~1.4x the source.
        if x1 <= x0 or y1 <= y0:
            return None
        if (x1 - x0) > w * 1.45 or (y1 - y0) > h * 1.45:
            return None
        if (x1 - x0) < w * 0.45 or (y1 - y0) < h * 0.45:
            return None

        # Side-rule sanity check: mapped cards/avatars must land on their rails.
        ok_cards = 0
        for b in cards:
            mx, my = (b.cx - x0) / sx, (b.cy - y0) / sy
            if 740 <= mx <= 1230 and 120 <= my <= 620:
                ok_cards += 1
        ok_avatars = 0
        for b in avatars:
            mx, my = (b.cx - x0) / sx, (b.cy - y0) / sy
            # A 20:9 phone layout keeps the left rail near its absolute (not
            # board-scaled) position, so mapped x can be slightly negative.
            # It is still left of the board, which is what the side rule needs.
            if -140 <= mx <= 340 and 60 <= my <= 740:
                ok_avatars += 1
        total_side = len(cards) + len(avatars)
        if total_side and (ok_cards + ok_avatars) < max(1, int(0.6 * total_side)):
            return None

        completed_cards = len([b for b in cards_full if b.synthetic])
        completed_avatars = len([b for b in avatars_full if b.synthetic])
        return ViewportTransform(
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            sx=sx,
            sy=sy,
            board_score=board.score,
            source_size=(h, w),
            completed_avatars=completed_avatars,
            completed_cards=completed_cards,
        )
