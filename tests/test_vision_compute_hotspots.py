"""Regression tests for the Wave 1 vision / Monte-Carlo compute hotspots.

Each test pins the observable behaviour of a loop that was vectorised or
memoised so a future edit cannot silently change detections, sprite matches,
capture frames or prediction numbers.
"""

import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from zzz_auction.board_grid import cell_box
from zzz_auction.capture import ScreenCaptureWorker
from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.models import AggregateClues, BoardItem, MatchState, StatRow
from zzz_auction.predictor import AuctionPredictor
from zzz_auction.sprite_matcher import (
    _SCALED_TEMPLATE_CACHE,
    _TEMPLATE_INDEX_CACHE,
    SpriteRecord,
    _template_groups,
    clear_template_caches,
    match_sprite_template,
)
from zzz_auction.yolo_locator import CLASS_NAMES, Box, YoloLocator, _letterbox, _nms


class _FakeSession:
    """Minimal onnxruntime session replacement for post-processing tests."""

    def __init__(self, output: np.ndarray) -> None:
        self.output = output
        self.last_feed = None

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _outputs, feeds):
        self.last_feed = feeds
        return [self.output]


def _reference_raw_boxes(
    output: np.ndarray,
    frame: np.ndarray,
    conf: float,
    iou: float,
) -> list:
    """The pre-vectorisation Python loop, kept verbatim as the reference."""
    h, w = frame.shape[:2]
    _canvas, r, pad_x, pad_y = _letterbox(frame, 640)
    arr = np.asarray(output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    boxes = []
    for row in arr:
        cls_scores = row[4:]
        cls_id = int(np.argmax(cls_scores))
        score = float(cls_scores[cls_id])
        if score < conf or cls_id >= len(CLASS_NAMES):
            continue
        cx, cy, bw, bh = (float(v) for v in row[:4])
        boxes.append(
            Box(
                x0=(cx - bw / 2 - pad_x) / r,
                y0=(cy - bh / 2 - pad_y) / r,
                x1=(cx + bw / 2 - pad_x) / r,
                y1=(cy + bh / 2 - pad_y) / r,
                score=score,
                label=CLASS_NAMES[cls_id],
            )
        )
    boxes = _nms(boxes, iou)
    return [
        Box(
            x0=max(0.0, min(w - 1.0, b.x0)),
            y0=max(0.0, min(h - 1.0, b.y0)),
            x1=max(0.0, min(float(w), b.x1)),
            y1=max(0.0, min(float(h), b.y1)),
            score=b.score,
            label=b.label,
        )
        for b in boxes
    ]


class YoloPostprocessTests(unittest.TestCase):
    def _locator(self, output: np.ndarray) -> YoloLocator:
        with patch.dict(os.environ, {"ZZZ_DISABLE_YOLO": "1"}):
            locator = YoloLocator(conf=0.25, iou=0.45)
        locator.session = _FakeSession(output)
        return locator

    def _output(self) -> np.ndarray:
        rng = np.random.default_rng(20261213)
        rows, classes = 32, len(CLASS_NAMES) + 2
        arr = np.zeros((rows, 4 + classes), dtype=np.float32)
        arr[:, 0] = rng.uniform(60.0, 580.0, rows)
        arr[:, 1] = rng.uniform(60.0, 580.0, rows)
        arr[:, 2] = rng.uniform(12.0, 90.0, rows)
        arr[:, 3] = rng.uniform(12.0, 90.0, rows)
        arr[:, 4:] = rng.uniform(0.0, 0.2, (rows, classes))
        # Surviving detections across several in-range classes.
        for row, cls_id, score in (
            (0, 0, 0.93),
            (1, 0, 0.61),
            (2, 3, 0.88),
            (3, 5, 0.72),
        ):
            arr[row, 4:] = 0.01
            arr[row, 4 + cls_id] = score
        # Highest score belongs to a class the locator does not know.
        arr[4, 4:] = 0.01
        arr[4, 4 + len(CLASS_NAMES)] = 0.99
        # Everything else stays under the confidence floor.
        return arr[None, :, :].transpose(0, 2, 1)  # (1, 4+classes, rows)

    def test_vectorised_postprocess_matches_reference_loop(self):
        frame = np.full((720, 1280, 3), 32, dtype=np.uint8)
        output = self._output()
        locator = self._locator(output)

        actual = locator.raw_boxes(frame)
        expected = _reference_raw_boxes(output, frame, locator.conf, locator.iou)

        self.assertEqual(actual, expected)
        labels = {box.label for box in actual}
        self.assertIn("board_grid", labels)
        self.assertIn("clue_card", labels)
        self.assertNotIn("final_bid_panel", labels)  # out-of-range class filtered
        self.assertGreater(len(actual), 0)
        feed = locator.session.last_feed["images"]
        self.assertEqual(feed.shape, (1, 3, 640, 640))
        self.assertTrue(feed.flags["C_CONTIGUOUS"])

    def test_all_below_threshold_returns_empty(self):
        rows, classes = 32, len(CLASS_NAMES)
        arr = np.zeros((1, rows, 4 + classes), dtype=np.float32)
        arr[0, :, :4] = 100.0
        arr[0, :, 4:] = 0.01
        locator = self._locator(arr)
        self.assertEqual(locator.raw_boxes(np.zeros((720, 1280, 3), np.uint8)), [])


class SpriteTemplateHotspotTests(unittest.TestCase):
    def setUp(self):
        clear_template_caches()
        rng = np.random.default_rng(7)
        self.sprite = rng.integers(20, 236, (46, 46, 3), dtype=np.uint8)
        self.record = self._record(101, self.sprite, quality=3, rows=1, cols=1)
        self.decoy = self._record(
            202,
            rng.integers(20, 236, (46, 46, 3), dtype=np.uint8),
            quality=3,
            rows=1,
            cols=1,
        )
        self.other_shape = self._record(
            303,
            rng.integers(20, 236, (90, 90, 3), dtype=np.uint8),
            quality=3,
            rows=2,
            cols=2,
        )

        x0, y0, x1, y1 = cell_box(4, 4)
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        scaled = cv2.resize(
            self.sprite, None, fx=0.65, fy=0.65, interpolation=cv2.INTER_AREA
        )
        oy = y0 + ((y1 - y0) - scaled.shape[0]) // 2
        ox = x0 + ((x1 - x0) - scaled.shape[1]) // 2
        self.frame[oy : oy + scaled.shape[0], ox : ox + scaled.shape[1]] = scaled

    @staticmethod
    def _record(item_id, img, *, quality, rows, cols) -> SpriteRecord:
        return SpriteRecord(
            item_id=item_id,
            category_id=1,
            quality=quality,
            rows=rows,
            cols=cols,
            file="synthetic_%d.png" % item_id,
            img=img,
            vec=np.zeros(1, np.float32),
            gvec=np.zeros(1, np.float32),
        )

    def test_grouped_index_selects_pasted_sprite(self):
        records = [self.record, self.decoy, self.other_shape]
        result = match_sprite_template(self.frame, records, 4, 4, 4, 4, 3)

        self.assertIsNotNone(result)
        self.assertEqual(result["item_id"], self.record.item_id)
        self.assertGreater(result["score"], 0.95)

        by_footprint, by_full = _template_groups(records)
        self.assertEqual(len(by_footprint[(1, 1)]), 2)
        self.assertEqual(len(by_full[(1, 1, 3)]), 2)
        self.assertEqual(by_footprint[(2, 2)][0].item_id, self.other_shape.item_id)

    def test_footprint_and_quality_mismatch_never_scales_templates(self):
        self.assertIsNone(
            match_sprite_template(self.frame, [self.other_shape], 4, 4, 4, 4, 3)
        )
        self.assertIsNone(
            match_sprite_template(self.frame, [self.record], 4, 4, 4, 4, 5)
        )

    def test_resized_templates_are_cached_and_bounded(self):
        records = [self.record, self.decoy]
        first = match_sprite_template(self.frame, records, 4, 4, 4, 4, 3)
        cached = len(_SCALED_TEMPLATE_CACHE)
        second = match_sprite_template(self.frame, records, 4, 4, 4, 4, 3)

        self.assertEqual(first, second)
        self.assertGreater(cached, 0)
        self.assertEqual(len(_SCALED_TEMPLATE_CACHE), cached)
        self.assertIn(id(records), _TEMPLATE_INDEX_CACHE)

        clear_template_caches()
        self.assertEqual(len(_SCALED_TEMPLATE_CACHE), 0)
        self.assertEqual(len(_TEMPLATE_INDEX_CACHE), 0)


class CaptureBgrHotspotTests(unittest.TestCase):
    def test_grab_and_capture_once_return_contiguous_bgr(self):
        bgra = np.zeros((3, 4, 4), dtype=np.uint8)
        bgra[..., 0] = 10
        bgra[..., 1] = 20
        bgra[..., 2] = 30
        bgra[..., 3] = 255
        screen = SimpleNamespace(monitors=[None, {}], grab=lambda _: bgra)

        worker = ScreenCaptureWorker(lambda _frame: None)
        with patch(
            "zzz_auction.capture._require_mss",
            return_value=SimpleNamespace(mss=lambda: nullcontext(screen)),
        ):
            once = worker.capture_once()
            grabbed = worker._grab(screen)

        for frame in (once, grabbed):
            self.assertEqual(frame.shape, (3, 4, 3))
            self.assertTrue(frame.flags["C_CONTIGUOUS"])
            self.assertTrue(np.all(frame[..., 0] == 10))
            self.assertTrue(np.all(frame[..., 1] == 20))
            self.assertTrue(np.all(frame[..., 2] == 30))


class PredictorHotspotEquivalenceTests(unittest.TestCase):
    """Golden numbers captured before the Monte-Carlo loop was refactored."""

    def _predict(self, clues, board):
        state = MatchState(in_auction=True, clues=clues, board_items=list(board))
        return AuctionPredictor(CollectibleCatalog(), seed=37).predict(state, n_sim=256)

    def test_solid_only_board_is_unchanged(self):
        result = self._predict(
            AggregateClues(total_items=9),
            [BoardItem(r0=0, c0=0, r1=2, c1=3, quality=3)],
        )
        self.assertEqual(result.expected_total, 6778083.0)
        self.assertEqual(result.p10, 4523600.0)
        self.assertEqual(result.p50, 6762000.0)
        self.assertEqual(result.p90, 8702750.0)
        self.assertEqual(result.known_expected, 967969.0)
        self.assertEqual(result.unknown_expected, 5810114.0)
        self.assertEqual(result.estimated_total_cells, 90.0)
        self.assertEqual(result.unknown_cells, 78.0)
        self.assertEqual(result.effective_sample_size, 256.0)

    def test_dashed_collision_path_is_unchanged(self):
        result = self._predict(
            AggregateClues(
                total_items=10, by_quality={3: StatRow(total_value=900_000)}
            ),
            [
                BoardItem(r0=0, c0=0, r1=2, c1=3, quality=3),
                BoardItem(r0=6, c0=6, r1=6, c1=6, has_outline=False, quality=2),
            ],
        )
        self.assertEqual(result.expected_total, 8535884.0)
        self.assertEqual(result.p50, 8152750.0)
        self.assertEqual(result.known_expected, 981580.0)
        self.assertEqual(result.unknown_expected, 7554304.0)
        self.assertEqual(result.estimated_total_cells, 97.0)

    def test_clue_heavy_sample_is_unchanged(self):
        result = self._predict(
            AggregateClues(
                total_items=9,
                ref_min=1_000_000,
                ref_max=3_500_000,
                by_quality={
                    1: StatRow(count=1, total_value=200_000),
                    3: StatRow(count=2, avg_value=150_000),
                },
                by_category={2: StatRow(count=2, total_cells=4)},
            ),
            [
                BoardItem(r0=0, c0=0, r1=2, c1=3, quality=3),
                BoardItem(r0=3, c0=0, r1=3, c1=1, has_outline=False, quality=1),
            ],
        )
        self.assertEqual(result.expected_total, 13356900.0)
        self.assertEqual(result.p50, 13053850.0)
        self.assertEqual(result.unknown_expected, 12303893.0)
        self.assertEqual(result.estimated_total_cells, 106.1)


if __name__ == "__main__":
    unittest.main()
