from __future__ import annotations

import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from zzz_auction.catalog import VENUE_PROFILES, CollectibleCatalog
from zzz_auction.models import (
    AggregateClues,
    BoardItem,
    DebriefGroundTruth,
    MatchState,
    PredictionResult,
)
from zzz_auction.ocr_parsers import DebriefStabilizer
from zzz_auction.predictor import AuctionPredictor
from zzz_auction.server import AppEngine


def _load_analyze_playtest():
    path = Path(__file__).resolve().parents[1] / "playtest" / "analyze_playtest.py"
    spec = importlib.util.spec_from_file_location("analyze_playtest", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DebriefAndSettlementFixTests(unittest.TestCase):
    def test_debrief_stabilizer_completes_with_two_player_pnls(self) -> None:
        stab = DebriefStabilizer()
        gt = DebriefGroundTruth(
            outcome="won",
            box_value=4_500_000,
            winner_cost=3_200_000,
            winner_profit=1_300_000,
            player_pnls={"1P": 1_300_000, "2P": -100_000},
        )
        out = stab.update(gt)
        self.assertIsNotNone(out)
        self.assertTrue(out.is_complete)

    def test_debrief_stabilizer_still_requires_three_frames_without_pnls(self) -> None:
        stab = DebriefStabilizer()
        gt = DebriefGroundTruth(
            outcome="won",
            box_value=4_500_000,
            winner_cost=3_200_000,
            winner_profit=1_300_000,
            player_pnls={},
        )
        self.assertFalse(stab.update(gt).is_complete)
        self.assertFalse(stab.update(gt).is_complete)
        self.assertTrue(stab.update(gt).is_complete)

    def test_write_settlement_preserves_ppg_shadow_and_advice_summary(self) -> None:
        engine = AppEngine()
        engine._match_id = "match_test_ppg"
        shadow = {
            "available": True,
            "recommended_action": "raise",
            "policy_action": "raise",
            "bid_delta": 100_000,
            "confidence": 0.82,
        }
        engine._final_advice = {
            "phase_banner": "最终拍卖",
            "final_bid": {
                "action": "raise",
                "instruction": "继续加价",
                "target_bid": 2_500_000,
                "remaining_bids": 2,
                "ppg_shadow": shadow,
            },
        }
        state = MatchState(
            venue="xingui",
            screen_type="debrief",
            phase="结算",
            round_num=5,
            debrief=DebriefGroundTruth(
                outcome="won",
                box_value=3_200_000,
                winner_cost=2_600_000,
                winner_profit=600_000,
                player_pnls={"1P": 600_000, "2P": -50_000},
                is_complete=True,
            ),
        )
        pred = PredictionResult(
            expected_total=3_000_000.0,
            median_total=3_000_000.0,
            std_total=400_000.0,
            p10=2_500_000.0,
            p25=2_700_000.0,
            p50=3_000_000.0,
            p75=3_300_000.0,
            p90=3_500_000.0,
            known_min=900_000.0,
            known_max=1_100_000.0,
            known_expected=1_000_000.0,
            unknown_expected=2_000_000.0,
            estimated_total_cells=105.0,
            revealed_cells=35.0,
            unknown_cells=70.0,
            simulations=1000,
            effective_sample_size=800.0,
            recommended_bid_safe=2_400_000.0,
            recommended_bid_fair=2_700_000.0,
            recommended_bid_aggressive=3_000_000.0,
        )
        engine._final_prediction = pred

        summary = engine._advice_summary(state, engine._final_advice)
        self.assertEqual(summary.get("ppg_shadow"), shadow)

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "settlements.jsonl"
            with patch.dict(os.environ, {"ZZZ_SETTLEMENT_LOG": str(log_path)}):
                ok = engine._write_settlement(state, pred, engine._final_advice, fallback=False)
            self.assertTrue(ok)
            row = json.loads(log_path.read_text(encoding="utf-8").strip())
            self.assertEqual(row["final_advice"]["final_bid"]["ppg_shadow"], shadow)
            self.assertEqual(
                row["last_auction_bid"],
                {
                    "action": "raise",
                    "target_bid": 2_500_000,
                    "increment": None,
                    "instruction": "继续加价",
                    "remaining_bids": 2,
                },
            )

    def test_debrief_polling_interval_speeds_up_and_restores(self) -> None:
        engine = AppEngine()
        engine.worker.interval_sec = 1.0
        frame = np.zeros((10, 10, 3), dtype=np.uint8)

        debrief_pending = MatchState(
            venue="xingui",
            screen_type="debrief",
            phase="结算",
            debrief=DebriefGroundTruth(
                outcome="won",
                box_value=1_000_000,
                winner_cost=800_000,
                winner_profit=200_000,
                is_complete=False,
            ),
        )
        debrief_done = MatchState(
            venue="xingui",
            screen_type="debrief",
            phase="结算",
            debrief=DebriefGroundTruth(
                outcome="won",
                box_value=3_000_000,
                winner_cost=2_200_000,
                winner_profit=800_000,
                player_pnls={"1P": 800_000, "2P": -50_000},
                is_complete=True,
            ),
        )

        with patch.object(engine.tracker, "update", return_value=debrief_pending):
            engine._on_frame(frame)
        self.assertAlmostEqual(engine.worker.interval_sec, 0.35)

        with patch.object(engine.tracker, "update", return_value=debrief_done):
            engine._on_frame(frame)
        self.assertAlmostEqual(engine.worker.interval_sec, 1.0)


class ValuationFixTests(unittest.TestCase):
    def test_revealed_only_ref_max_does_not_crush_hidden_cells(self) -> None:
        catalog = CollectibleCatalog(venue="fuhao")
        # Pick one real S-tier item on the board, leaving ~100 cells unrevealed.
        s_item = next(it for it in catalog.items if it.quality == 4 and it.occupied_cells <= 12)
        bi = BoardItem(
            r0=0,
            c0=0,
            r1=s_item.rows,
            c1=s_item.cols,
            has_outline=True,
            outline_kind="solid",
            quality=s_item.quality,
            category_id=s_item.category_id,
            exact_item_id=s_item.item_id,
            is_full_info=True,
        )
        # In-game ref_max reflects only the revealed item, NOT the whole box.
        state_with_ref = MatchState(
            venue="fuhao",
            board_items=[bi],
            clues=AggregateClues(
                ref_min=int(s_item.value * 0.9),
                ref_max=int(s_item.value * 1.05),
            ),
        )
        state_no_ref = MatchState(venue="fuhao", board_items=[bi])

        pred_with = AuctionPredictor(catalog, seed=42).predict(state_with_ref, n_sim=600)
        pred_no = AuctionPredictor(catalog, seed=42).predict(state_no_ref, n_sim=600)

        self.assertGreater(pred_with.expected_total, s_item.value * 2.0)
        self.assertAlmostEqual(pred_with.expected_total, pred_no.expected_total, delta=250_000)
        self.assertTrue(any("仅覆盖已揭示藏品" in n for n in pred_with.notes))

    def test_xingui_prior_calibrated_to_empirical_range(self) -> None:
        profile = VENUE_PROFILES["xingui"]
        self.assertAlmostEqual(sum(profile["tier_probs"].values()), 1.0, places=6)
        catalog = CollectibleCatalog(venue="xingui")
        pred = AuctionPredictor(catalog, seed=42).predict(MatchState(venue="xingui"), n_sim=1000)
        self.assertGreater(pred.expected_total, 2_400_000)
        self.assertLess(pred.expected_total, 3_400_000)


class AnalyzePlaytestFilterTests(unittest.TestCase):
    def test_analyze_playtest_excludes_incomplete_truth_from_mae_and_mape(self) -> None:
        mod = _load_analyze_playtest()
        rows = [
            {
                "match_id": "m_complete",
                "venue": "xingui",
                "final_prediction": {"expected_total": 3_000_000},
                "ground_truth": {"box_value": 2_500_000, "is_complete": True, "player_pnls": {1: 1, 2: -1, 3: 0, 4: 0}},
                "error_metrics": {"pred_vs_truth_diff": 500_000},
            },
            {
                "match_id": "m_incomplete_rollup",
                "venue": "xingui",
                "final_prediction": {"expected_total": 3_000_000},
                "ground_truth": {"box_value": 2_500, "is_complete": False, "player_pnls": {}},
                "error_metrics": {"pred_vs_truth_diff": 2_997_500},
            },
        ]
        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.summarize(rows)
        out = buf.getvalue()
        self.assertIn("有效样本数: 1（已排除未完成真值 1 局）", out)
        self.assertIn("MAE: 500,000", out)
        self.assertIn("平均绝对百分比误差: 20.00%", out)
        self.assertIn("平均总价 2,500,000", out)

    def test_analyze_playtest_summarizes_ppg_shadow_and_agreement(self) -> None:
        mod = _load_analyze_playtest()
        rows = [
            {
                "match_id": "m_ppg_1",
                "venue": "xingui",
                "ground_truth": {"box_value": 3_000_000, "is_complete": True, "player_pnls": {1: 1, 2: -1}},
                "final_advice": {
                    "final_bid": {
                        "action": "wait",
                        "ppg_shadow": {"action": "raise", "guard_triggered": False, "s2_warning": ""},
                        "last_auction_bid": {"action": "raise", "target_bid": 2_500_000},
                    }
                },
            },
            {
                "match_id": "m_ppg_2",
                "venue": "fuhao",
                "ground_truth": {"box_value": 8_000_000, "is_complete": True, "player_pnls": {1: 1, 2: -1}},
                "final_advice": {
                    "final_bid": {
                        "action": "wait",
                        "ppg_shadow": {"action": "abandon", "guard_triggered": True, "s2_warning": "overestimate"},
                        "last_auction_bid": {"action": "raise", "target_bid": 7_000_000},
                    }
                },
            },
        ]
        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.summarize(rows)
        out = buf.getvalue()
        self.assertIn("有效局数: 2 (abandon=1, raise=1)", out)
        self.assertIn("低保底护栏触发: 1", out)
        self.assertIn("与终局主建议动作一致: 1 / 2 (50.0%)", out)

    def test_ocr_clue_text_handles_industrial_without_lei_and_yi_tier(self) -> None:
        from zzz_auction.ocr_parsers import NAME_TO_CATEGORY, apply_clue_text
        from zzz_auction.ppg_policy import resolve_ppg_model_path

        clues = AggregateClues()
        apply_clue_text("所有乙级藏品的总数量为2件；工业物资藏品的平均单件价值为5,940", clues)
        self.assertEqual(clues.by_quality[5].count, 2)
        ind_cat = NAME_TO_CATEGORY["工业物资"]
        self.assertAlmostEqual(clues.by_category[ind_cat].avg_value or 0.0, 5940.0)
        self.assertEqual(resolve_ppg_model_path().name, "zzz_ppg_policy_v5_best.onnx")

    def test_debrief_animation_partial_frame_upgrades_in_place_when_complete(self) -> None:
        engine = AppEngine()
        engine._match_id = "match_partial_anim"
        partial = DebriefGroundTruth(
            outcome="won",
            winner_name="EmilaCiallo",
            box_value=25_000,
            winner_cost=3_307_000,
            winner_profit=-3_282_000,
            player_pnls={},
            is_complete=False,
        )
        complete = DebriefGroundTruth(
            outcome="won",
            winner_name="EmilaCiallo",
            box_value=3_393_048,
            winner_cost=3_307_000,
            winner_profit=86_048,
            player_pnls={"1P": 86_048, "2P": -30_000, "3P": -30_000, "4P": -26_000},
            is_complete=True,
        )
        s1 = MatchState(screen_type="debrief", round_num=5, phase="结算", debrief=partial)
        s2 = MatchState(screen_type="debrief", round_num=5, phase="结算", debrief=complete)
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "settlements.jsonl"
            with patch.dict(os.environ, {"ZZZ_SETTLEMENT_LOG": str(log_path)}):
                self.assertTrue(engine._write_settlement(s1, None, None, fallback=False))
                self.assertTrue(engine._write_settlement(s2, None, None, fallback=False))
                # Already complete -> subsequent frames are ignored
                self.assertFalse(engine._write_settlement(s2, None, None, fallback=False))
            lines = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0]["ground_truth"]["is_complete"])
            self.assertEqual(lines[0]["ground_truth"]["box_value"], 3_393_048)
            self.assertEqual(lines[0]["ground_truth"]["winner_profit"], 86_048)


if __name__ == "__main__":
    unittest.main()
