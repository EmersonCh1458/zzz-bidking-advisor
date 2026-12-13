import time
import unittest
from unittest import mock

from zzz_auction.models import AggregateClues, BoardItem, MatchState, StatRow
from zzz_auction.parse_gate import apply_to_state, evaluate


def item(cells, quality=1, outline=True, category_id=None):
    """构造一个占 cells 格的物品（横向铺开）。"""
    return BoardItem(
        r0=0,
        c0=0,
        r1=0,
        c1=max(0, cells - 1),
        quality=quality,
        has_outline=outline,
        category_id=category_id,
    )


class GateEvaluateTests(unittest.TestCase):
    def test_clean_board_is_high(self):
        items = [item(1) for _ in range(20)]
        r = evaluate(items, AggregateClues())
        self.assertEqual(r.confidence, "high")
        self.assertFalse(r.degraded)

    def test_over_board_capacity_is_low(self):
        items = [item(6) for _ in range(21)]  # 126 格 > 120
        r = evaluate(items, AggregateClues())
        self.assertEqual(r.confidence, "low")
        self.assertTrue(any("超出棋盘上限" in w for w in r.warnings))

    def test_dropped_blobs_force_low(self):
        items = [item(1) for _ in range(20)]
        r = evaluate(items, AggregateClues(), dropped_blobs=["(0,0)-(1,1)"])
        self.assertEqual(r.confidence, "low")
        self.assertEqual(r.dropped_blobs, 1)

    def test_margin_suspects_downgrade_to_medium(self):
        items = [item(1) for _ in range(20)]
        r = evaluate(items, AggregateClues(), margin_suspects=["seam@r1c2"])
        self.assertEqual(r.confidence, "medium")
        self.assertTrue(any("边界模糊" in w for w in r.warnings))

    def test_count_exceeds_clue_row(self):
        items = [item(1, quality=1) for _ in range(5)]
        clues = AggregateClues(by_quality={1: StatRow(count=2)})
        r = evaluate(items, clues)
        self.assertIn(r.confidence, ("low", "medium"))
        self.assertTrue(r.warnings)

    def test_single_row_conflict_is_tolerated(self):
        # 只有一行冲突时宽容处理（记 medium，不判 low）
        items = [item(1, quality=1) for _ in range(5)]
        clues = AggregateClues(by_quality={1: StatRow(count=2)})
        r = evaluate(items, clues)
        self.assertEqual(r.confidence, "medium")
        self.assertTrue(any("忽略该行" in w for w in r.warnings))

    def test_two_row_conflicts_are_low(self):
        items = [item(1, quality=1) for _ in range(5)] + [
            item(1, quality=3) for _ in range(5)
        ]
        clues = AggregateClues(by_quality={1: StatRow(count=2), 3: StatRow(count=2)})
        r = evaluate(items, clues)
        self.assertEqual(r.confidence, "low")

    def test_total_items_exceeded(self):
        items = [item(1) for _ in range(10)]
        clues = AggregateClues(total_items=3)
        r = evaluate(items, clues)
        self.assertEqual(r.confidence, "low")
        self.assertTrue(any("超过表格登记总件数" in w for w in r.warnings))

    def test_high_stakes_upgrades_medium_to_low(self):
        # 已揭 40 格（>120*25%）+ 边界疑点 -> 直接 low
        items = [item(2) for _ in range(20)]
        r = evaluate(items, AggregateClues(), margin_suspects=["x"])
        self.assertEqual(r.confidence, "low")

    def test_settled_skips_clue_checks(self):
        items = [item(1) for _ in range(10)]
        clues = AggregateClues(total_items=3)
        r = evaluate(items, clues, settled=True)
        self.assertEqual(r.confidence, "high")


class ApplyToStateTests(unittest.TestCase):
    def test_writes_confidence_and_warnings(self):
        st = MatchState()
        gate = evaluate([item(6) for _ in range(21)], AggregateClues())
        apply_to_state(st, gate)
        self.assertEqual(st.parse_confidence, "low")
        self.assertTrue(st.parse_warnings)

    def test_warnings_are_deduped(self):
        st = MatchState()
        gate = evaluate(
            [item(1) for _ in range(20)], AggregateClues(), margin_suspects=["a"]
        )
        apply_to_state(st, gate)
        apply_to_state(st, gate)
        self.assertEqual(len(st.parse_warnings), len(set(st.parse_warnings)))

    def test_confidence_never_downgrades_back(self):
        st = MatchState(parse_confidence="low")
        gate = evaluate([item(1) for _ in range(20)], AggregateClues())
        apply_to_state(st, gate)
        self.assertEqual(st.parse_confidence, "low")

    def test_high_reveal_upgrades_tolerated_row_to_low(self):
        items = [item(1) for _ in range(30)]
        clues = AggregateClues(by_quality={1: StatRow(count=1)})
        gate = evaluate(items, clues)
        self.assertEqual(gate.confidence, "medium")

        st = MatchState(board_items=items)
        apply_to_state(st, gate)
        self.assertEqual(st.parse_confidence, "low")
        self.assertIn("暂缓出价建议", " ".join(st.parse_warnings))


class LowConfidenceHoldTests(unittest.TestCase):
    def _engine(self):
        from zzz_auction.server import AppEngine

        eng = object.__new__(AppEngine)
        eng._prediction_context = ("fuhao", 2)
        eng._prediction_hold_streak = 0
        eng._prediction_hold_logged = False
        eng._parse_low_streak = 0
        eng._parse_low_logged = False
        eng._warmup_since = 0.0
        eng._warmup_logged = False
        eng.last_prediction = mock.Mock(expected_total=4_000_000.0)
        return eng

    def test_r1_auction_collapse_held_until_recovery(self):
        eng = self._engine()
        eng._prediction_context = ("fuhao", 1)
        eng.last_prediction = mock.Mock(expected_total=1_018_160.0)
        eng._warmup_since = time.time()
        state = MatchState(
            in_auction=True,
            venue="fuhao",
            round_num=1,
            phase="线索拍卖",
            parse_confidence="high",
        )

        for collapsed in (270_877.0, 254_600.0):
            held_pred, held = eng._stabilize_prediction(
                state, mock.Mock(expected_total=collapsed)
            )
            self.assertTrue(held)
            self.assertIs(held_pred, eng.last_prediction)

        recovered = mock.Mock(expected_total=748_601.0)
        accepted, held = eng._stabilize_prediction(state, recovered)
        self.assertFalse(held)
        self.assertIs(accepted, recovered)

    def test_low_confidence_holds_one_frame_then_accepts(self):
        eng = self._engine()
        state = MatchState(
            in_auction=True, venue="fuhao", round_num=2, parse_confidence="low"
        )
        fresh = mock.Mock(expected_total=100.0)

        held_pred, held = eng._stabilize_prediction(state, fresh)
        self.assertTrue(held)
        self.assertIs(held_pred, eng.last_prediction)

        accepted, held = eng._stabilize_prediction(state, fresh)
        self.assertFalse(held)
        self.assertIs(accepted, fresh)

    def test_recovered_confidence_resumes_normally(self):
        eng = self._engine()
        state = MatchState(
            in_auction=True, venue="fuhao", round_num=2, parse_confidence="low"
        )
        eng._stabilize_prediction(state, mock.Mock(expected_total=100.0))
        state.parse_confidence = "high"
        fresh = mock.Mock(expected_total=3_900_000.0)
        accepted, held = eng._stabilize_prediction(state, fresh)
        self.assertFalse(held)
        self.assertIs(accepted, fresh)
        self.assertEqual(eng._parse_low_streak, 0)


if __name__ == "__main__":
    unittest.main()
