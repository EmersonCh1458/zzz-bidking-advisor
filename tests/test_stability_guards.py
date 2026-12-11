import unittest

from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.models import AggregateClues, BoardItem, MatchState, PredictionResult
from zzz_auction.predictor import AuctionPredictor, is_transient_prediction_drop
from zzz_auction.server import AppEngine
from zzz_auction.vision import BoardVisionParser, parse_debrief_texts


def _prediction(total: float, p25: float, p75: float) -> PredictionResult:
    return PredictionResult(
        expected_total=total,
        median_total=total,
        p10=p25,
        p25=p25,
        p75=p75,
        p90=p75,
        known_expected=0,
        known_min=0,
        known_max=0,
        unknown_expected=0,
        estimated_total_cells=0,
        revealed_cells=0,
        unknown_cells=0,
        recommended_bid_safe=0,
        recommended_bid_fair=0,
        simulations=100,
        effective_sample_size=100,
    )


class StabilityGuardTests(unittest.TestCase):
    def setUp(self):
        self.catalog = CollectibleCatalog()

    def test_conflicting_total_items_is_ignored_instead_of_collapsing(self):
        ones = [it for it in self.catalog.items if it.rows == 1 and it.cols == 1][:10]
        self.assertEqual(len(ones), 10)
        board = [
            BoardItem(r0=0, c0=index, r1=0, c1=index, exact_item_id=item.item_id)
            for index, item in enumerate(ones)
        ]
        state = MatchState(
            in_auction=True,
            clues=AggregateClues(total_items=5),
            board_items=board,
        )
        result = AuctionPredictor(self.catalog, seed=37).predict(state, n_sim=128)

        self.assertGreater(result.expected_total, sum(it.value for it in ones))
        self.assertGreater(result.unknown_cells, 0)
        self.assertGreater(result.p75, result.p25)
        self.assertTrue(
            any("已忽略件数约束" in note or "件数线索" in note for note in result.notes)
        )

    def test_transient_drop_requires_material_and_tight_low_result(self):
        previous = _prediction(8_224_992, 7_500_000, 9_000_000)
        collapsed = _prediction(1_612_266, 1_612_266, 1_612_266)
        normal = _prediction(7_879_580, 7_100_000, 8_600_000)
        wide = _prediction(1_612_266, 1_000_000, 2_300_000)

        self.assertTrue(is_transient_prediction_drop(previous, collapsed))
        self.assertFalse(is_transient_prediction_drop(previous, normal))
        self.assertFalse(is_transient_prediction_drop(previous, wide))
        self.assertFalse(is_transient_prediction_drop(None, collapsed))

    def test_engine_holds_first_collapsed_frame_and_accepts_second(self):
        engine = AppEngine()
        state = MatchState(in_auction=True, venue="fuhao", round_num=2)
        high = _prediction(8_224_992, 7_500_000, 9_000_000)
        low = _prediction(1_612_266, 1_612_266, 1_612_266)

        engine.last_prediction = high
        engine._prediction_context = ("fuhao", 2)
        first, held = engine._stabilize_prediction(state, low)
        self.assertTrue(held)
        self.assertIs(first, high)
        second, held = engine._stabilize_prediction(state, low)
        self.assertFalse(held)
        self.assertIs(second, low)

    def test_match_warning_logs_once_per_match(self):
        engine = AppEngine()
        warning = "角色技能需在记录栏读取品质件数，当前未解析到文本"
        self.assertTrue(engine._match_warning_is_new(warning))
        self.assertFalse(engine._match_warning_is_new(warning))
        engine._match_warning_keys.clear()
        self.assertTrue(engine._match_warning_is_new(warning))

    def test_debrief_repairs_missing_thousands_without_touching_normal_values(self):
        repaired = parse_debrief_texts("BID WON", "1P", "306,800", "280", "0", [])
        self.assertIsNotNone(repaired)
        self.assertEqual(repaired.winner_cost, 280_000)

        normal = parse_debrief_texts(
            "BID WON", "1P", "306,800", "280,000", "26,800", []
        )
        self.assertIsNotNone(normal)
        self.assertEqual(normal.winner_cost, 280_000)

    def test_reference_range_joins_wrapped_thousands_group(self):
        lo, hi = BoardVisionParser._choose_ref_range("", "2,005,000", "22,000,\n000")
        self.assertEqual((lo, hi), (2_005_000, 22_000_000))

        lo, hi = BoardVisionParser._choose_ref_range("2,005,000 ~ 22,000,000", "", "")
        self.assertEqual((lo, hi), (2_005_000, 22_000_000))
