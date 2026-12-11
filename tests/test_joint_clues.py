import random
import unittest

from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.combinations import FillPool, SmallGroup
from zzz_auction.models import AggregateClues, BoardItem, MatchState, StatRow
from zzz_auction.predictor import AuctionPredictor
from zzz_auction.vision import BoardVisionParser, _display_tolerance


class JointClueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = CollectibleCatalog()
        cls.s_items = cls.catalog.filter_candidates(quality=4)
        cls.pair = StatRow(count=2, total_cells=6, avg_value=201000)

    def test_catalog_pair_and_repeat(self):
        group = SmallGroup(self.s_items, self.pair, self.catalog)
        self.assertEqual(len(group.completions[()]), 1)
        self.assertEqual(group.support, {4150008, 4300453})
        repeated = self.catalog.by_id[4150008]
        row = StatRow(count=2, total_value=repeated.value * 2)
        group = SmallGroup([repeated], row, self.catalog)
        remaining, _ = group.completions[(repeated.item_id,)][0]
        self.assertEqual(remaining, (repeated,))

    def test_occupied_prefix_and_empirical_limits(self):
        predictor = AuctionPredictor(self.catalog, 7)
        def estimate(board, clues=None):
            state = MatchState(board_items=board, clues=clues or AggregateClues())
            return predictor.predict(state, 32)
        self.assertIn("本局有效占格范围：90～118 格", estimate([]).notes)
        # A known cell at row 9, column 5 implies a prefix of at least 101.
        anchor = BoardItem(r0=8, c0=4, r1=8, c1=4, has_outline=False)
        self.assertIn("本局有效占格范围：101～118 格", estimate([anchor]).notes)
        anchor = BoardItem(r0=9, c0=9, r1=9, c1=9, has_outline=False)
        result = estimate([anchor])
        self.assertEqual(result.estimated_total_cells, 118)
        self.assertEqual(result.item_estimates[0].candidate_count,
                         len(self.catalog.filter_candidates(shape=(1, 1))))
        anchor = BoardItem(r0=9, c0=10, r1=9, c1=10)
        self.assertIn("本局有效占格范围：119～120 格", estimate([anchor]).notes)
        clues = AggregateClues(by_quality={q: StatRow(total_cells=17) for q in range(1, 6)})
        self.assertEqual(estimate([], clues).estimated_total_cells, 85)

    def test_known_count_and_cells_always_fit_when_possible(self):
        pool = FillPool(self.s_items, self.catalog, 120)
        rng = random.Random(13)
        for _ in range(60):
            drawn = pool.draw(rng, 17, 5)
            self.assertEqual((len(drawn), sum(i.occupied_cells for i in drawn)), (5, 17))
        self.assertEqual(pool.draw(rng, 17, 0), [])
        self.assertLessEqual(len(pool.draw(rng, 2, 99999)), 2)

    def test_rounded_display_and_merge(self):
        self.assertEqual(_display_tolerance("325.83K", 1), 10)
        self.assertEqual(_display_tolerance("1.26M", 0), 10000)
        row = StatRow(count=1, avg_value=220400, avg_value_tolerance=1000)
        group = SmallGroup(self.s_items, row, self.catalog)
        self.assertIn(4150008, group.support)
        BoardVisionParser._merge_stat(row, StatRow(avg_value=220400))
        self.assertEqual(row.avg_value_tolerance, 1)
        self.assertNotIn(4150008, SmallGroup(self.s_items, row, self.catalog).support)

    def test_joint_prediction_with_overlap_and_partial_reveal(self):
        # Two S items occupy the last six open cells. One is also the sole
        # collectible in category 5 and is partially revealed on the board.
        filler = next(it for it in self.catalog.items if it.quality == 1 and
                      it.occupied_cells == 1 and it.category_id != 5)
        holes = {(8, 10), (8, 11), (9, 10), (9, 11), (9, 8), (9, 9)}
        board = [BoardItem(r0=r, c0=c, r1=r, c1=c, exact_item_id=filler.item_id, quality=1)
                 for r in range(10) for c in range(12) if (r, c) not in holes]
        board.append(BoardItem(r0=8, c0=10, r1=8, c1=10, has_outline=False, quality=4, category_id=5))
        state = MatchState(board_items=board, clues=AggregateClues(
            total_items=116, by_quality={1: StatRow(total_cells=114), 4: self.pair},
            by_category={5: StatRow(count=1, total_cells=4, total_value=220000)},
        ))
        result = AuctionPredictor(self.catalog, 7).predict(state, 16)
        actual = 114 * filler.value + 402000
        self.assertEqual((result.p10, result.median_total, result.p90), (actual,) * 3)
        self.assertEqual(result.item_estimates[-1].candidate_count, 1)
        self.assertEqual(result.unknown_expected, 182000)

    def test_inconsistent_clues_are_visible(self):
        state = MatchState(clues=AggregateClues(by_quality={4: StatRow(count=1, total_value=13)}))
        result = AuctionPredictor(self.catalog, 2).predict(state, 10)
        self.assertTrue(any("无匹配组合" in note for note in result.notes))

    def test_two_complete_value_partitions_count_the_box_once(self):
        state = MatchState(clues=AggregateClues(
            by_quality={q: StatRow(total_value=120000 * q) for q in range(1, 6)},
            by_category={c: StatRow(total_value=300000) for c in range(1, 7)},
        ))
        result = AuctionPredictor(self.catalog, 4).predict(state, 32)
        self.assertEqual((result.p10, result.p90), (1800000, 1800000))

    def test_board_conflict_falls_back(self):
        state = MatchState(
            board_items=[BoardItem(r0=0, c0=0, r1=1, c1=1, quality=4, exact_item_id=4150008)],
            clues=AggregateClues(by_quality={4: StatRow(count=1, total_value=182000)}),
        )
        result = AuctionPredictor(self.catalog, 4).predict(state, 20)
        self.assertTrue(any("回退" in note for note in result.notes))


if __name__ == "__main__":
    unittest.main()
