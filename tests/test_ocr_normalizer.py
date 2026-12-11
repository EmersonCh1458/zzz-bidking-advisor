import unittest

from zzz_auction.ocr_normalizer import (
    NormalizationStats,
    has_chinese,
    normalize_clue_text,
)


class NormalizeClueTextTests(unittest.TestCase):
    def test_z_read_as_yi(self):
        self.assertEqual(normalize_clue_text("所有乙级藏品")[0], "所有Z级藏品")

    def test_z_read_as_two(self):
        self.assertEqual(normalize_clue_text("最高品质为2级")[0], "最高品质为Z级")

    def test_s_read_as_five(self):
        self.assertEqual(normalize_clue_text("5级共3件")[0], "S级共3件")

    def test_b_read_as_eight(self):
        self.assertEqual(normalize_clue_text("8级藏品")[0], "B级藏品")

    def test_prefix_is_preserved(self):
        for prefix in ("所有", "全部", "不含", "没有", "显示", "揭示"):
            out = normalize_clue_text(prefix + "乙级")[0]
            self.assertEqual(out, prefix + "Z级", "前缀 %s 被吞掉了" % prefix)

    def test_typo_fixes(self):
        self.assertEqual(normalize_clue_text("推品")[0], "藏品")
        self.assertEqual(normalize_clue_text("导示")[0], "显示")
        self.assertEqual(normalize_clue_text("品所")[0], "品质")
        self.assertEqual(normalize_clue_text("轮郭")[0], "轮廓")

    def test_two_fixes_chain(self):
        # 8级 -> B级 与 总占数 -> 总占格数 应同时生效
        out = normalize_clue_text("8级藏品总占数")[0]
        self.assertEqual(out, "B级藏品总占格数")

    def test_numbers_untouched(self):
        for s in ("7,220,000", "6,641,250", "104", "3 件"):
            self.assertEqual(normalize_clue_text(s)[0], s)

    def test_aggressive_strips_confidence_noise(self):
        out, fixes = normalize_clue_text("S级共3件 1.00", aggressive=True)
        self.assertEqual(out, "S级共3件")
        self.assertTrue(any("噪点" in f for f in fixes))

    def test_non_aggressive_keeps_noise(self):
        out, _ = normalize_clue_text("S级共3件 1.00", aggressive=False)
        self.assertIn("1.00", out)

    def test_reports_applied_fixes(self):
        _, fixes = normalize_clue_text("所有乙级藏品")
        self.assertEqual(len(fixes), 1)
        self.assertIn("Z级", fixes[0])

    def test_clean_text_reports_nothing(self):
        _, fixes = normalize_clue_text("所有Z级藏品共3件")
        self.assertEqual(fixes, [])

    def test_has_chinese(self):
        self.assertTrue(has_chinese("S级"))
        self.assertFalse(has_chinese("7,220,000"))
        self.assertFalse(has_chinese(""))


class StatsTests(unittest.TestCase):
    def test_counts_only_corrections(self):
        st = NormalizationStats()
        st.record("所有乙级", "所有Z级", ["所有乙级 -> 所有Z级"])
        st.record("正常文本", "正常文本", [])
        snap = st.snapshot()
        self.assertEqual(snap["total"], 2)
        self.assertEqual(snap["corrected"], 1)
        self.assertEqual(len(snap["recent"]), 1)

    def test_log_is_bounded(self):
        st = NormalizationStats(max_log=3)
        for i in range(10):
            st.record("乙级%d" % i, "Z级%d" % i, ["x"])
        self.assertLessEqual(len(st.snapshot()["recent"]), 3)


if __name__ == "__main__":
    unittest.main()
