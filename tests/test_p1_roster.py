"""P1 Step 2: the roster must never assert a seat it cannot see clearly.

Evidence from the raw recordings:

* t=601 confirmation row: ``3P=ellen(0.689)`` is a *correct* read, so a 0.75
  floor would throw a real opponent away.
* t=40 left rail: ``2P=wanzhou(0.687)`` is a *wrong* read that overwrote the
  confirmed ``2P=miyabi(0.968)``, so the left rail needs a higher floor and may
  only fill seats that are still empty.

The two rails are different crops, so each seat records which rail produced it
(``match_source``) and a read is committed only after two consecutive frames
agree on it.
"""

import unittest
from unittest import mock

import numpy as np

from zzz_auction.characters import get_character
from zzz_auction.models import PlayerCandidate, PlayerSlot
from zzz_auction.vision import (
    AVATAR_MIN_SCORE,
    AVATAR_WEAK_SCORE,
    BoardVisionParser,
    MatchStateTracker,
)


def _noise_frame() -> np.ndarray:
    """A 720p frame whose every ROI has texture, so no crop is discarded."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)


def _slot(
    seat: int,
    slug: str = "",
    score: float = 0.0,
    top: tuple = (),
    source: str = "",
) -> PlayerSlot:
    slot = PlayerSlot(
        seat=seat,
        is_self=(seat == 1),
        avatar_score=score,
        match_source=source,
    )
    if slug:
        slot.character_slug = slug
        slot.character_name = slug
    if top:
        slot.top_candidates = [PlayerCandidate(slug=top[0], name=top[0], score=top[1])]
    return slot


def _fake_matcher(spec):
    """Stand in for ``match_player_crops`` with fixed per-seat scores."""

    def _match(crops, threshold=0.50, margin=0.02, allowed_slugs=None):
        out = []
        for seat, (slug, score) in enumerate(spec, 1):
            slot = PlayerSlot(
                seat=seat,
                is_self=(seat == 1),
                avatar_score=score,
                top_candidates=(
                    [PlayerCandidate(slug=slug, name=slug, score=score)] if slug else []
                ),
            )
            if slug and score >= threshold:
                slot.character_slug = slug
                slot.character_name = slug
            else:
                slot.warnings = ["头像低置信，角色待确认"]
            out.append(slot)
        return out

    return _match


class MatchPlayersRailTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = BoardVisionParser()

    def test_floors_are_per_rail(self) -> None:
        self.assertEqual(AVATAR_MIN_SCORE["confirm"], 0.65)
        self.assertEqual(AVATAR_MIN_SCORE["left"], 0.68)
        self.assertEqual(AVATAR_WEAK_SCORE, 0.65)

    def test_confirm_rail_never_falls_back_to_the_left_rail(self) -> None:
        # Only the left-rail avatars have texture; the confirmation row is
        # blank.  The old code silently switched rails here, which hid which
        # source produced a wrong seat.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rng = np.random.default_rng(3)
        for x0, y0, x1, y1 in self.parser.roi["rois"]["left_players"]["avatars"]:
            frame[y0:y1, x0:x1] = rng.integers(
                0, 255, (y1 - y0, x1 - x0, 3), dtype=np.uint8
            )
        with mock.patch(
            "zzz_auction.vision.match_player_crops",
            _fake_matcher([("wanzhou", 0.9)] * 4),
        ):
            self.assertEqual(self.parser.match_players(frame), [])
            left = self.parser.match_players(frame, prefer_left=True)
        self.assertEqual(len(left), 4)
        self.assertEqual({p.match_source for p in left}, {"left"})

    def test_floor_demotes_a_weak_seat_but_keeps_its_candidates(self) -> None:
        spec = [
            ("wanzhou", 0.90),
            ("ellen", 0.66),
            ("kafka", 0.64),
            ("miyabi", 0.80),
        ]
        frame = _noise_frame()
        with mock.patch("zzz_auction.vision.match_player_crops", _fake_matcher(spec)):
            confirm = self.parser.match_players(frame)
            left = self.parser.match_players(frame, prefer_left=True)

        # Confirmation floor is 0.65: 0.66 survives, 0.64 does not.
        self.assertEqual(
            [p.character_slug for p in confirm],
            ["wanzhou", "ellen", None, "miyabi"],
        )
        self.assertEqual(confirm[1].avatar_score, 0.66)
        self.assertIsNone(confirm[2].character_slug)
        self.assertEqual(confirm[2].avatar_score, 0.0)
        self.assertEqual(confirm[2].top_candidates[0].slug, "kafka")
        self.assertEqual({p.match_source for p in confirm}, {"confirm"})

        # Left floor is 0.68: the same 0.66 read is only a candidate.
        self.assertEqual(
            [p.character_slug for p in left],
            ["wanzhou", None, None, "miyabi"],
        )
        self.assertEqual(left[1].top_candidates[0].slug, "ellen")
        self.assertEqual(left[1].avatar_score, 0.0)
        self.assertTrue(left[1].warnings)
        self.assertEqual({p.match_source for p in left}, {"left"})

    def test_explicit_min_score_overrides_the_rail_default(self) -> None:
        spec = [("wanzhou", 0.90), ("ellen", 0.66), ("kafka", 0.80), ("miyabi", 0.80)]
        frame = _noise_frame()
        with mock.patch("zzz_auction.vision.match_player_crops", _fake_matcher(spec)):
            left = self.parser.match_players(frame, prefer_left=True, min_score=0.60)
        self.assertEqual(
            [p.character_slug for p in left],
            ["wanzhou", "ellen", "kafka", "miyabi"],
        )

    def test_blank_frame_yields_no_players(self) -> None:
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertEqual(self.parser.match_players(blank), [])
        self.assertEqual(self.parser.match_players(blank, prefer_left=True), [])


class RosterCommitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = MatchStateTracker(parser=object())  # type: ignore[arg-type]

    def _feed(self, column, source: str, times: int = 2) -> None:
        for _ in range(times):
            self.tracker._merge_roster(
                [
                    _slot(
                        p.seat,
                        p.character_slug or "",
                        p.avatar_score,
                        (p.top_candidates[0].slug, p.top_candidates[0].score)
                        if p.top_candidates
                        else (),
                        p.match_source,
                    )
                    for p in column
                ],
                source=source,
            )

    def test_first_frame_is_pending_and_the_second_commits(self) -> None:
        column = [
            _slot(1, "wanzhou", 0.895, source="confirm"),
            _slot(2, "miyabi", 0.968, source="confirm"),
            _slot(3, "nangongyu", 0.889, source="confirm"),
            _slot(4, "yeshunguang", 0.894, source="confirm"),
        ]
        self._feed(column, "confirm", times=1)
        self.assertEqual(self.tracker.state.players, [])
        self._feed(column, "confirm", times=1)
        self.assertEqual(
            [p.character_slug for p in self.tracker.state.players],
            ["wanzhou", "miyabi", "nangongyu", "yeshunguang"],
        )
        self.assertEqual(
            self.tracker._roster_slugs,
            ("wanzhou", "miyabi", "nangongyu", "yeshunguang"),
        )

    def test_disagreeing_frames_never_commit(self) -> None:
        first = [_slot(1, "wanzhou", 0.9), _slot(2, "miyabi", 0.95)]
        second = [_slot(1, "wanzhou", 0.9), _slot(2, "kafka", 0.82)]
        self._feed(first, "left", times=1)
        self._feed(second, "left", times=1)
        self.assertEqual(self.tracker.state.players, [])
        self._feed(second, "left", times=1)
        self.assertEqual(
            [p.character_slug for p in self.tracker.state.players],
            ["wanzhou", "kafka"],
        )

    def test_identified_seat_is_never_overwritten(self) -> None:
        # The t=40 regression: the left rail relabelled a confirmed 2P.
        confirm = [
            _slot(1, "wanzhou", 0.895, source="confirm"),
            _slot(2, "miyabi", 0.968, source="confirm"),
            _slot(3, "nangongyu", 0.889, source="confirm"),
            _slot(4, "", 0.0, top=("ellen", 0.60), source="confirm"),
        ]
        self._feed(confirm, "confirm")
        left = [
            _slot(1, "wanzhou", 0.839, source="left"),
            _slot(2, "wanzhou", 0.687, source="left"),
            _slot(3, "nangongyu", 0.831, source="left"),
            _slot(4, "", 0.0, top=("yeshunguang", 0.70), source="left"),
        ]
        self._feed(left, "left")
        players = self.tracker.state.players
        self.assertEqual(
            [p.character_slug for p in players],
            ["wanzhou", "miyabi", "nangongyu", "yeshunguang"],
        )
        # The confirmed score and source survive the noisier rail.
        self.assertEqual(players[1].avatar_score, 0.968)
        self.assertEqual(players[1].match_source, "confirm")
        # The empty seat was filled from the left rail.
        self.assertEqual(players[3].match_source, "left")

    def test_weak_seat_is_promoted_after_two_agreeing_frames(self) -> None:
        column = [
            _slot(1, "wanzhou", 0.841, source="left"),
            _slot(2, "", 0.0, top=("ellen", 0.66), source="left"),
            _slot(3, "kafka", 0.810, source="left"),
            _slot(4, "yeshunguang", 0.899, source="left"),
        ]
        self._feed(column, "left")
        seat2 = self.tracker.state.players[1]
        self.assertEqual(seat2.character_slug, "ellen")
        self.assertEqual(seat2.character_name, get_character("ellen").name)
        self.assertEqual(seat2.avatar_score, 0.66)
        self.assertTrue(any("双帧一致" in w for w in seat2.warnings))

    def test_weak_seat_below_the_relaxed_floor_stays_unidentified(self) -> None:
        column = [
            _slot(1, "wanzhou", 0.841, source="left"),
            _slot(2, "", 0.0, top=("ellen", 0.64), source="left"),
        ]
        self._feed(column, "left")
        seat2 = self.tracker.state.players[1]
        self.assertIsNone(seat2.character_slug)
        self.assertEqual(seat2.top_candidates[0].slug, "ellen")

    def test_no_candidates_clears_the_pending_read(self) -> None:
        column = [_slot(1, "wanzhou", 0.9), _slot(2, "miyabi", 0.95)]
        self._feed(column, "left", times=1)
        self.tracker._merge_roster([], source="left")
        self.assertIsNone(self.tracker._pending_players)
        self._feed(column, "left", times=1)
        self.assertEqual(self.tracker.state.players, [])

    def test_manual_seat_survives_a_conflicting_left_rail(self) -> None:
        self.tracker.set_manual_player(
            2,
            slug="miyabi",
            name="星见雅",
            threat_level="high",
            archetype="tier_pruning",
        )
        left = [
            _slot(1, "wanzhou", 0.84, source="left"),
            _slot(2, "wanzhou", 0.93, source="left"),
        ]
        self._feed(left, "left")
        seat2 = self.tracker.state.players[1]
        self.assertEqual(seat2.character_slug, "miyabi")
        self.assertTrue(seat2.manual_locked)


class SlotProvenanceTests(unittest.TestCase):
    def test_match_source_defaults_to_empty(self) -> None:
        self.assertEqual(PlayerSlot(seat=1).match_source, "")

    def test_model_dump_exposes_the_source_and_candidates(self) -> None:
        row = _slot(
            1, "wanzhou", 0.9, top=("wanzhou", 0.9), source="confirm"
        ).model_dump()
        self.assertEqual(row["match_source"], "confirm")
        self.assertEqual(row["top_candidates"][0]["slug"], "wanzhou")


if __name__ == "__main__":
    unittest.main()
