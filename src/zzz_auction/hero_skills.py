"""Character skill schedule for the four clue rounds.

The vision layer observes the board; what a seat *already knows* comes from its
character's skill schedule.  This module is the single data-driven lookup that
turns ``character_slug`` + round number into concrete knowledge-state changes
(exhausted qualities/categories, free clue budget, auction/snipe bonuses).

It is used directly by ``research/sim_selfplay.py`` and indirectly by
``zzz_auction.characters`` for the live HUD.  Rules are expressed as plain data
so a balance patch only touches ``HERO_SKILLS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

QUALITY_NAME_TO_ID: Dict[str, int] = {"C": 1, "B": 2, "A": 3, "S": 4, "Z": 5}

# Canonical character slugs live in ``data/characters.json``.  Older builds and
# some offline fixtures still carry the legacy spellings; keep them resolvable
# without duplicating the skill table.
SLUG_ALIASES: Dict[str, str] = {
    "pelloy": "pelios",
    "perois": "pelios",
    "seve": "severian",
    "ju_fufu": "severian",
}


def canonical_slug(slug: Optional[str]) -> Optional[str]:
    """Normalize a character slug to its canonical ``characters.json`` form."""
    value = (slug or "").strip().lower()
    if not value:
        return None
    return SLUG_ALIASES.get(value, value)


@dataclass(frozen=True)
class HeroSkill:
    """One character's passive schedule.

    ``quality_by_round`` / ``category_by_round`` map a round to the tiers or
    categories that become fully known from that round onward.  The remaining
    fields describe clue-economy side effects.
    """

    slug: str
    name: str
    trigger_rounds: Tuple[int, ...] = ()
    quality_by_round: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    category_by_round: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    outline_categories_r1: Tuple[int, ...] = ()
    free_clues: int = 0
    extra_buy_round: Optional[int] = None
    auction_bonus_full_items: int = 0
    snipe_bonus_clues: int = 0
    steal_rounds: Tuple[int, ...] = ()
    min_personal_clue_stars: int = 0
    notes: str = ""


HERO_SKILLS: Dict[str, HeroSkill] = {
    "wanzhou": HeroSkill(
        slug="wanzhou",
        name="高阶线索",
        trigger_rounds=(1, 2, 3, 4),
        min_personal_clue_stars=4,
        notes="个人线索只刷 4★+",
    ),
    "lemier": HeroSkill(
        slug="lemier",
        name="品质全显",
        trigger_rounds=(4,),
        quality_by_round={4: (1, 2, 3, 4, 5)},
        notes="R4 起全盘品质公开",
    ),
    "miyabi": HeroSkill(
        slug="miyabi",
        name="逐级揭示",
        trigger_rounds=(1, 2, 3),
        quality_by_round={1: (1,), 2: (2,), 3: (3,)},
        notes="R1 C / R2 B / R3 A 轮廓排空",
    ),
    "vivian": HeroSkill(
        slug="vivian",
        name="线索窃取",
        trigger_rounds=(2, 3),
        steal_rounds=(2, 3),
        notes="R2/R3 各窃取一名对手 1 条线索",
    ),
    "ellen": HeroSkill(
        slug="ellen",
        name="收藏揭示",
        trigger_rounds=(1, 2, 3, 4),
        category_by_round={2: (5,), 3: (5,)},
        notes="R1 数量 / R2 轮廓 / R3 品质",
    ),
    "pelios": HeroSkill(
        slug="pelios",
        name="免费线索",
        trigger_rounds=(1, 2, 3, 4),
        free_clues=3,
        notes="累计 3 条免费线索，可跨回合保留",
    ),
    "nangongyu": HeroSkill(
        slug="nangongyu",
        name="贵重检测",
        trigger_rounds=(1,),
        outline_categories_r1=(3, 5),
        notes="R1 珠宝/收藏轮廓",
    ),
    "kafka": HeroSkill(
        slug="kafka",
        name="Z级检测",
        trigger_rounds=(1,),
        notes="R1 锁定 Z 级数量",
    ),
    "severian": HeroSkill(
        slug="severian",
        name="额外揭示",
        trigger_rounds=(1, 2, 3, 4),
        auction_bonus_full_items=2,
        notes="拍得线索额外 2 件完整信息",
    ),
    "yeshunguang": HeroSkill(
        slug="yeshunguang",
        name="品类揭示",
        trigger_rounds=(1, 2, 3),
        category_by_round={1: (1,), 2: (2,), 3: (3,)},
        notes="R1~R3 各随机排空 1 个品类（模拟器按固定顺序）",
    ),
    "fioni": HeroSkill(
        slug="fioni",
        name="额外线索",
        trigger_rounds=(1, 2, 3, 4),
        extra_buy_round=1,
        snipe_bonus_clues=2,
        notes="R1 可额外买 1 条；R2~R4 抢拍成功额外 2 条",
    ),
    "nicole": HeroSkill(
        slug="nicole",
        name="轮廓透视",
        trigger_rounds=(1, 2, 4),
        category_by_round={1: (4,), 2: (6,)},
        notes="R1/R2 品类品质，R4 已知品质转轮廓",
    ),
}


def skill_for(slug: Optional[str]) -> Optional[HeroSkill]:
    """Look up a skill by canonical or legacy slug (case/whitespace tolerant)."""
    return HERO_SKILLS.get(canonical_slug(slug))


def apply_round_start(
    slug: Optional[str],
    round_num: int,
    exhausted_qualities: List[int],
    exhausted_categories: List[int],
) -> List[str]:
    """Apply the round-start reveal in place and return human-readable notes."""
    skill = skill_for(slug)
    if skill is None or round_num <= 0:
        return []

    notes: List[str] = []

    for trigger, qualities in skill.quality_by_round.items():
        if round_num >= trigger:
            for quality in qualities:
                if quality not in exhausted_qualities:
                    exhausted_qualities.append(quality)

    for trigger, categories in skill.category_by_round.items():
        if round_num >= trigger:
            for category in categories:
                if category not in exhausted_categories:
                    exhausted_categories.append(category)
                    notes.append(
                        f"{skill.name}：R{trigger} 起 {category} 品类轮廓已排空"
                    )

    if round_num == 1:
        for category in skill.outline_categories_r1:
            if category not in exhausted_categories:
                exhausted_categories.append(category)
                notes.append(f"{skill.name}：R1 起 {category} 品类轮廓已揭示")

    if round_num in skill.steal_rounds:
        notes.append(f"{skill.name}：R{round_num} 窃取对手 1 条线索")

    return notes


def free_clue_budget(slug: Optional[str], used: int = 0) -> int:
    """Remaining free personal clues (pelios keeps unused ones across rounds)."""
    skill = skill_for(slug)
    if skill is None or skill.free_clues <= 0:
        return 0
    return max(0, int(skill.free_clues) - int(used))


def snipe_extra_clues(slug: Optional[str]) -> int:
    """Secret clues granted on a successful early snipe."""
    skill = skill_for(slug)
    return int(skill.snipe_bonus_clues) if skill else 0


def auction_bonus_items(slug: Optional[str]) -> int:
    """Full item reveals granted when winning a clue auction."""
    skill = skill_for(slug)
    return int(skill.auction_bonus_full_items) if skill else 0


def personal_min_stars(slug: Optional[str]) -> int:
    """Minimum star tier of the personal clue offers."""
    skill = skill_for(slug)
    return int(skill.min_personal_clue_stars) if skill else 0


def apply_info_clue(
    scope: str,
    target_value: object,
    dims: Sequence[str],
    round_num: int,
    exhausted_qualities: List[int],
    exhausted_categories: List[int],
    total_items: int,
) -> List[str]:
    """Record one received clue against the seat's knowledge state."""
    notes: List[str] = []

    if scope == "specific_quality" and target_value:
        label = str(target_value).upper()
        quality = QUALITY_NAME_TO_ID.get(label)
        if quality and quality in exhausted_qualities:
            notes.append(f"{label} 品质已排空，线索冗余")

    if scope == "specific_category" and target_value:
        try:
            category = int(target_value)
        except (TypeError, ValueError):
            category = None
        if category and category in exhausted_categories:
            notes.append(f"{category} 品类已排空，线索冗余")

    if "outline" in (dims or ()):
        notes.append("获得轮廓信息")

    return notes
