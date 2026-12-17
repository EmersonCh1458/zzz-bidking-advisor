from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from .models import (
    CATEGORY_NAMES,
    LABEL_TO_QUALITY,
    NAME_TO_CATEGORY,
    MatchState,
    PlayerCandidate,
    PlayerSlot,
)
from .paths import resource_root

DATA_DIR = resource_root() / "data"
DEFAULT_CHARACTERS_JSON = DATA_DIR / "characters.json"
DEFAULT_AVATAR_DIR = DATA_DIR / "characters"
DEFAULT_VARIANTS_DIR = DATA_DIR / "characters_variants"


@dataclass
class CharacterProfile:
    id: int
    slug: str
    name: str
    short_name: str
    faction: str
    skill_name: str
    skill_text: str
    avatar_file: str
    trigger_rounds: List[int]
    hard_constraints: Dict[str, object]
    game_theory_tags: List[str] = field(default_factory=list)
    threat_level: str = "medium"
    archetype: str = ""
    snipe_risk: str = "low"
    threat_by_round: Dict[int, str] = field(default_factory=dict)
    note: str = ""

    @property
    def avatar_path(self) -> Path:
        return DEFAULT_AVATAR_DIR / self.avatar_file

    def effective_threat(self, round_num: int) -> str:
        """Return base threat or the latest round-escalated threat <= round_num."""
        if not self.threat_by_round:
            return self.threat_level
        r = max(1, int(round_num or 1))
        eligible = [
            lvl for rnd, lvl in sorted(self.threat_by_round.items()) if rnd <= r
        ]
        return eligible[-1] if eligible else self.threat_level


def _imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Read an image on Windows without relying on the ANSI code page."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def load_characters(path: Optional[Path] = None) -> Dict[str, CharacterProfile]:
    data_path = Path(path) if path is not None else DEFAULT_CHARACTERS_JSON
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    result: Dict[str, CharacterProfile] = {}
    for row in raw.get("characters", []):
        opponent = row.get("opponent_modeling") or {}
        name = re.sub(r"\s+", "", str(row["name"]))
        profile = CharacterProfile(
            id=int(row["id"]),
            slug=str(row["slug"]),
            name=name,
            short_name=re.sub(r"\s+", "", str(row.get("short_name") or name)),
            faction=str(row.get("faction", "")),
            skill_name=str(row.get("skill_name", "")),
            skill_text=str(row.get("skill_text", "")),
            avatar_file=str(row.get("avatar_file", "")),
            trigger_rounds=[int(x) for x in row.get("trigger_rounds", [])],
            hard_constraints=dict(row.get("hard_constraints") or {}),
            game_theory_tags=[str(x) for x in row.get("game_theory_tags", [])],
            threat_level=str(opponent.get("threat_level", "medium")),
            archetype=str(opponent.get("archetype", "")),
            snipe_risk=str(opponent.get("snipe_risk", "low")),
            threat_by_round={
                int(k): str(v)
                for k, v in (opponent.get("threat_by_round") or {}).items()
            },
            note=str(opponent.get("note", "")),
        )
        result[profile.slug] = profile
    return result


_PROFILES: Optional[Dict[str, CharacterProfile]] = None


def _profiles() -> Dict[str, CharacterProfile]:
    global _PROFILES
    if _PROFILES is None:
        _PROFILES = load_characters()
    return _PROFILES


def get_character(
    key: str, profiles: Optional[Dict[str, CharacterProfile]] = None
) -> CharacterProfile:
    table = profiles or _profiles()
    if key in table:
        return table[key]
    needle = re.sub(r"\s+", "", str(key))
    for profile in table.values():
        if needle in {
            re.sub(r"\s+", "", profile.name),
            re.sub(r"\s+", "", profile.short_name),
        }:
            return profile
    raise KeyError(f"unknown character: {key}")


def self_player(state: MatchState) -> Optional[PlayerSlot]:
    for player in state.players:
        if player.is_self:
            return player
    for player in state.players:
        if player.seat == 1:
            return player
    return None


def self_character(
    state: MatchState,
    profiles: Optional[Dict[str, CharacterProfile]] = None,
) -> Optional[CharacterProfile]:
    slot = self_player(state)
    if slot is None or not slot.character_slug:
        return None
    try:
        return get_character(slot.character_slug, profiles)
    except KeyError:
        return None


@dataclass
class CharacterConstraints:
    exhausted_qualities: Set[int] = field(default_factory=set)
    exhausted_categories: Set[int] = field(default_factory=set)
    grey_allowed_categories: Optional[Set[int]] = None
    unknown_excluded_categories: Set[int] = field(default_factory=set)
    personal_clue_min_stars: Optional[int] = None
    free_clues_total: int = 0
    auction_win_bonus_full_items: int = 0
    r1_extra_buy: int = 0
    snipe_bonus_clues: int = 0
    known_quality_count: Dict[int, int] = field(default_factory=dict)
    known_category_count: Dict[int, int] = field(default_factory=dict)
    steal_rounds: List[int] = field(default_factory=list)
    r4_full_quality: bool = False
    r4_full_reveal_fraction_cat5: float = 0.0
    snipe_threat: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def personal_clue_min_quality(self) -> Optional[int]:
        return self.personal_clue_min_stars


_CATEGORY_WORDS = {cid: name for cid, name in CATEGORY_NAMES.items()}
_CATEGORY_WORDS.update({cid: name[:2] for cid, name in CATEGORY_NAMES.items()})


def _rounds_leq(mapping: object, round_num: int) -> Set[int]:
    values: Set[int] = set()
    if not isinstance(mapping, dict):
        return values
    for key, raw in mapping.items():
        try:
            when = int(key)
        except (TypeError, ValueError):
            continue
        if when <= round_num and isinstance(raw, (list, tuple)):
            values.update(int(x) for x in raw)
    return values


def _parse_quality_counts(texts: Sequence[str]) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for text in texts:
        compact = re.sub(r"\s+", "", text)
        for label, quality in LABEL_TO_QUALITY.items():
            patterns = [
                rf"{label}级[^0-9]{{0,20}}?(\d+)件",
                rf"(?:^|[^A-Z]){label}[^0-9A-Z]{{0,10}}?(\d+)件",
            ]
            for pattern in patterns:
                match = re.search(pattern, compact)
                if match:
                    counts[quality] = int(match.group(1))
                    break
    return counts


def _parse_category_hints(texts: Sequence[str]) -> Tuple[Set[int], Set[int]]:
    """Return (explicitly exhausted categories, category counts)."""
    exhausted: Set[int] = set()
    counts: Dict[int, int] = {}
    exhaust_markers = (
        "不会出现",
        "不含",
        "没有",
        "不存在",
        "已揭示全部",
        "已排空",
        "全部揭示",
        "全部显示",
    )
    for text in texts:
        compact = re.sub(r"\s+", "", text)
        for cid, word in _CATEGORY_WORDS.items():
            if word not in compact:
                continue
            # 排除“收藏纪念类藏品共 N 件”被误判为排空。
            if any(marker in compact for marker in exhaust_markers):
                exhausted.add(cid)
            count_match = re.search(
                rf"{re.escape(word)}类?藏品?(?:共有|有|数量为?|共)(\d+)件", compact
            )
            if count_match:
                counts[cid] = int(count_match.group(1))
    return exhausted, counts


def derive_constraints(
    profile: Union[CharacterProfile, str],
    round_num: int,
    clue_texts: Optional[Iterable[str]] = None,
    profiles: Optional[Dict[str, CharacterProfile]] = None,
) -> CharacterConstraints:
    """Turn a character's JSON hard constraints into round-scoped pruning rules.

    A character can appear in several seats; these constraints always describe
    one seat and are merged by the caller when that seat is the active player.
    """
    if isinstance(profile, str):
        profile = get_character(profile, profiles)
    hc = profile.hard_constraints
    result = CharacterConstraints()
    texts = [str(t) for t in (clue_texts or [])]

    if "exhausted_qualities_by_round" in hc:
        result.exhausted_qualities.update(
            _rounds_leq(hc["exhausted_qualities_by_round"], round_num)
        )
    grey = hc.get("grey_outline_allowed_categories")
    if "exhausted_categories_by_round" in hc:
        exhausted = _rounds_leq(hc["exhausted_categories_by_round"], round_num)
        # 南宫羽's "outline_only" skill turns 3/5 into grey outlines; it does not
        # empty those categories from the box.  Only the non-grey remainder is
        # category-excluded.
        if hc.get("reveal_type") == "outline_only" and isinstance(
            grey, (list, tuple, set)
        ):
            exhausted -= {int(x) for x in grey}
        result.exhausted_categories.update(exhausted)

    if isinstance(grey, (list, tuple, set)):
        result.grey_allowed_categories = {int(x) for x in grey}
        # R1 skill reveals those categories as grey outlines; unknown cells in
        # the rest of the box therefore do not contain them.
        if round_num >= 1:
            result.unknown_excluded_categories.update(int(x) for x in grey)

    if "personal_clue_min_stars" in hc:
        result.personal_clue_min_stars = int(hc["personal_clue_min_stars"])
    if "free_personal_clues_total" in hc:
        result.free_clues_total = int(hc["free_personal_clues_total"])
    if "clue_auction_win_bonus_full_items" in hc:
        result.auction_win_bonus_full_items = int(
            hc["clue_auction_win_bonus_full_items"]
        )
    if "r1_extra_buy" in hc and round_num == 1:
        result.r1_extra_buy = int(hc["r1_extra_buy"])
    if "snipe_bonus_clues" in hc:
        result.snipe_bonus_clues = int(hc["snipe_bonus_clues"])
        result.snipe_threat = profile.threat_level == "very_high" or round_num >= 2
    if "steals_random_player_clue_rounds" in hc:
        rounds = [int(x) for x in hc["steals_random_player_clue_rounds"]]
        result.steal_rounds = [r for r in rounds if r <= round_num]
    if "full_quality_revealed_round" in hc:
        result.r4_full_quality = round_num >= int(hc["full_quality_revealed_round"])
    if "r4_full_reveal_fraction_cat5" in hc:
        result.r4_full_reveal_fraction_cat5 = float(hc["r4_full_reveal_fraction_cat5"])

    known_quality = _rounds_leq(hc.get("known_quality_count_round"), round_num)
    if known_quality:
        parsed = _parse_quality_counts(texts)
        for quality in known_quality:
            if quality in parsed:
                result.known_quality_count[quality] = parsed[quality]
        if not parsed:
            result.notes.append("角色技能需在记录栏读取品质件数，当前未解析到文本")

    known_category = _rounds_leq(hc.get("known_category_count_round"), round_num)
    if known_category:
        parsed_categories, parsed_counts = _parse_category_hints(texts)
        for cid in known_category:
            if cid in parsed_counts:
                result.known_category_count[cid] = parsed_counts[cid]
        if not parsed_counts:
            result.notes.append("角色技能需在记录栏读取品类件数，当前未解析到文本")

    if "exhausts_one_random_category_per_round" in hc:
        parsed_categories, _ = _parse_category_hints(texts)
        if parsed_categories:
            result.exhausted_categories.update(parsed_categories)
            for cid in sorted(parsed_categories):
                result.notes.append(f"叶瞬光排空品类：{CATEGORY_NAMES.get(cid, cid)}")
        else:
            result.notes.append("叶瞬光本回合排空一个随机品类，等待记录栏文本确认")

    if profile.slug == "nicole":
        result.notes.append("妮可 R1/R2 仅知品类品质，虚线锚点需保留尺寸不确定性")
        if round_num >= 4:
            result.notes.append("妮可 R4 已知品质藏品转为精确轮廓")
    if profile.slug == "ellen" and round_num >= 1:
        result.notes.append("艾莲 R1 已知收藏纪念类总件数；R2 起该类排空")
    if profile.slug == "vivian" and result.steal_rounds:
        result.notes.append("薇薇安 R2/R3 可能窃取我方个人/拍卖线索")
    if result.snipe_threat:
        result.notes.append("菲欧妮在场：R2~R4 抢拍威胁极高")
    return result


# ---------------------------------------------------------------------------
# Avatar matching
# ---------------------------------------------------------------------------

_AVATAR_CACHE: Optional[Tuple[str, List[Tuple[str, str, np.ndarray, np.ndarray]]]] = (
    None
)


def _avatar_signature(gray: np.ndarray) -> np.ndarray:
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    resized = cv2.GaussianBlur(resized, (3, 3), 0)
    resized -= float(resized.mean())
    norm = float(np.linalg.norm(resized))
    return resized / norm if norm > 1e-6 else resized


def load_character_avatar_variants(
    profiles: Optional[Dict[str, CharacterProfile]] = None,
    variants_dir: Optional[Path] = None,
) -> Dict[str, List[Path]]:
    """Discover supplementary avatar PNGs grouped by character ``slug``.

    Variant files use ``<id>_<slug>.png`` or ``<id>_<slug>__wiki_<name>.png``
    naming.  They are extra templates for an existing character, never new
    character identities.
    """
    table = profiles or _profiles()
    directory = Path(variants_dir) if variants_dir is not None else DEFAULT_VARIANTS_DIR
    if not directory.is_dir():
        return {}
    by_id = {int(profile.id): profile for profile in table.values()}
    result: Dict[str, List[Path]] = {}
    for path in sorted(directory.glob("*.png"), key=lambda p: p.name.lower()):
        if not path.is_file():
            continue
        head = path.stem.split("__", 1)[0]
        profile: Optional[CharacterProfile] = None
        match = re.match(r"^(\d+)_(.+)$", head)
        if match:
            profile = table.get(match.group(2)) or by_id.get(int(match.group(1)))
        if profile is None:
            profile = table.get(head)
        if profile is None:
            continue
        result.setdefault(profile.slug, []).append(path)
    return result


def load_character_avatars(
    profiles: Optional[Dict[str, CharacterProfile]] = None,
    variants_dir: Optional[Path] = None,
) -> List[Tuple[str, str, np.ndarray, np.ndarray]]:
    """Load character avatars as (slug, name, signature, 256px gray template).

    Primary ``data/characters`` portraits come first, followed by every
    supplementary variant from ``data/characters_variants`` under the same
    character slug.
    """
    global _AVATAR_CACHE
    table = profiles or _profiles()
    variant_paths = load_character_avatar_variants(table, variants_dir)
    key_parts = [f"{p.slug}:{p.avatar_file}" for p in table.values()]
    for slug, paths in sorted(variant_paths.items()):
        for path in paths:
            try:
                stat = path.stat()
                stamp = f"{stat.st_mtime_ns}:{stat.st_size}"
            except OSError:
                stamp = "0:0"
            key_parts.append(f"v:{slug}:{path.name}:{stamp}")
    key = "|".join(key_parts)
    if _AVATAR_CACHE is not None and _AVATAR_CACHE[0] == key:
        return _AVATAR_CACHE[1]
    rows: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
    for profile in table.values():
        image = _imread_unicode(profile.avatar_path, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        template = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        rows.append((profile.slug, profile.name, _avatar_signature(gray), template))
    for slug, paths in sorted(variant_paths.items()):
        profile = table[slug]
        for path in paths:
            image = _imread_unicode(path, cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            template = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
            rows.append((slug, profile.name, _avatar_signature(gray), template))
    _AVATAR_CACHE = (key, rows)
    return rows


def _avatar_face(image: np.ndarray, is_portrait: bool = True) -> np.ndarray:
    """Normalise a portrait or live circular avatar to a 128px face crop."""
    if image.ndim == 3:
        # Character portraits include a dark selection frame on the top/right.
        image = (
            image[15:128, 0:116]
            if is_portrait and image.shape[0] >= 128 and image.shape[1] >= 128
            else image
        )
        height, width = image.shape[:2]
        size = int(min(height, width) * 0.94)
        x0 = (width - size) // 2
        y0 = (height - size) // 2
        face = image[y0 : y0 + size, x0 : x0 + size].copy()
    else:
        face = image
    face = cv2.resize(face, (128, 128), interpolation=cv2.INTER_AREA)
    # Badges and the green "ready" tick sit in the upper corners.
    corner = int(128 * 0.30)
    face[:corner, :corner] = 0
    face[:corner, -corner:] = 0
    return face


def _circular_mask(shape: Tuple[int, ...], fraction: float = 0.45) -> np.ndarray:
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(
        mask,
        (width // 2, height // 2),
        int(min(height, width) * fraction),
        255,
        -1,
    )
    return mask


_FULL_FACE_MASK: Optional[np.ndarray] = None


def _full_face_mask() -> np.ndarray:
    global _FULL_FACE_MASK
    if _FULL_FACE_MASK is None:
        mask = _circular_mask((128, 128))
        corner = int(128 * 0.30)
        mask[:corner, :corner] = 0
        mask[:corner, -corner:] = 0
        _FULL_FACE_MASK = mask
    return _FULL_FACE_MASK


_AVATAR_FEATURE_CACHE: Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray]] = {}


def _region_histogram(
    face: np.ndarray, mode: str, region: Optional[Tuple[float, float, float, float]]
) -> np.ndarray:
    mask = _full_face_mask()
    if region is not None:
        y0, y1, x0, x1 = [int(v * 128) for v in region]
        face = face[y0:y1, x0:x1]
        mask = mask[y0:y1, x0:x1]
    if mode == "lab":
        converted = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
        channels, ranges, bins = [1, 2], [0, 256, 0, 256], [8, 8]
    elif mode == "hsv":
        converted = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
        channels, ranges, bins = [0, 1], [0, 180, 0, 256], [8, 8]
    else:  # hue
        converted = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
        channels, ranges, bins = [0], [0, 180], [24]
    histogram = cv2.calcHist([converted], channels, mask, bins, ranges)
    cv2.normalize(histogram, histogram)
    return histogram


_AVATAR_REGIONS: Dict[str, Optional[Tuple[float, float, float, float]]] = {
    "full": None,
    "eyes": (0.28, 0.55, 0.12, 0.88),
    "hair": (0.00, 0.40, 0.05, 0.95),
    "lower": (0.55, 1.00, 0.05, 0.95),
}


def _bhattacharyya(left: np.ndarray, right: np.ndarray) -> float:
    return float(1.0 - cv2.compareHist(left, right, cv2.HISTCMP_BHATTACHARYYA))


def _face_histogram_features(face: np.ndarray) -> Dict[str, np.ndarray]:
    features: Dict[str, np.ndarray] = {}
    for region_name, region in _AVATAR_REGIONS.items():
        for mode in ("lab", "hsv"):
            features[f"{region_name}_{mode}"] = _region_histogram(face, mode, region)
    for region_name in ("full", "eyes"):
        features[f"{region_name}_hue"] = _region_histogram(
            face, "hue", _AVATAR_REGIONS[region_name]
        )
    return features


def _extract_avatar_features(
    path: Path, is_portrait: bool
) -> Optional[Tuple[Dict[str, np.ndarray], np.ndarray]]:
    key = f"{path}:{int(is_portrait)}"
    cached = _AVATAR_FEATURE_CACHE.get(key)
    if cached is not None:
        return cached
    image = _imread_unicode(path, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    face = _avatar_face(image, is_portrait=is_portrait)
    features = _face_histogram_features(face)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    template = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    result = (features, template)
    _AVATAR_FEATURE_CACHE[key] = result
    return result


def _score_against_reference(
    crop: np.ndarray,
    face: np.ndarray,
    reference: Dict[str, np.ndarray],
    template: np.ndarray,
    *,
    face_features: Optional[Dict[str, np.ndarray]] = None,
    probes: Optional[List[np.ndarray]] = None,
) -> float:
    if probes is None:
        similarities = [_multiscale_template_score(crop, template)]
    else:
        similarities = [_template_score_from_probes(template, probes)]
    if face_features is None:
        face_features = _face_histogram_features(face)
    for key, ref_hist in reference.items():
        current = face_features.get(key)
        if current is not None:
            similarities.append(_bhattacharyya(current, ref_hist))
    return float(sum(similarities) / len(similarities))


def _avatar_feature_score(
    crop: np.ndarray,
    profile: CharacterProfile,
    template: np.ndarray,
    variant_paths: Optional[Sequence[Path]] = None,
    *,
    _precomputed: Optional[Tuple[List[np.ndarray], Dict[str, np.ndarray]]] = None,
) -> float:
    face = _avatar_face(crop, is_portrait=False)
    if _precomputed is None:
        probes = _template_probes(crop)
        face_features = _face_histogram_features(face)
    else:
        probes, face_features = _precomputed

    references: List[Tuple[Dict[str, np.ndarray], np.ndarray]] = []
    portrait_ref = _extract_avatar_features(profile.avatar_path, is_portrait=True)
    if portrait_ref is not None:
        references.append((portrait_ref[0], template))
    ingame_path = DEFAULT_AVATAR_DIR / "ingame" / profile.avatar_file
    if ingame_path.exists():
        ingame_ref = _extract_avatar_features(ingame_path, is_portrait=False)
        if ingame_ref is not None:
            references.append((ingame_ref[0], ingame_ref[1]))

    if variant_paths is None:
        variant_paths = load_character_avatar_variants({profile.slug: profile}).get(
            profile.slug, []
        )
    for variant_path in variant_paths:
        variant_ref = _extract_avatar_features(Path(variant_path), is_portrait=False)
        if variant_ref is not None:
            references.append((variant_ref[0], variant_ref[1]))

    if not references:
        return 0.0
    best = 0.0
    for reference, reference_template in references:
        best = max(
            best,
            _score_against_reference(
                crop,
                face,
                reference,
                reference_template,
                face_features=face_features,
                probes=probes,
            ),
        )
    return best


def _inner_face_crop(gray: np.ndarray, fraction: float = 0.72) -> np.ndarray:
    """Drop the circular frame/background before comparing face crops."""
    height, width = gray.shape[:2]
    if height < 8 or width < 8:
        return gray
    crop_h = max(4, int(height * fraction))
    crop_w = max(4, int(width * fraction))
    x0 = max(0, (width - crop_w) // 2)
    y0 = max(0, int(height * 0.04) + (height - crop_h) // 2)
    return gray[y0 : y0 + crop_h, x0 : x0 + crop_w]


def _template_probes(gray_crop: np.ndarray) -> List[np.ndarray]:
    inner = _inner_face_crop(gray_crop)
    if inner.size == 0:
        return []
    return [
        cv2.resize(inner, (size, size), interpolation=cv2.INTER_AREA)
        for size in range(96, 177, 8)
    ]


def _template_score_from_probes(
    template: np.ndarray, probes: Sequence[np.ndarray]
) -> float:
    best = 0.0
    for probe in probes:
        result = cv2.matchTemplate(template, probe, cv2.TM_CCOEFF_NORMED)
        best = max(best, float(result.max()))
    return best


def _multiscale_template_score(crop: np.ndarray, template: np.ndarray) -> float:
    """Best NCC of the inner face at plausible scales against the portrait.

    The in-game avatar is a zoomed circular crop of the character portrait, so
    fixed-size template matching fails whenever the zoom differs.  Sliding a
    small set of scales recovers the face without pretending a low score is a
    certain identity.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    probes = _template_probes(gray)
    if not probes:
        return 0.0
    return _template_score_from_probes(template, probes)


def match_player_crops(
    crops: Sequence[np.ndarray],
    profiles: Optional[Dict[str, CharacterProfile]] = None,
    threshold: float = 0.50,
    margin: float = 0.02,
    allowed_slugs: Optional[Iterable[str]] = None,
    variants_dir: Optional[Path] = None,
) -> List[PlayerSlot]:
    """Match 1P..4P crops independently.

    Multiple seats may legitimately share the same character (observed in real
    matches: 3P and 4P both picked 叶瞬光).  Never force a unique 12P4
    assignment; each slot takes its own argmax.

    Character portraits use a different crop/framing from the in-game circular
    avatars, so raw template scores can be ambiguous.  When ``margin`` is set,
    a slot is only labelled when the best match also beats the runner-up by
    that margin; otherwise it stays unnamed and exposes a low-confidence hint.
    This is deliberately fail-safe: a wrong role would poison opponent alerts.
    """
    table = profiles or _profiles()
    avatars = load_character_avatars(table, variants_dir)
    if allowed_slugs is not None:
        allowed = {slug for slug in allowed_slugs if slug}
        if allowed:
            avatars = [row for row in avatars if row[0] in allowed]
    avatars_by_slug: Dict[str, List[np.ndarray]] = {}
    for slug, _name, _ref, template in avatars:
        avatars_by_slug.setdefault(slug, []).append(template)
    variants_by_slug = load_character_avatar_variants(table, variants_dir)
    by_slug = {p.slug: p for p in table.values()}
    players: List[PlayerSlot] = []
    for index, crop in enumerate(crops[:4]):
        seat = index + 1
        if crop is None or getattr(crop, "size", 0) == 0:
            players.append(PlayerSlot(seat=seat, is_self=(seat == 1)))
            continue
        scores: List[Tuple[float, str]] = []
        if avatars_by_slug:
            crop_face = _avatar_face(crop, is_portrait=False)
            crop_gray = (
                cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            )
            precomputed = (
                _template_probes(crop_gray),
                _face_histogram_features(crop_face),
            )
        else:
            precomputed = None
        for slug, templates in avatars_by_slug.items():
            profile = by_slug[slug]
            # Multiple templates for one slug (primary portrait, in-game
            # avatar, wiki variants) are supplementary evidence for the same
            # identity: take their highest score, never emit duplicate roles.
            feature_score = _avatar_feature_score(
                crop,
                profile,
                templates[0],
                variants_by_slug.get(slug, []),
                _precomputed=precomputed,
            )
            # The fused colour/structure score handles the in-game circular
            # crop (different zoom, background and corner badges).  The raw
            # signature is deliberately not mixed in: on an 80px crop it can
            # beat the fused score by chance and produce a confident wrong role.
            scores.append((feature_score, slug))
        scores.sort(reverse=True)
        top_candidates = [
            PlayerCandidate(
                slug=slug,
                name=by_slug[slug].name,
                score=round(float(score), 4),
            )
            for score, slug in scores[:4]
        ]
        best_score = scores[0][0] if scores else -1.0
        best_slug = scores[0][1] if scores else None
        second_score = scores[1][0] if len(scores) > 1 else -1.0
        ambiguous = margin > 0 and (best_score - second_score) < margin
        if best_slug is None or best_score < threshold or ambiguous:
            # Never expose a high score together with an unidentified slot:
            # downstream advice treats avatar_score as confidence in the role.
            warnings: List[str] = ["头像低置信，角色待确认"]
            players.append(
                PlayerSlot(
                    seat=seat,
                    avatar_score=0.0,
                    is_self=(seat == 1),
                    warnings=warnings,
                    top_candidates=top_candidates,
                )
            )
            continue
        profile = by_slug[best_slug]
        players.append(
            PlayerSlot(
                seat=seat,
                character_slug=profile.slug,
                character_name=profile.name,
                threat_level=profile.threat_level,
                archetype=profile.archetype,
                is_self=(seat == 1),
                avatar_score=round(best_score, 4),
                top_candidates=top_candidates,
            )
        )
    return players
