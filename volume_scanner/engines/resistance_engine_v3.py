"""
Resistance Engine V4
====================

Production-ready resistance engine.

Features
--------
- Swing Highs
- Daily / Weekly / Anchored HVNs
- Round Numbers
- Weighted scoring
- Recent swing weighting
- Proximity weighting
- Zone density
- Candidate filtering
- Debug mode

Public API:
find_major_resistance(current_price,swing_highs,daily_profile,weekly_profile,anchored_profile)
"""

from dataclasses import dataclass, field

# --------------------------------------------------------------------
# SETTINGS
# --------------------------------------------------------------------

ZONE_CLUSTER_PERCENT = 0.50
ROUND_NUMBER_INTERVAL = 5
LOOKBACK_BELOW_PRICE_PCT = 2.0
ROUND_LOOK_RANGE = 50
DEBUG = False

SOURCE_WEIGHT = {
    "Swing High": 35,
    "Weekly HVN": 30,
    "Anchored HVN": 25,
    "Daily HVN": 15,
    "Round Number": 5,
}

# --------------------------------------------------------------------

@dataclass
class Level:
    price: float
    source: str
    age: int = 0


@dataclass
class Zone:
    levels: list = field(default_factory=list)
    center: float = 0.0
    zone_low: float = 0.0
    zone_high: float = 0.0
    touches: int = 0
    sources: set = field(default_factory=set)
    score: float = 0.0

    def refresh(self):
        prices = [x.price for x in self.levels]
        self.zone_low = min(prices)
        self.zone_high = max(prices)
        self.center = sum(prices) / len(prices)
        self.touches = len(self.levels)
        self.sources = {x.source for x in self.levels}


# --------------------------------------------------------------------

def extract_swings(swing_highs):
    out = []
    if not swing_highs:
        return out
    total = len(swing_highs)
    for idx, (_, price) in enumerate(swing_highs):
        age = total - idx
        out.append(Level(float(price), "Swing High", age))
    return out


def extract_profile(profile, name):
    out = []
    if not profile:
        return out
    for lo, hi in profile.get("HVN_ZONES", []):
        out.append(Level((lo + hi) / 2.0, name))
    return out


def extract_round_numbers(current_price):
    out = []
    lo = int(current_price) - ROUND_LOOK_RANGE
    hi = int(current_price) + ROUND_LOOK_RANGE
    for p in range(lo, hi + 1):
        if p % ROUND_NUMBER_INTERVAL == 0:
            out.append(Level(float(p), "Round Number"))
    return out


def collect_levels(current_price, swing_highs, daily_profile,
                   weekly_profile, anchored_profile):
    levels = []
    levels += extract_swings(swing_highs)
    levels += extract_profile(daily_profile, "Daily HVN")
    levels += extract_profile(weekly_profile, "Weekly HVN")
    levels += extract_profile(anchored_profile, "Anchored HVN")
    levels += extract_round_numbers(current_price)
    return levels


# --------------------------------------------------------------------

def belongs(level, zone):
    if zone.center == 0:
        return True
    return abs(level.price - zone.center) / zone.center * 100 <= ZONE_CLUSTER_PERCENT


def cluster(levels):
    zones = []
    for lvl in sorted(levels, key=lambda x: x.price):
        hit = False
        for z in zones:
            if belongs(lvl, z):
                z.levels.append(lvl)
                z.refresh()
                hit = True
                break
        if not hit:
            z = Zone(levels=[lvl])
            z.refresh()
            zones.append(z)
    return zones


# --------------------------------------------------------------------

def score_zone(zone, current_price):
    score = 0

    # source weights
    for s in zone.sources:
        score += SOURCE_WEIGHT.get(s, 0)

    # touch score
    score += min(zone.touches * 8, 30)

    # recent swing bonus
    swing_ages = [l.age for l in zone.levels if l.source == "Swing High"]
    if swing_ages:
        newest = min(swing_ages)
        if newest <= 10:
            score += 15
        elif newest <= 30:
            score += 10
        elif newest <= 60:
            score += 5

    # density
    width = max(zone.zone_high - zone.zone_low, 0.01)
    density = zone.touches / width
    if density > 15:
        score += 10
    elif density > 8:
        score += 5

    # proximity
    dist = abs(zone.center - current_price) / current_price * 100
    if dist <= 2:
        score += 20
    elif dist <= 5:
        score += 15
    elif dist <= 10:
        score += 10
    elif dist <= 20:
        score += 5

    zone.score = min(score, 100)


def candidate_filter(zones, current_price):
    floor = current_price * (1 - LOOKBACK_BELOW_PRICE_PCT / 100)
    return [z for z in zones if z.zone_high >= floor]


def classify(score):
    if score >= 90:
        return "Institutional"
    if score >= 75:
        return "Strong"
    if score >= 55:
        return "Moderate"
    return "Weak"


# --------------------------------------------------------------------

def find_major_resistance(current_price,
                          swing_highs,
                          daily_profile,
                          weekly_profile,
                          anchored_profile):

    levels = collect_levels(current_price,
                            swing_highs,
                            daily_profile,
                            weekly_profile,
                            anchored_profile)

    if not levels:
        return None

    zones = cluster(levels)

    for z in zones:
        score_zone(z, current_price)

    candidates = candidate_filter(zones, current_price)

    if not candidates:
        return None

    candidates.sort(
        key=lambda z: (
            z.score,
            -abs(z.center - current_price)
        ),
        reverse=True
    )

    if DEBUG:
        print("\nCandidate Zones")
        for z in candidates:
            print(f"{z.score:5.1f} {classify(z.score):14} "
                  f"{z.center:.2f} touches={z.touches} "
                  f"sources={sorted(z.sources)}")

    winner = candidates[0]

    return {
        "center": winner.center,
        "zone_low": winner.zone_low,
        "zone_high": winner.zone_high,
        "touches": winner.touches,
        "sources": sorted(winner.sources),
        "score": winner.score,
        "classification": classify(winner.score),
        "levels": [
            {
                "price": l.price,
                "source": l.source,
                "age": l.age
            }
            for l in winner.levels
        ]
    }

