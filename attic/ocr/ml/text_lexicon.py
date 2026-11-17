"""Wordmark lexicon for the text branch (ml/train_text.py).

Per library logo: the text lines it shows, as (token, box) with box = (x0, y0, x1, y1) in
fractions of the logo image (hand-measured from data/library_bench contact sheets; boxes are
approximate and only used for training targets and recogniser crops). Tokens are normalised:
lower case, only a-z 0-9 and '&'.

Keys are "brand" (applies to the brand's primary* variants) or "brand/variant" (variant
without its colour suffix: primary, icon, wordmark). A value of IGNORE means the logo shows
text that we do not train on (script, stacked, non-Latin, tiny): the detector neither learns
it as text nor as background. Logos not listed are non-text (negatives for the detector).
"""

IGNORE = "ignore"
WHOLE = (0.0, 0.0, 1.0, 1.0)

LOGO_LINES = {
    "ab-inbev": [("abinbev", (0.2, 0.0, 1.0, 1.0))],
    "abc": [("abc", (0.1, 0.28, 0.9, 0.72))],
    "agoda": [("agoda", (0.0, 0.0, 1.0, 0.58))],
    "alibaba": [("alibaba", WHOLE)],
    "alibaba-cloud": [("alibabacloud", (0.17, 0.0, 1.0, 1.0))],
    "aliexpress": [("aliexpress", WHOLE)],
    "amazon": [("amazon", (0.0, 0.0, 1.0, 0.62))],
    "american-express": IGNORE,
    "at-and-t": [("at&t", (0.47, 0.12, 1.0, 0.88))],
    "aws": [("aws", (0.0, 0.0, 1.0, 0.6))],
    "bmw": [("bmw", (0.0, 0.0, 0.73, 0.48)), ("group", (0.0, 0.52, 1.0, 1.0))],
    "booking-com": [("bookingcom", WHOLE)],
    "booking-holdings": IGNORE,
    "budweiser": IGNORE,
    "cadillac/wordmark": [("cadillac", WHOLE)],
    "capital-one": [("capitalone", (0.0, 0.1, 1.0, 1.0))],
    "charter": [("charter", (0.0, 0.0, 1.0, 0.68)), ("communications", (0.02, 0.74, 0.95, 1.0))],
    "chase": [("chase", (0.0, 0.1, 0.75, 0.9))],
    "chevrolet": [("chevrolet", (0.0, 0.66, 1.0, 1.0))],
    "clinique": [("clinique", (0.0, 0.0, 1.0, 1.0))],
    "coca-cola": IGNORE,
    "colgate": [("colgate", (0.05, 0.05, 0.95, 0.95))],
    "colgate-palmolive": [("colgatepalmolive", (0.21, 0.0, 1.0, 1.0))],
    "comcast": [("comcast", (0.0, 0.58, 1.0, 1.0))],
    "converse": [("converse", (0.0, 0.7, 1.0, 1.0))],
    "diageo": [("diageo", WHOLE)],
    "dior": [("dior", WHOLE)],
    "discover": [("discover", WHOLE)],
    "disney": IGNORE,
    "disney-plus": IGNORE,
    "espn": [("espn", WHOLE)],
    "estee-lauder": [("estee", (0.0, 0.0, 0.66, 0.37)), ("lauder", (0.0, 0.39, 0.98, 0.73)), ("companies", (0.0, 0.78, 1.0, 1.0))],
    "expedia": [("expediagroup", (0.0, 0.76, 1.0, 1.0))],
    "fanduel": [("fanduel", (0.22, 0.0, 1.0, 1.0))],
    "fios": [("verizon", WHOLE)],
    "flutter": [("flutter", (0.0, 0.0, 1.0, 0.6)), ("entertainmentplc", (0.0, 0.66, 1.0, 1.0))],
    "ford": IGNORE,
    "galaxy": [("samsung", (0.0, 0.0, 0.5, 0.36)), ("galaxy", (0.0, 0.44, 0.72, 1.0))],
    "garnier": [("garnier", WHOLE)],
    "general-motors": [("generalmotors", (0.33, 0.2, 1.0, 0.8))],
    "gillette": [("gillette", WHOLE)],
    "gmc": [("gmc", WHOLE)],
    "google": [("google", WHOLE)],
    "google/icon": IGNORE,
    "haleon": [("haleon", WHOLE)],
    "heineken": [("heineken", (0.12, 0.0, 1.0, 1.0))],
    "hellmann-s": [("hellmanns", (0.0, 0.0, 1.0, 0.46))],
    "henkel": [("henkel", (0.12, 0.25, 0.88, 0.75))],
    "henkel/icon": [("henkel", (0.12, 0.25, 0.88, 0.75))],
    "hotels-com": [("hotelscom", (0.17, 0.0, 1.0, 1.0))],
    "j-p-morgan": [("jpmorganchase", WHOLE)],
    "jd-com": [("jdcom", (0.0, 0.72, 1.0, 1.0))],
    "jd-logistics": IGNORE,
    "jeep": [("jeep", WHOLE)],
    "johnnie-walker": [("johnniewalker", WHOLE)],
    "jpmorgan-chase": [("jpmorganchase", WHOLE)],
    "kayak": [("kayak", WHOLE)],
    "kfc": [("kfc", WHOLE)],
    "kitkat": IGNORE,
    "l-oreal": [("loreal", WHOLE)],
    "lay-s": IGNORE,
    "lexus": [("lexus", (0.25, 0.15, 1.0, 0.85))],
    "lilly": IGNORE,
    "lincoln": [("lincoln", (0.27, 0.05, 1.0, 0.55))],
    "loctite": [("loctite", WHOLE)],
    "louis-vuitton": [("louisvuitton", WHOLE)],
    "louis-vuitton/wordmark": [("louisvuitton", (0.0, 0.84, 1.0, 1.0))],
    "lvmh": [("lvmh", WHOLE)],
    "mac": [("mac", WHOLE)],
    "maybelline-new-york": [("maybelline", (0.0, 0.0, 1.0, 0.6)), ("newyork", (0.5, 0.58, 1.0, 1.0))],
    "mccafe": IGNORE,
    "mcdonald-s": IGNORE,
    "nbc": [("nbc", (0.0, 0.6, 1.0, 1.0))],
    "nescafe": [("nescafe", WHOLE)],
    "nespresso": [("nespresso", (0.0, 0.62, 1.0, 1.0))],
    "nestle": [("nestle", WHOLE)],
    "netflix": [("netflix", WHOLE)],
    "netflix/icon": IGNORE,
    "p-and-g": IGNORE,
    "paddy-power": [("paddypowerplc", WHOLE)],
    "palmolive": [("palmolive", (0.05, 0.1, 0.95, 0.9))],
    "pampers": [("pampers", (0.0, 0.4, 1.0, 1.0))],
    "pepsi": [("pepsi", (0.02, 0.36, 0.98, 0.64))],
    "pepsi/wordmark": IGNORE,
    "pepsico": [("pepsico", WHOLE)],
    "persil": [("persil", WHOLE)],
    "peugeot/wordmark": [("peugeot", WHOLE)],
    "pfizer": [("pfizer", (0.38, 0.12, 1.0, 0.88))],
    "pinduoduo": [("pinduoduo", (0.33, 0.0, 1.0, 1.0))],
    "pixel": [("pixel", WHOLE)],
    "pizza-hut": IGNORE,
    "playstation": [("playstation", WHOLE)],
    "porsche/wordmark": [("porsche", WHOLE)],
    "powerade": [("power", (0.0, 0.0, 1.0, 0.5)), ("ade", (0.4, 0.5, 1.0, 1.0))],
    "prime-video": [("primevideo", (0.0, 0.0, 1.0, 0.55))],
    "progressive": [("progressive", WHOLE)],
    "ram": [("ram", WHOLE)],
    "rexona": [("rexona", (0.0, 0.68, 1.0, 1.0))],
    "riot-games": [("riot", (0.0, 0.0, 0.62, 0.47)), ("games", (0.0, 0.52, 1.0, 1.0))],
    "sam-s-club": [("samsclub", WHOLE)],
    "samsung": [("samsung", WHOLE)],
    "schwarzkopf": [("henkel", (0.12, 0.25, 0.88, 0.75))],
    "sky": [("sky", WHOLE)],
    "sky-bet": [("skybet", WHOLE)],
    "sony": [("sony", WHOLE)],
    "sony-pictures": IGNORE,
    "spectrum": [("spectrum", WHOLE)],
    "sprite": IGNORE,
    "stellantis": [("stellantis", WHOLE)],
    "taco-bell": IGNORE,
    "tag-heuer": IGNORE,
    "taobao": [("taobaocom", (0.05, 0.62, 1.0, 1.0))],
    "temu": [("temu", WHOLE)],
    "tencent": [("tencent", (0.0, 0.0, 0.62, 1.0))],
    "tencent-video": IGNORE,
    "tide": IGNORE,
    "toyota": [("toyota", (0.29, 0.0, 1.0, 1.0))],
    "unilever": IGNORE,
    "verizon": [("verizon", WHOLE)],
    "vrbo": [("vrbo", WHOLE)],
    "walmart": [("walmart", (0.0, 0.0, 0.72, 1.0))],
    "wechat": [("wechat", (0.36, 0.0, 1.0, 1.0))],
    "xfinity": [("comcast", (0.0, 0.58, 1.0, 1.0))],
    "youtube": [("youtube", (0.34, 0.0, 1.0, 1.0))],
    "yum": IGNORE,
}

COLOUR_SUFFIXES = ("-white", "-mono", "-inverted", "-black")


def variant_base(variant):
    for s in COLOUR_SUFFIXES:
        if variant.endswith(s):
            return variant[: -len(s)]
    return variant


def logo_lines(brand, variant):
    """Text lines of a library logo: list of (token, box), IGNORE, or [] for non-text."""
    base = variant_base(variant)
    key = f"{brand}/{base}"
    if key in LOGO_LINES:
        return LOGO_LINES[key]
    if base == "primary" and brand in LOGO_LINES:
        return LOGO_LINES[brand]
    return []


# Line tokens too generic to name a brand on their own (still trained as text).
GENERIC = {"group", "companies", "communications", "newyork", "power", "ade", "entertainmentplc", "games", "estee", "lauder", "samsung"}


def lexicon():
    """brand -> sorted tokens it can be read as (each non-generic line, and all lines
    concatenated)."""
    out = {}
    for key, lines in LOGO_LINES.items():
        if lines == IGNORE:
            continue
        brand = key.split("/")[0]
        toks = out.setdefault(brand, set())
        for t, _ in lines:
            if t not in GENERIC or len(lines) == 1:
                toks.add(t)
        if len(lines) > 1:
            toks.add("".join(t for t, _ in lines))
    return {b: sorted(t) for b, t in sorted(out.items())}


def wordmark_variants():
    """[(brand, variant base)] of library logos that show trained text lines."""
    out = []
    for key, lines in sorted(LOGO_LINES.items()):
        if lines == IGNORE or not lines:
            continue
        brand, _, base = key.partition("/")
        out.append((brand, base or "primary"))
    return out


if __name__ == "__main__":
    # python3 ml/text_lexicon.py > data/models/text_lexicon.json (read by crates/detect/src/text.rs)
    import json

    lines = {f"{b}/{v}": logo_lines(b, v) for b, v in wordmark_variants()}
    print(json.dumps({"kind": "brandmask-text-lexicon", "lexicon": lexicon(), "wordmarks": wordmark_variants(), "lines": lines}, indent=1))
