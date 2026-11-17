#!/usr/bin/env python3
"""Logo fetcher helper for scripts/fetch_logos.sh. Run as: python3 -I fetch_logos.py ROOT
Stdlib only. All network content is treated as untrusted data (never executed).
"""
import csv, hashlib, json, os, re, sys, time, tomllib, unicodedata, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone

ROOT = sys.argv[1]
UA = "brandmask-logo-fetch/0.1 (internal research; contact via project maintainer)"
CSV = f"{ROOT}/data/brands.csv"
OUT = f"{ROOT}/data/brands"
STATE_DIR = f"{ROOT}/data/fetch_state"
CACHE = f"{STATE_DIR}/cache"
STATE = f"{STATE_DIR}/fetch_state.json"
OVR = f"{OUT}/overrides.toml"
REPORT = f"{OUT}/fetch_report.tsv"
WD = "https://www.wikidata.org/w/api.php"
CM = "https://commons.wikimedia.org/w/api.php"
EN = "https://en.wikipedia.org/w/api.php"
MAXBYTES = 20_000_000
os.makedirs(CACHE, exist_ok=True)

def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)

_last = [0.0]
def throttle():
    d = 2.0 - (time.monotonic() - _last[0])
    if d > 0: time.sleep(d)
    _last[0] = time.monotonic()

def http(url, binary=False):
    for attempt in range(7):
        throttle()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read(MAXBYTES + 1)
                if len(data) > MAXBYTES: raise RuntimeError("too large")
                if binary: return data
                j = json.loads(data)
                if isinstance(j, dict) and j.get("error", {}).get("code") == "maxlag":
                    w = float(r.headers.get("Retry-After", 5)); log(f"maxlag, sleep {w}"); time.sleep(w); continue
                return j
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                w = float(e.headers.get("Retry-After", 0) or 0) or min(120, 2 ** (attempt + 1))
                log(f"HTTP {e.code}, retry in {w}s"); time.sleep(w); continue
            if e.code == 404 and binary: return None
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            w = min(120, 2 ** (attempt + 1)); log(f"net error {e}, retry in {w}s"); time.sleep(w)
    raise RuntimeError("giving up: " + url)

def api(base, **p):
    p.setdefault("format", "json"); p.setdefault("maxlag", "5")
    url = base + "?" + urllib.parse.urlencode(sorted(p.items()))
    key = f"{CACHE}/{hashlib.sha256(url.encode()).hexdigest()}.json"
    if os.path.exists(key):
        with open(key) as f: return json.load(f)
    j = http(url)
    with open(key + ".tmp", "w") as f: json.dump(j, f)
    os.replace(key + ".tmp", key)
    return j

def slugify(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ").replace("+", " plus ")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")

def q(s): return json.dumps(s, ensure_ascii=False)

# ------------------------------------------------------------------ CSV parsing
ENTRY = re.compile(r"^(.*?)\s*(?:\((.*)\))?\s*$")
# search-query hints: slug -> query (when the bare brand name finds namesakes)
QUERY_HINT = {
    "galaxy": "Samsung Galaxy", "pixel": "Google Pixel", "windows": "Microsoft Windows", "ram": "Ram Trucks",
    "jordan": "Jordan Brand", "sure": "Sure deodorant", "degree": "Degree deodorant", "xbox": "Xbox",
    "prime-video": "Amazon Prime Video", "converse": "Converse", "mini": "Mini car brand", "spectrum": "Spectrum Charter",
    "sky": "Sky Group", "nbc": "NBC", "abc": "American Broadcasting Company", "cnn": "CNN", "cbs": "CBS",
    "target": "Target Corporation", "apple": "Apple Inc.", "meta": "Meta Platforms", "visa": "Visa Inc.",
    "ford": "Ford Motor Company", "kia": "Kia Corporation", "chase": "Chase Bank", "citi": "Citigroup",
    "indeed": "Indeed", "mac": "MAC Cosmetics", "progressive": "Progressive Corporation", "discover": "Discover Financial",
    "rocket": "Rocket Companies", "recruit": "Recruit Holdings", "lilly": "Eli Lilly and Company", "intuit": "Intuit",
    "expedia": "Expedia Group", "charter": "Charter Communications", "flutter": "Flutter Entertainment",
    "wolt": "Wolt", "genesis": "Genesis Motor", "lowe-s": "Lowe's", "booking-com": "Booking.com",
}
POS = re.compile(r"company|brand|corporation|manufactur|retail|platform|service|bank|network|streaming|subsidiary|"
                 r"holding|conglomerate|multinational|operating system|smartphone|cosmetic|beverage|beer|car|vehicle|"
                 r"automobile|software|website|marketplace|channel|studio|label|product|drug|medication|medicine|"
                 r"drink|food|confection|fashion|apparel|logistics|e-commerce|payment|insurance|telecom|application|"
                 r"app\b|game|publisher|chain|supermarket|hotel|resort|airline|investment|financial|pharmaceutical|"
                 r"toothpaste|detergent|deodorant|whisk|vodka|cognac|spirit|distill|tobacco|soft drink|tissue|diaper|"
                 r"mark|trademark|line of|series of|division|lender|mortgage|sportswear|footwear|processor|graphics", re.I)
NEG = re.compile(r"disambiguation|film|album|song|single|surname|given name|human|politician|actor|singer|village|"
                 r"municipality|commune|river|mountain|novel|television series|tv series|episode|fictional|"
                 r"species|genus|painter|footballer|album by|band|musician|mytholog|asteroid|ship|district|"
                 r"unincorporated|census|county|township|video game character|Wikimedia", re.I)

def parse_brands():
    rows = list(csv.DictReader(open(CSV, newline="", encoding="utf-8")))
    entries, seen = [], {}
    for r in rows:
        parts = [p.strip() for p in r["brands"].split(" | ")]
        for i, p in enumerate(parts):
            m = ENTRY.match(p); name = m.group(1).strip(); reason = m.group(2) or ""
            names = [name]
            lowname = name
            if "/" in name and " / " not in name and "Pictures" not in name:   # Rexona/Degree/Sure
                names = [n.strip() for n in name.split("/")]
            elif " / " in name:   # Merck / MSD ; Sony Pictures / Columbia
                names = [n.strip() for n in name.split(" / ")]
            variant_of = None
            if name == "Heineken 0.0": variant_of = ("heineken", "zero")
            if name == "Three Stripes": variant_of = None
            slug = slugify(names[0])
            if names[0] == "Sony Pictures": names = ["Sony Pictures", "Columbia Pictures"]
            e = dict(rank=int(r["rank"]), company=r["company"], brand=names[0], names=names, reason=reason,
                     is_corporate=(i == 0), slug=slug, variant_of=variant_of, raw=p)
            if variant_of:
                e["slug"] = variant_of[0]; e["names"] = [name]; e["only_variant"] = variant_of[1]
            if (e["slug"] in seen) and not variant_of:
                e["dup_of"] = e["slug"]; seen[e["slug"]]["companies"].append(r["company"])
            elif not variant_of:
                seen[e["slug"]] = e; e["companies"] = [r["company"]]
            entries.append(e)
    return entries

# ------------------------------------------------------------------ wikidata
def wd_search(term, limit=7):
    j = api(WD, action="wbsearchentities", search=term, language="en", uselang="en", type="item", limit=limit)
    return [x["id"] for x in j.get("search", [])]

def wd_entities(ids):
    ids = list(dict.fromkeys(ids)); out = {}
    for i in range(0, len(ids), 40):
        j = api(WD, action="wbgetentities", ids="|".join(ids[i:i+40]), props="claims|labels|descriptions|sitelinks",
                languages="en", sitefilter="enwiki")
        out.update(j.get("entities", {}))
    return out

def claim_files(ent, prop):
    """Return list of dicts (file, rank, end, start) for non-deprecated statements."""
    res = []
    for c in ent.get("claims", {}).get(prop, []):
        if c.get("rank") == "deprecated": continue
        ms = c.get("mainsnak", {})
        if ms.get("snaktype") != "value": continue
        v = ms["datavalue"]["value"]
        qu = c.get("qualifiers", {})
        def yr(pp):
            try: return int(qu[pp][0]["datavalue"]["value"]["time"][1:5])
            except Exception: return None
        res.append(dict(file=v, rank=c.get("rank"), end=yr("P582"), start=yr("P580"), has_end="P582" in qu))
    return res

def score(ent, name, company, hint_tokens):
    lab = ent.get("labels", {}).get("en", {}).get("value", "")
    desc = ent.get("descriptions", {}).get("en", {}).get("value", "")
    s = 0.0
    nl, ll = name.casefold(), lab.casefold()
    if ll == nl: s += 3
    elif ll.startswith(nl) or nl.startswith(ll) or nl in ll: s += 1
    if claim_files(ent, "P154"): s += 3
    elif claim_files(ent, "P8972"): s += 1.5
    if POS.search(desc): s += 2
    if NEG.search(desc): s -= 6
    if "enwiki" in ent.get("sitelinks", {}): s += 1
    dl = (desc + " " + lab).casefold()
    if any(t in dl for t in hint_tokens): s += 1.5
    return s

def tokens(company):
    t = [w.casefold() for w in re.split(r"[^A-Za-z0-9é']+", company) if len(w) > 3 and w.casefold() not in
         ("group", "holdings", "company", "corporation", "motor", "motors", "companies", "international", "inc", "technology", "entertainment", "communications")]
    return t

def resolve(name, slug, company, ovr):
    """Return (best_qid, entity, flag, entities) ."""
    if ovr.get("qid"):
        ents = wd_entities([ovr["qid"]]); return ovr["qid"], ents.get(ovr["qid"]), "", ents
    term = ovr.get("query") or QUERY_HINT.get(slug) or name
    ids = wd_search(term)
    if term != name and not ids: ids = wd_search(name)
    if not ids: return None, None, "no-wikidata-hit", {}
    ents = wd_entities(ids)
    toks = tokens(company)
    scored = sorted(((score(ents[i], name, company, toks), n, i) for n, i in enumerate(ids) if i in ents), key=lambda t: (-t[0], t[1]))
    best = scored[0]
    flag = ""
    if len(scored) > 1 and best[0] - scored[1][0] < 1.5 and best[0] < 9.5:
        flag = "close-runner-up:" + scored[1][2]
    if best[0] < 4: flag = (flag + " low-score").strip()
    return best[2], ents[best[2]], flag, ents

# ------------------------------------------------------------------ files
VAR_WORD = re.compile(r"wordmark|logotype|word mark|\btext\b|lettering|schriftzug", re.I)
VAR_ICON = re.compile(r"\bicon\b|symbol|emblem|logomark|monogram|\bmark\b|badge|\bsign\b", re.I)
YEARISH = re.compile(r"(19|20)\d\d|\bold\b|former|history|before|until|vector|template|\bfor\b|\bnot\b|2nd|alt\b|inverted|white|black|negative|mono", re.I)

def norm_title(t):
    t = t.replace("_", " ").strip()
    if not t.lower().startswith("file:"): t = "File:" + t
    return "File:" + t[5:6].upper() + t[6:]

def imageinfo(base, titles):
    out = {}
    titles = [norm_title(t) for t in titles]
    for i in range(0, len(titles), 20):
        chunk = titles[i:i+20]
        j = api(base, action="query", titles="|".join(chunk), prop="imageinfo", iiprop="url|extmetadata|sha1|size|mime",
                iiextmetadatafilter="LicenseShortName|Artist|UsageTerms|Copyrighted|NonFree|Restrictions")
        qq = j.get("query", {})
        nmap = {n["from"]: n["to"] for n in qq.get("normalized", [])}
        bytitle = {p["title"]: p for p in qq.get("pages", {}).values()}
        for t in chunk:
            p = bytitle.get(nmap.get(t, t))
            if p and p.get("imageinfo"):
                ii = p["imageinfo"][0]; md = ii.get("extmetadata", {})
                g = lambda k: re.sub(r"<[^>]+>", "", md.get(k, {}).get("value", "") or "").strip()
                out[t] = dict(url=ii["url"].split("?")[0], base=base, page=ii["descriptionurl"], mime=ii.get("mime", ""), repo=p.get("imagerepository", ""),
                              licence=g("LicenseShortName") or g("UsageTerms"), author=g("Artist"),
                              nonfree=g("NonFree").lower() == "true", copyrighted=g("Copyrighted"))
    return out

def enwiki_infobox_file(title):
    j = api(EN, action="parse", page=title, prop="wikitext", section="0", redirects="1")
    wt = j.get("parse", {}).get("wikitext", {}).get("*", "")
    m = re.search(r"\|\s*(?:logo|logo_image|image_name)\s*=\s*(?:\[\[)?(?:(?:File|Image):)?\s*([^|\]\n{}<]+?\.(?:svg|png|jpe?g|gif|webp))", wt, re.I)
    return m.group(1).strip() if m else None

def commons_category_alts(cat, name):
    j = api(CM, action="query", list="categorymembers", cmtitle="Category:" + cat, cmnamespace="6", cmlimit="200")
    first = re.sub(r"[^a-z0-9]", "", name.casefold().split()[0])
    alts = {"icon": None, "wordmark": None}
    for m in j.get("query", {}).get("categorymembers", []):
        t = m["title"]
        if not t.lower().endswith(".svg") or YEARISH.search(t): continue
        if first not in re.sub(r"[^a-z0-9]", "", t.casefold()): continue
        if VAR_WORD.search(t) and not alts["wordmark"]: alts["wordmark"] = t
        elif VAR_ICON.search(t) and not alts["icon"]: alts["icon"] = t
    return alts

def pick_primary(cands):
    """cands: claim_files list. Prefer preferred rank, current (no end), svg, latest start."""
    if not cands: return None, []
    def key(c):
        f = c["file"].lower()
        return (c["rank"] == "preferred", not c["has_end"], f.endswith(".svg"), c["start"] or 0)
    s = sorted(cands, key=key, reverse=True)
    cur = [c for c in s if not c["has_end"]]
    return s[0], cur[1:]

def sha256(b): return hashlib.sha256(b).hexdigest()
def sha256_file(p):
    with open(p, "rb") as f: return sha256(f.read())

def sniff(data, ext):
    h = data[:2048].lstrip()
    if ext == "svg": return b"<svg" in data[:100000].lower() or h.startswith(b"<?xml")
    if ext == "png": return data[:8] == b"\x89PNG\r\n\x1a\n"
    if ext in ("jpg", "jpeg"): return data[:3] == b"\xff\xd8\xff"
    return True

def classify_licence(info, repo_hint):
    lic = (info.get("licence") or "").strip()
    nonfree = info.get("nonfree") or (info.get("repo") == "local" and info.get("base") == EN) or re.search(r"fair use|non-?free|copyrighted|all rights", lic, re.I)
    return lic or "unknown", bool(nonfree)

def write_variant(entry, vname, kind, fname, info, source, qid, notes, display):
    d = f"{OUT}/{entry['slug']}/{vname}"
    os.makedirs(d, exist_ok=True)
    url = info["url"]
    ext = urllib.parse.urlparse(url).path.rsplit(".", 1)[-1].lower()
    data = http(url, binary=True)
    if not data or not sniff(data, ext): raise RuntimeError(f"bad content for {url}")
    if ext == "jpe": ext = "jpg"
    if ext not in ("svg", "png", "jpg", "jpeg", "gif", "webp"):
        raise RuntimeError(f"unsupported logo format .{ext} for {url}")   # brandmask build-library reads these as-is
    for old in ("ref.svg", "ref.png", "ref.jpg", "ref.jpeg", "ref.gif", "ref.webp"):
        if os.path.exists(f"{d}/{old}") and old != f"ref.{ext}": os.remove(f"{d}/{old}")
    with open(f"{d}/ref.{ext}", "wb") as f: f.write(data)
    lic, nonfree = classify_licence(info, source)
    meta = [
        f"brand = {q(entry['slug'])}", f"variant = {q(vname)}", f"kind = {q(kind)}", f"display_name = {q(display)}",
        f"company = {q(entry['company'])}", f"companies = {json.dumps(entry.get('companies', [entry['company']]), ensure_ascii=False)}",
        f"rank = {entry['rank']}", f"is_corporate = {str(entry['is_corporate']).lower()}",
        f"source_url = {q(url)}", f"file_page_url = {q(info['page'])}", f"wikidata_id = {q(qid or '')}",
        f"source = {q(source)}", f"licence = {q(lic)}", f"non_free = {str(nonfree).lower()}", f"author = {q(info.get('author',''))}",
        f"retrieved = {q(datetime.now(timezone.utc).strftime('%Y-%m-%d'))}",
        f"fetched_at = {q(datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))}",
        f"sha256 = {q(sha256(data))}", f"ref_file = {q('ref.' + ext)}", f"notes = {q(notes)}",
    ]
    with open(f"{d}/meta.toml", "w") as f: f.write("\n".join(meta) + "\n")
    return dict(variant=vname, file=fname, source=source, licence=lic, nonfree=nonfree, page=info["page"])

def variant_complete(slug, vname):
    d = f"{OUT}/{slug}/{vname}"
    try:
        m = tomllib.load(open(f"{d}/meta.toml", "rb"))
        return sha256_file(f"{d}/{m['ref_file']}") == m["sha256"]
    except Exception:
        return False

# ------------------------------------------------------------------ main per-brand
def process(entry, ovr_all):
    slug = entry["slug"]; ovr = ovr_all.get(slug, {})
    res = dict(status="missing", qid="", source="", file="", licence="", variants=[], note="")
    if ovr.get("skip"):
        res["note"] = "skipped by override: " + str(ovr.get("reason", "")); return res
    names = entry["names"]
    vitems = []   # (vname, kind, file, info, source, qid, notes, display)
    notes_all = []
    primary_qid = None
    for ni, name in enumerate(names):
        first = ni == 0 and not entry.get("only_variant")
        vname = entry.get("only_variant") or ("primary" if ni == 0 else slugify(name))
        kind = "primary" if vname == "primary" else "other"
        o = ovr if ni == 0 else ovr.get("names", {}).get(name, {})
        qid, ent, flag, ents = resolve(name, slugify(name), entry["company"], o)
        if ni == 0: primary_qid = qid; res["qid"] = qid or ""
        if flag: notes_all.append(f"{name}: {flag}")
        files = []   # (vname, kind, file, source)
        enwiki_title = (ent or {}).get("sitelinks", {}).get("enwiki", {}).get("title")
        pfile = o.get("file")
        if pfile: files.append((vname, kind, pfile, "override"))
        elif ent:
            p, others = pick_primary(claim_files(ent, "P154"))
            if p: files.append((vname, kind, p["file"], "wikidata-P154"))
            if first or vname == "primary":
                oth_svg = [c for c in others if c["file"].lower().endswith(".svg")]
                for c in others:
                    f = c["file"]
                    if VAR_WORD.search(f) and not any(x[1] == "wordmark" for x in files): files.append(("wordmark", "wordmark", f, "wikidata-P154"))
                    elif VAR_ICON.search(f) and not any(x[1] == "icon" for x in files): files.append(("icon", "icon", f, "wikidata-P154"))
                small = claim_files(ent, "P8972")
                if small and not any(x[1] == "icon" for x in files):
                    sp = sorted(small, key=lambda c: (c["rank"] == "preferred", not c["has_end"], c["start"] or 0), reverse=True)[0]
                    files.append(("icon", "icon", sp["file"], "wikidata-P8972"))
                for k in ("icon", "wordmark"):
                    if o.get(k + "_file"):
                        files = [x for x in files if x[1] != k]; files.append((k, k, o[k + "_file"], "override"))
                if ent and not o.get("no_category"):
                    cats = [c["mainsnak"]["datavalue"]["value"] for c in ent.get("claims", {}).get("P373", []) if c["mainsnak"].get("snaktype") == "value"]
                    if cats and not (any(x[1] == "icon" for x in files) and any(x[1] == "wordmark" for x in files)):
                        alts = commons_category_alts(cats[0], name)
                        for k in ("icon", "wordmark"):
                            if alts[k] and not any(x[1] == k for x in files): files.append((k, k, alts[k], "commons-category"))
                for i, f in enumerate(o.get("alt_files", [])): files.append((f"alt{i or ''}", "other", f, "override"))
        got = False
        if files:
            infos = imageinfo(CM, [f[2] for f in files])
            for vn, kd, fn, src in files:
                info = infos.get(norm_title(fn))
                if not info and vn == vname:   # maybe an enwiki-local file
                    info = imageinfo(EN, [fn]).get(norm_title(fn)); src = src + "+enwiki-file" if info else src
                if info:
                    vitems.append((vn, kd, fn, info, src, qid, "", name)); got = vn == vname or got
                elif vn == vname: notes_all.append(f"{name}: file {fn} not found on commons/enwiki")
        if not any(v[0] == vname for v in vitems) and enwiki_title and not o.get("no_enwiki"):
            fn = enwiki_infobox_file(enwiki_title)
            if fn:
                info = imageinfo(EN, [fn]).get(norm_title(fn))
                if info:
                    vitems.append((vname, kind, fn, info, "enwiki-infobox", qid, "enwiki infobox fallback", name)); got = True
        if not any(v[0] == vname for v in vitems): notes_all.append(f"{name}: no logo found")
    # write
    wrote = []
    for vn, kd, fn, info, src, qid, notes, disp in vitems:
        extra = "; ".join(notes_all) if vn in ("primary", entry.get("only_variant")) else ""
        n = "; ".join(x for x in (notes, extra) if x)
        if not variant_complete(slug, vn) or ovr_all.get("__changed__", {}).get(slug):
            w = write_variant(entry, vn, kd, fn, info, src, qid, n, disp)
        else:
            m = tomllib.load(open(f"{OUT}/{slug}/{vn}/meta.toml", "rb"))
            w = dict(variant=vn, file=fn, source=m["source"], licence=m["licence"], nonfree=m["non_free"], page=m["file_page_url"])
        wrote.append(w)
    res["variants"] = wrote
    pv = next((w for w in wrote if w["variant"] == (entry.get("only_variant") or "primary")), None)
    if pv:
        res.update(file=pv["file"], source=pv["source"], licence=pv["licence"])
        res["status"] = "non-free" if pv["nonfree"] else "ok"
        if any("close-runner-up" in n or "low-score" in n for n in notes_all if n.startswith(entry["names"][0])): res["status"] = "ambiguous" if res["status"] == "ok" else res["status"]
    res["note"] = "; ".join(notes_all)
    return res

def main():
    entries = parse_brands()
    ovr_all = {}
    if os.path.exists(OVR):
        raw = open(OVR, "rb").read(); ovr_all = tomllib.loads(raw.decode())
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"done": {}, "ovr_hash": {}}
    changed = {}
    for slug, o in ovr_all.items():
        h = sha256(json.dumps(o, sort_keys=True).encode())
        if state["ovr_hash"].get(slug) != h: changed[slug] = True
    ovr_all["__changed__"] = changed
    results = {}
    for n, e in enumerate(entries, 1):
        key = f"{e['rank']}|{e['raw']}"
        if e.get("dup_of"):
            log(f"[{n}/{len(entries)}] {e['raw']}: duplicate of {e['slug']}"); results[key] = dict(status="duplicate", qid="", source="", file="", licence="", variants=[], note=f"same brand as {e['slug']} (single fetch)")
            continue
        cached = state["done"].get(key)
        if cached and not changed.get(e["slug"]) and all(variant_complete(e["slug"], v["variant"]) for v in cached["variants"]) and cached["status"] != "error":
            log(f"[{n}/{len(entries)}] {e['brand']}: already done ({cached['status']})"); results[key] = cached; continue
        try:
            r = process(e, ovr_all)
        except Exception as ex:
            r = dict(status="missing", qid="", source="", file="", licence="", variants=[], note=f"error: {ex}")
            log(f"ERROR {e['brand']}: {ex}")
        log(f"[{n}/{len(entries)}] {e['brand']} -> {r['status']} {r['file']} ({r['source']}) variants={[v['variant'] for v in r['variants']]} {r['note']}")
        results[key] = r
        if not r["note"].startswith("error:"):
            state["done"][key] = r
            if e["slug"] in ovr_all: state["ovr_hash"][e["slug"]] = sha256(json.dumps(ovr_all[e["slug"]], sort_keys=True).encode())
        tmp = STATE + ".tmp"; json.dump(state, open(tmp, "w")); os.replace(tmp, STATE)
    with open(REPORT, "w") as f:
        f.write("rank\tcompany\tbrand\tslug\tstatus\twikidata\tsource\tfile\tlicence\tvariants\tnote\n")
        for e in entries:
            r = results.get(f"{e['rank']}|{e['raw']}")
            if not r: continue
            f.write("\t".join([str(e["rank"]), e["company"], e["raw"].split(" (")[0], e["slug"], r["status"], r["qid"], r["source"], r["file"],
                               r["licence"], ",".join(v["variant"] for v in r["variants"]), r["note"]]).replace("\n", " ") + "\n")
    from collections import Counter
    c = Counter(r["status"] for r in results.values())
    log("SUMMARY", dict(c), "total", len(results))

main()
