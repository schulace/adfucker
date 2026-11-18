"""Tables for reports/stage2_distill.md from eval_classifier.py result JSONs (with test groups) and
the data stats JSON of ml/cls_data_stats.py. Read-only, stdlib only.

Usage: python3 ml/cls_distill_report.py SECTION --results DIR [--stats F.json] [--spend ml/brand_spend.tsv]
           --models NAME[=LABEL] ...   (SECTION first: --models takes the rest)
SECTION: data | coverage | main | old | cliff | breakdown | reject | spend | perbrand | confusion | cost | training
The first model in --models is the "main" one for single-model sections (breakdown, perbrand,
confusion use every model listed when that makes sense).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cls_report import SIZES, pct, table  # noqa: E402


def spend_table(path):
    spend = {}
    for line in open(path).read().splitlines()[1:]:
        b, _, s, _ = line.split("\t")
        spend[b] = float(s)
    return spend


def op_size(r):
    return "48"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--stats", default="")
    ap.add_argument("--spend", default="ml/brand_spend.tsv")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--size", default="48")
    ap.add_argument("section")
    a = ap.parse_args()
    spend = spend_table(a.spend)
    brands = sorted(spend)
    names, labels = [], {}
    for m in a.models:
        n, _, lab = m.partition("=")
        names.append(n)
        labels[n] = lab or n
    R = {n: json.load(open(Path(a.results) / f"{n}.json")) for n in names}
    S = a.size
    sec = a.section
    G = lambda r, g, mode, tau="tau0": r["groups"][g]["modes"][mode][tau]

    if sec == "data":
        st = json.load(open(a.stats))
        rows = []
        for s, x in st["sets"].items():
            k = x["kinds"]
            rows.append([s, x["clips"], x["crops"], k[0], k[1], k[2], k[3], x["variants"], x["brands"]])
        print(table(["set", "clips", "crops", "brand", "unknown", "footage", "look-alike", "variants", "brands"], rows))
        rows = []
        for p, x in st["packs"].items():
            k = x["kinds"]
            rows.append([p, x["crops"], x["synth"], x["rendered"], k[0], k[1], k[2], k[3], x["variants_synth"], x["variants_all"]])
        print()
        print(table(["pack", "crops", "synth crops", "rendered views", "brand", "unknown", "footage", "look-alike",
                     "variants in synth clips", "variants (all)"], rows))
    elif sec == "coverage":
        st = json.load(open(a.stats))
        t = st["test"]
        per = sorted(t["per_brand"], key=lambda p: (p["crops"], p["brand"]))
        c = sorted(p["crops"] for p in per)
        i = sorted(p["instances"] for p in per)
        g = sorted(p["crops_ge80"] for p in per)
        med = lambda v: v[len(v) // 2]
        print(table(["", "clean crops", "instances", "clean crops >= 80 px"],
                    [["total", t["pos_clean"], t["instances"], t["pos_clean_ge80"]],
                     ["brands covered (of 133)", sum(x > 0 for x in c), sum(x > 0 for x in i), sum(x > 0 for x in g)],
                     ["min per brand", c[0], i[0], g[0]], ["median per brand", med(c), med(i), med(g)],
                     ["max per brand", c[-1], i[-1], g[-1]]]))
        print(f"\nOther test crops: {t['look_heldout']} look-alikes (held-out fonts), {t['footage']} footage crops, "
              f"{t['unknown_clean']} unknown-branding (clean); jittered / partial brand crops {t['jit'][1]} / {t['jit'][2]}; "
              f"visible-size bins {t['vis_bins']}; surfaces flat/cylinder/cloth {t['surface']}.\n")
        print("Least-covered 20 brands:\n")
        print(table(["brand", "clean crops", "instances", "crops >= 80 px", "variants"],
                    [[p["brand"], p["crops"], p["instances"], p["crops_ge80"], p["variants"]] for p in per[:20]]))
    elif sec in ("main", "old"):
        g = "new" if sec == "main" else "old"
        rows = []
        for n in names:
            r = R[n]
            sizes = [S] if r["input"] == 48 else ["128", S]
            for s in sizes:
                for mode in ("proto", "refs"):
                    m = G(r, g, mode)[s]
                    c = m["all/clean"]
                    k = m["reject"]["ge80"]["keep97"]
                    rows.append([labels[n], mode, s, pct(c["brand1"]), pct(c["brand1_ge80"]), pct(c["brand5"]),
                                 pct(c["design1"]), pct(c["variant1"]), pct(c["variant5"]), pct(c["brand1_spend"]),
                                 pct(k["far_look"]), pct(k["far_foot"]), pct(k["unk_as_brand"]), pct(k["brand1_kept"]),
                                 f"{m['reject']['ge80']['auroc_brand_vs_not']:.3f}"])
        print(table(["model", "prototypes", "crop px", "brand@1", "brand@1 >=80", "brand@5", "design@1", "variant@1",
                     "variant@5", "spend-wtd brand@1", "look-alike FA @97% (>=80)", "footage FA", "unknown-as-brand",
                     "brand@1 of kept", "AUROC (>=80)"], rows))
        r0 = R[names[0]]
        c = G(r0, g, "proto")[S]["all/clean"]
        print(f"\nn = {c['n']} clean brand crops, {c['n_ge80']} with visible size >= 80 px.")
    elif sec == "cliff":
        rows = []
        for n in names:
            for mode in ("proto", "refs"):
                m = G(R[n], "new", mode)
                for sub, key, jit in (("clean all", "brand1", "clean"), ("clean >=80", "brand1_ge80", "clean"),
                                      ("jitter >=80", "brand1_ge80", "jitter"), ("partial >=80", "brand1_ge80", "partial")):
                    rows.append([labels[n], mode, sub] + [pct(m[s][f"all/{jit}"][key]) for s in SIZES])
        print(table(["model", "prototypes", "boxes / visible size", *SIZES], rows))
    elif sec == "breakdown":
        for n in names:
            for mode in ("proto", "refs"):
                m = G(R[n], "new", mode)[S]
                rows = [[f"visible {k} px", v["n"], pct(v["acc"])] for k, v in m["vis_bins"].items()]
                rows += [[f"surface {k}", v["n"], pct(v["acc"])] for k, v in m["surface"].items()]
                rows += [[f"surface {k}, >=80 px", v["n"], pct(v["acc"])] for k, v in m["surface_ge80"].items()]
                rows += [[f"boxes {j}", m[f"all/{j}"]["n"], pct(m[f"all/{j}"]["brand1"])] for j in ("clean", "jitter", "partial")]
                rows += [[f"boxes {j}, >=80 px", m[f"all/{j}"]["n_ge80"], pct(m[f"all/{j}"]["brand1_ge80"])] for j in ("clean", "jitter", "partial")]
                print(f"\n**{labels[n]}, {mode} prototypes, {S} px crops (new test set)**\n")
                print(table(["subset", "n", "brand@1"], rows))
    elif sec == "reject":
        rows = []
        for n in names:
            for mode in ("proto", "refs"):
                m = G(R[n], "new", mode)[S]
                for sub, rj in m["reject"].items():
                    for k in ("keep99", "keep97", "keep95"):
                        x = rj[k]
                        rows.append([labels[n], mode, sub, k[4:] + "%", f"{x['thr']:.3f}", pct(x["brand1_kept"]), pct(x["far_look"]),
                                     pct(x["far_foot"]), pct(x["unk_as_brand"]), f"{rj['auroc_brand_vs_not']:.3f}", f"{rj['auroc_brand_vs_look']:.3f}"])
        print(table(["model", "prototypes", "crops", "brands kept", "threshold", "brand@1 of kept", "look-alike FA", "footage FA",
                     "unknown-as-brand", "AUROC brand vs not", "AUROC brand vs look-alike"], rows))
        m = G(R[names[0]], "new", "proto")[S]["reject"]
        print("\nCounts: " + "; ".join(f"{sub}: {rj['n_pos']} brand, {rj['n_look']} look-alike, {rj['n_foot']} footage, {rj['n_unk']} unknown"
                                       for sub, rj in m.items()))
    elif sec == "spend":
        rows = []
        for n in names:
            for mode in ("proto", "refs"):
                mm = R[n]["groups"]["new"]["modes"][mode]
                c0, ct = mm["tau0"][S]["all/clean"], mm["taubest"][S]["all/clean"]
                rows.append([labels[n], mode, pct(c0["brand1"]), pct(c0["brand1_spend"]), pct(c0["brand1_ge80"]), pct(c0["brand1_spend_ge80"]),
                             mm["tau_best"], pct(ct["brand1"]), pct(ct["brand1_spend"])])
        print(table(["model", "prototypes", "brand@1", "spend-wtd", "brand@1 >=80", "spend-wtd >=80", "tau* (val)",
                     "brand@1 @tau*", "spend-wtd @tau*"], rows))
    elif sec == "perbrand":
        n = names[0]
        for mode in ("proto", "refs"):
            pb = G(R[n], "new", mode)[S]["per_brand"]
            items = [(brands[i], int(pb["n"][i]), int(pb["correct"][i]), pb["correct"][i] / pb["n"][i], spend[brands[i]])
                     for i in range(len(brands)) if pb["n"][i] > 0]
            items.sort(key=lambda t: (t[3], -t[1]))
            print(f"\n**{labels[n]}, {mode} prototypes, {S} px, clean; {len(items)} brands; worst 15**\n")
            print(table(["brand", "n", "correct", "brand@1 %", "annual spend $B"],
                        [[t[0], t[1], t[2], pct(t[3], 0), f"{t[4] / 1e9:.2f}"] for t in items[:15]]))
            top = sorted(items, key=lambda t: -t[4])[:12]
            print(f"\nTop-12 spend brands:\n")
            print(table(["brand", "n", "correct", "brand@1 %", "annual spend $B"],
                        [[t[0], t[1], t[2], pct(t[3], 0), f"{t[4] / 1e9:.2f}"] for t in top]))
            lo = [t for t in items if t[3] < 0.5]
            print(f"\nBrands below 50%: {len(lo)} of {len(items)} ({pct(sum(t[1] for t in lo) / sum(t[1] for t in items))}% of crops); "
                  f"at 100%: {sum(t[3] == 1 for t in items)}.")
    elif sec == "confusion":
        for n in names:
            for mode in ("proto", "refs"):
                m = G(R[n], "new", mode)[S]
                pb = m["per_brand"]["n"]
                nm = lambda i: brands[i] if i < len(brands) else ("unknown" if i == len(brands) else "not-branding")
                rows = [[nm(t), nm(p), c, pct(c / pb[t]) if pb[t] else "-"] for t, p, c in m["confusion"][:15]]
                tot_err = sum(c for _, _, c in m["confusion"])
                pairs = {}
                for t, p, c in m["confusion"]:
                    if p < len(brands):
                        k = tuple(sorted((t, p)))
                        pairs[k] = pairs.get(k, 0) + c
                sym = sorted(pairs.items(), key=lambda kv: -kv[1])[:10]
                rej = sum(c for _, p, c in m["confusion"] if p >= len(brands))
                print(f"\n**{labels[n]}, {mode} prototypes, {S} px, clean: {tot_err} errors, {rej} of them rejected "
                      f"(unknown / not branding); top 15 (true -> predicted)**\n")
                print(table(["true brand", "predicted", "crops", "% of true brand's crops"], rows))
                share = sum(c for _, c in sym) / tot_err if tot_err else 0
                print(f"\nMost-confused pairs (both directions; top 10 = {pct(share)}% of all errors): "
                      + "; ".join(f"{nm(k[0])} / {nm(k[1])} {c}" for k, c in sym))
    elif sec == "cost":
        rows = []
        for n in names:
            r = R[n]
            rows.append([labels[n], r["arch"], r["input"], f"{r['n_params'] / 1e6:.3f}", f"{r['flops'] / 1e9:.3f}",
                         f"{r['flops'] / 2e9:.3f}"])
        print(table(["model", "arch", "input px", "params M (embedding net)", "GFLOPs", "GMACs"], rows))
    elif sec == "training":
        rows = []
        for n in names:
            r = R[n]
            h = r["history_last"]
            d = r.get("distill") or {}
            util = [u for u in r["gpu_util"] if u == u]
            rows.append([labels[n], r["epochs"], f"{h['loss']:.3f}", f"{h.get('hard', float('nan')):.3f}",
                         d.get("kd", "-"), d.get("emb", "-"), d.get("init_protos", "-"),
                         pct(h.get("brand@48", h.get("brand@64"))), f"{sum(util) / len(util):.0f}" if util else "-",
                         f"{sum(x for x in [h.get('seconds')] if x) :.0f}" if h.get("seconds") else "-"])
        print(table(["model", "epochs", "final loss", "final hard loss", "kd w", "emb w", "protos init", "val brand@1 (48 / 64 px)",
                     "mean GPU util %", "last epoch s"], rows))
    else:
        raise SystemExit(f"unknown section {sec}")


if __name__ == "__main__":
    main()
