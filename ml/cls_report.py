"""Markdown tables for the stage-2 classifier report from eval_classifier.py result JSONs.

Usage: python3 ml/cls_report.py --results DIR --spend ml/brand_spend.tsv --library data/library_bench
           --main NAME [--mode proto|refs] [--compare NAME...] [--alpha NAME...]
NAME = result file stem (e.g. dino_i112_a0.5). Stdlib only.
"""
import argparse
import json
from pathlib import Path

SIZES = ["128", "96", "64", "48", "32", "24", "16"]


def pct(x, nd=1):
    if x is None or x != x:
        return "-"
    return f"{100 * x:.{nd}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def load(results, name):
    return json.load(open(Path(results) / f"{name}.json"))


def label(r):
    return f"{r['arch']} @{r['input']} a={r['alpha']}"


def cliff(rs, mode, tau="tau0"):
    rows = []
    for r in rs:
        m = r["modes"][mode][tau]
        for sub, key in (("all", "brand1"), (">=80 px", "brand1_ge80")):
            rows.append([label(r), sub] + [pct(m[s]["all/clean"][key]) for s in SIZES])
    return table(["model", "visible size", *SIZES], rows)


def summary(rs, size_of):
    rows = []
    for r in rs:
        s = size_of(r)
        for mode in ("proto", "refs"):
            mm = r["modes"][mode]
            m = mm["tau0"][s]
            rj = m["reject"].get("ge80", {})
            k97 = rj.get("keep97", {})
            rows.append([label(r), mode, s, f"{r['n_params'] / 1e6:.2f}", f"{r['flops'] / 1e9:.3f}",
                         pct(m["all/clean"]["brand1_ge80"]), pct(m["all/clean"]["brand1"]),
                         pct(m["all/clean"]["brand1_spend"]), pct(m["all/clean"]["brand5"]),
                         pct(k97.get("far_look")), pct(k97.get("unk_as_brand")), f"{rj.get('auroc_brand_vs_not', float('nan')):.3f}",
                         f"{mm['tau_best']}", pct(mm["taubest"][s]["all/clean"]["brand1_spend"]),
                         f"{sum(r['gpu_util']) / len(r['gpu_util']):.0f}"])
    return table(["model", "prototypes", "crop px", "params M", "GFLOPs", "brand top-1 >=80", "brand top-1 all",
                  "spend-wtd all", "brand top-5 all", "look-alike FA @97% (>=80)", "unknown as brand @97% (>=80)",
                  "AUROC brand vs not (>=80)", "tau*", "spend-wtd all @tau*", "train GPU %"], rows)


def detail(r, mode, s, labels_brands, spend):
    out = []
    m0 = r["modes"][mode]["tau0"][s]
    mt = r["modes"][mode]["taubest"][s]
    tb = r["modes"][mode]["tau_best"]
    out.append(f"#### Accuracy by level (clean crops, crop size {s} px, {mode} prototypes)\n")
    rows = []
    for key in ("all", "eval2_fg", "eval2_proc", "eval_curved_fg"):
        x = m0[f"{key}/clean"]
        rows.append([key, x["n"], pct(x["brand1"]), pct(x["brand5"]), pct(x["design1"]), pct(x["design5"]),
                     pct(x["variant1"]), pct(x["variant5"]), pct(x["brand1_spend"]), pct(x["brand1_ge80"]), x["n_ge80"],
                     pct(mt[f"{key}/clean"]["brand1"]), pct(mt[f"{key}/clean"]["brand1_spend"])])
    out.append(table(["test set", "n", "brand@1", "brand@5", "design@1", "design@5", "variant@1", "variant@5",
                      "brand@1 spend-wtd", "brand@1 >=80", "n >=80", f"brand@1 tau={tb}", f"spend-wtd tau={tb}"], rows))
    out.append(f"\n#### Clean vs jittered boxes (all test sets, brand top-1, crop {s} px)\n")
    rows = [[j, m0[f"all/{j}"]["n"], pct(m0[f"all/{j}"]["brand1"]), pct(m0[f"all/{j}"]["brand1_ge80"])] for j in ("clean", "jitter", "partial")]
    out.append(table(["boxes", "n", "brand@1 all", "brand@1 >=80"], rows))
    out.append(f"\n#### By visible size, surface, background (clean, crop {s} px)\n")
    rows = [[f"visible {k} px", v["n"], pct(v["acc"])] for k, v in m0["vis_bins"].items()]
    rows += [[f"surface {k}", v["n"], pct(v["acc"])] for k, v in m0["surface"].items()]
    rows += [[f"surface {k}, >=80 px", v["n"], pct(v["acc"])] for k, v in m0["surface_ge80"].items()]
    rows += [[f"background: {k}", v["n"], pct(v["acc"])] for k, v in m0["bg"].items()]
    rows += [[f"variant {k} in training", v["n"], pct(v["acc"])] for k, v in m0["variant_seen"].items()]
    out.append(table(["subset", "n", "brand@1"], rows))
    out.append(f"\n#### Rejection (crop {s} px): thresholds on max brand probability keeping 99/97/95% of true brand crops\n")
    rows = []
    for sub, rj in m0["reject"].items():
        for k in ("keep99", "keep97", "keep95"):
            x = rj[k]
            rows.append([sub, k[4:] + "%", f"{x['thr']:.3f}", pct(x["brand1_kept"]), pct(x["far_look"]), pct(x["far_foot"]),
                         pct(x["unk_as_brand"])])
    out.append(table(["subset", "true brands kept", "threshold", "brand@1 of kept", "look-alikes given a brand",
                      "footage given a brand", "unknown branding given a brand"], rows))
    rows = [[sub, rj["n_pos"], rj["n_look"], rj["n_foot"], rj["n_unk"], f"{rj['auroc_brand_vs_not']:.3f}", f"{rj['auroc_brand_vs_look']:.3f}"]
            for sub, rj in m0["reject"].items()]
    out.append("\n" + table(["subset", "n brand", "n look-alike", "n footage", "n unknown", "AUROC brand vs not-branding", "AUROC brand vs look-alike"], rows))
    pb = m0["per_brand"]
    items = [(labels_brands[i], pb["n"][i], pb["correct"][i] / pb["n"][i], spend.get(labels_brands[i], 0)) for i in range(len(labels_brands)) if pb["n"][i] > 0]
    items.sort(key=lambda t: (t[2], -t[1]))
    fmt = lambda t: [t[0], t[1], pct(t[2], 0), f"{t[3] / 1e9:.2f}"]
    out.append(f"\n#### Per brand (clean, crop {s} px; {len(items)} brands with test crops)\n\nWorst 15:\n\n")
    out.append(table(["brand", "n", "brand@1", "spend $B"], [fmt(t) for t in items[:15]]))
    out.append("\nBest 15:\n\n")
    out.append(table(["brand", "n", "brand@1", "spend $B"], [fmt(t) for t in sorted(items, key=lambda t: (-t[2], -t[1]))[:15]]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--spend", default="ml/brand_spend.tsv")
    ap.add_argument("--main", required=True)
    ap.add_argument("--mode", default="proto")
    ap.add_argument("--size", default="")
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--alpha", nargs="*", default=[])
    a = ap.parse_args()
    spend = {}
    for line in open(a.spend).read().splitlines()[1:]:
        b, _, s, _ = line.split("\t")
        spend[b] = float(s)
    brands = sorted(spend)
    main_r = load(a.results, a.main)
    size_of = lambda r: a.size or (str(r["input"]) if str(r["input"]) in SIZES else "128")
    comp = [load(a.results, n) for n in a.compare] or [main_r]
    print("### Model comparison (alpha 0.5, clean test crops at the model's input size, tau = 0 unless noted)\n")
    print(summary(comp, size_of))
    for mode in ("proto", "refs"):
        print(f"\n### Resolution cliff: brand top-1 (%) vs crop size, {mode} prototypes, tau = 0, clean crops\n")
        print(cliff(comp, mode))
    if a.alpha:
        ar = [load(a.results, n) for n in a.alpha]
        print("\n### Alpha comparison\n")
        print(summary(ar, size_of))
        print(cliff(ar, a.mode))
    print(f"\n### Details: {label(main_r)}\n")
    print(detail(main_r, a.mode, size_of(main_r), brands, spend))


if __name__ == "__main__":
    main()
