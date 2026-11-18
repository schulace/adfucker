"""Tables for reports/stage2_classifier.md from the result JSONs (read-only, stdlib only).

Usage: python3 ml/cls_report_tables.py --results DIR [--spend ml/brand_spend.tsv] SECTION
SECTION: runs | cliff | alpha | tau | breakdown | reject | perbrand
Builds on ml/cls_report.py (pct/table/load helpers).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cls_report import SIZES, load, pct, table  # noqa: E402

RUNS = ["resnet_i64_a0.5", "mnv3_i64_a0.5", "mnv3_i96_a0.5", "mnv3_i96_a0.5_b2048", "dino_i112_a0", "dino_i112_a0.5",
        "dino_i112_a1", "dino_i112_a0.5_tv40", "dino_i112_a0.5_x4tv40", "mnv3_i96_a0.5_x4tv40", "resnet_i64_a0.5_x4tv40"]
BEST, SECOND = "dino_i112_a0.5_x4tv40", "resnet_i64_a0.5_x4tv40"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--spend", default="ml/brand_spend.tsv")
    ap.add_argument("section")
    a = ap.parse_args()
    R = {n: load(a.results, n) for n in RUNS}
    sec = a.section
    if sec == "runs":
        rows = []
        for n in RUNS:
            r = R[n]
            for mode in ("proto", "refs"):
                m = r["modes"][mode]["tau0"]["128"]
                c = m["all/clean"]
                k = m["reject"]["ge80"]["keep97"]
                rows.append([n + (" **(best)**" if n == BEST else ""), mode, pct(c["brand1"]), pct(c["brand1_ge80"]), pct(c["brand5"]),
                             pct(c["design1"]), pct(c["variant1"]), pct(c["variant5"]), pct(k["far_look"]), pct(k["far_foot"]),
                             pct(k["unk_as_brand"]), pct(k["brand1_kept"])])
        print(table(["run", "prototypes", "brand@1", "brand@1 >=80 px", "brand@5", "design@1", "variant@1", "variant@5",
                     "look-alike FA", "footage FA", "unknown-as-brand", "brand@1 of kept"], rows))
    elif sec == "params":
        rows = [[n, R[n]["arch"], R[n]["input"], R[n]["alpha"], R[n]["epochs"], f"{R[n]['n_params'] / 1e6:.2f}",
                 f"{R[n]['flops'] / 1e9:.2f}", R[n]["train_counts"], R[n]["n_seen_variants"],
                 f"{sum(R[n]['gpu_util']) / len(R[n]['gpu_util']):.0f}"] for n in RUNS]
        print(table(["run", "arch", "input px", "alpha", "epochs", "params M", "GFLOPs", "train counts [pos, unk, foot, look]",
                     "variants seen in synth", "GPU %"], rows))
    elif sec == "cliff":
        for n in (BEST, SECOND):
            for mode in ("proto", "refs"):
                rows = []
                for jit in ("clean", "jitter", "partial"):
                    for sub, key in (("all", "brand1"), (">=80 px", "brand1_ge80")):
                        rows.append([jit, sub] + [pct(R[n]["modes"][mode]["tau0"][s][f"all/{jit}"][key]) for s in SIZES])
                print(f"\n**{n}, {mode} prototypes** (brand top-1 %, tau = 0)\n")
                print(table(["boxes", "visible size", *SIZES], rows))
    elif sec == "alpha":
        rows = []
        for n in ("dino_i112_a0", "dino_i112_a0.5", "dino_i112_a1"):
            for mode in ("proto", "refs"):
                mm = R[n]["modes"][mode]
                c = mm["tau0"]["128"]["all/clean"]
                ct = mm["taubest"]["128"]["all/clean"]
                rows.append([n, mode, pct(c["brand1"]), pct(c["brand1_spend"]), pct(c["brand1_ge80"]), pct(c["brand1_spend_ge80"]),
                             mm["tau_best"], pct(ct["brand1"]), pct(ct["brand1_spend"])])
        print("**Synth-only training (473/765 variants), 128 px crops, clean.**\n")
        print(table(["run", "prototypes", "brand@1", "spend-weighted", "brand@1 >=80", "spend-wtd >=80", "tau*", "brand@1 @tau*", "spend-wtd @tau*"], rows))
    elif sec == "tau":
        for n in (BEST, "dino_i112_a0.5", "dino_i112_a0.5_tv40"):
            for mode in ("proto", "refs"):
                cur = R[n]["modes"][mode]["val_tau_curve"]
                print(f"\n**{n}, {mode}**: val_tau_curve (tau -> [spend-weighted, plain] brand top-1 on val), tau* = {R[n]['modes'][mode]['tau_best']}\n")
                print(table(["tau", "spend-wtd %", "plain %"], [[t, pct(v[0]), pct(v[1])] if isinstance(v, list) else [t, v, ""] for t, v in cur.items()] if isinstance(cur, dict) else [[str(x)] for x in cur]))
        rows = []
        for n in RUNS:
            for mode in ("proto", "refs"):
                mm = R[n]["modes"][mode]
                for s in ("128",):
                    c0, c1 = mm["tau0"][s]["all/clean"], mm["taubest"][s]["all/clean"]
                    rows.append([n, mode, mm["tau_best"], pct(c0["brand1"]), pct(c1["brand1"]), pct(c0["brand1_spend"]), pct(c1["brand1_spend"])])
        print("\n**Test effect of tau* (128 px, clean)**\n")
        print(table(["run", "prototypes", "tau*", "brand@1 tau=0", "brand@1 tau*", "spend-wtd tau=0", "spend-wtd tau*"], rows))
    elif sec in ("breakdown", "reject"):
        for mode in ("proto", "refs"):
            m = R[BEST]["modes"][mode]["tau0"]["128"]
            print(f"\n#### {BEST}, {mode} prototypes, 128 px crops, tau = 0\n")
            if sec == "breakdown":
                rows = [[f"visible {k} px (clean)", v["n"], pct(v["acc"])] for k, v in m["vis_bins"].items()]
                rows += [[f"surface {k} (clean)", v["n"], pct(v["acc"])] for k, v in m["surface"].items()]
                rows += [[f"surface {k}, >=80 px (clean)", v["n"], pct(v["acc"])] for k, v in m["surface_ge80"].items()]
                rows += [[f"background {k} (clean)", v["n"], pct(v["acc"])] for k, v in m["bg"].items()]
                rows += [[f"variant {k} in synth training (clean)", v["n"], pct(v["acc"])] for k, v in m["variant_seen"].items()]
                print(table(["subset", "n", "brand@1"], rows))
                rows = []
                for key in ("all", "eval2_fg", "eval2_proc", "eval_curved_fg"):
                    for jit in ("clean", "jitter", "partial"):
                        x = m[f"{key}/{jit}"]
                        rows.append([key, jit, x["n"], pct(x["brand1"]), pct(x["brand5"]), pct(x["design1"]), pct(x["variant1"]), pct(x["brand1_spend"]), x["n_ge80"], pct(x["brand1_ge80"])])
                print(table(["eval set", "boxes", "n", "brand@1", "brand@5", "design@1", "variant@1", "spend-wtd", "n >=80", "brand@1 >=80"], rows))
            else:
                rows = []
                for sub, rj in m["reject"].items():
                    for k in ("keep99", "keep97", "keep95"):
                        x = rj[k]
                        rows.append([sub, k[4:] + "%", f"{x['thr']:.3f}", pct(x["brand1_kept"]), pct(x["far_look"]), pct(x["far_foot"]), pct(x["unk_as_brand"])])
                print(table(["crops", "true brands kept", "threshold", "brand@1 of kept", "look-alike FA", "footage FA", "unknown-as-brand"], rows))
                rows = [[s, rj["n_pos"], rj["n_look"], rj["n_foot"], rj["n_unk"], f"{rj['auroc_brand_vs_not']:.3f}", f"{rj['auroc_brand_vs_look']:.3f}"] for s, rj in m["reject"].items()]
                print(table(["crops", "n brand", "n look-alike", "n footage", "n unknown", "AUROC brand vs look-alike+footage", "AUROC brand vs look-alike"], rows))
    elif sec == "perbrand":
        spend = {}
        for line in open(a.spend, encoding="utf-8").read().splitlines()[1:]:
            b, _, s, _ = line.split("\t")
            spend[b] = float(s)
        brands = sorted(spend)  # == Labels.brands (sorted set of library brands), 133 entries
        assert len(brands) == len(R[BEST]["modes"]["proto"]["tau0"]["128"]["per_brand"]["n"])
        for mode in ("proto", "refs"):
            pb = R[BEST]["modes"][mode]["tau0"]["128"]["per_brand"]
            items = [(brands[i], pb["n"][i], pb["correct"][i], spend[brands[i]]) for i in range(len(brands)) if pb["n"][i] > 0]
            items.sort(key=lambda t: (t[2] / t[1], -t[1]))
            f = lambda t: [t[0], int(t[1]), int(t[2]), pct(t[2] / t[1], 0), f"{t[3] / 1e9:.2f}"]
            print(f"\n#### {mode} prototypes: {len(items)} brands with test crops; worst 15\n")
            print(table(["brand", "n", "correct", "brand@1 %", "annual spend $B"], [f(t) for t in items[:15]]))
            best = [t for t in items if t[2] == t[1]]
            print(f"{len(best)} brands at 100%; those with n >= 18:\n")
            print(table(["brand", "n", "correct", "brand@1 %", "annual spend $B"], [f(t) for t in sorted(best, key=lambda t: -t[1]) if t[1] >= 18]))
            big = sorted(items, key=lambda t: -t[3])[:12]
            print(f"\nTop-12 spend brands among those tested ({mode}):\n")
            print(table(["brand", "n", "correct", "brand@1 %", "annual spend $B"], [f(t) for t in big]))
            n = sum(t[1] for t in items); c = sum(t[2] for t in items)
            lo = [t for t in items if t[2] / t[1] < 0.5]
            print(f"\nBrands below 50%: {len(lo)} of {len(items)} (share of test crops {sum(t[1] for t in lo) / n * 100:.1f}%)\n")


if __name__ == "__main__":
    main()
