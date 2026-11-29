"""Table of the expert-count sweep (scripts/moe_sweep.sh) from the oracle-routing evaluations (ml/moe_eval.py).

Usage: python ml/moe_sweep_table.py --out TABLE.md N=ORACLE.json [N=ORACLE.json ...] [--bias 2]
"""
import argparse
import json
from pathlib import Path


def f(x, d=3):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bias", default="2")
    a = ap.parse_args()
    b = f"bias{a.bias}"
    rows = ["| N | total params (M) | dense brand | dense restricted to group | MoE oracle brand | MoE oracle brand, all crops "
            "| other-group false reject | expert reject | background ok (mean over experts) | background: some expert says a brand "
            "| train time (min) |", "|---" * 11 + "|"]
    detail = []
    for spec in sorted(a.runs, key=lambda s: int(s.split("=", 1)[0])):
        n, path = spec.split("=", 1)
        r = json.load(open(path))
        h, al = r["sets"]["hand"][b], r["sets"]["all"][b]
        sec = sum(s["seconds"] for s in r["expert_stats"].values()) if r.get("expert_stats") else None
        rows.append(f"| {n} | {r['params']['experts_total'] / 1e6:.2f} | {f(h['dense_brand'])} | {f(h['dense_group_brand'])} | "
                    f"{f(h.get('moe_brand'))} | {f(al.get('moe_brand'))} | {f(h.get('moe_other_fr'))} | {f(h.get('moe_reject'))} | "
                    f"{f(h.get('moe_foot_ok_mean'))} | {f(h.get('moe_any_brand_on_bg'))} | {f(sec / 60 if sec else None, 1)} |")
        detail += ["", f"N = {n} (held-out hand-masked crops, not-branding bias {a.bias}; {r['groups']}):", "",
                   "| group | brands | variants | positives | dense | dense restricted | expert | other-group false reject | steps | step s |",
                   "|---" * 10 + "|"]
        for g in h["per_group"]:
            s = r["expert_stats"].get(str(g["group"]), {})
            detail.append(f"| {g['group']} | {f(s.get('n_brands'))} | {f(s.get('n_variants'))} | {g['n']} | {f(g['dense'])} | "
                          f"{f(g['dense_group'])} | {f(g.get('expert'))} | {f(g.get('expert_other_fr'))} | {f(s.get('steps'))} | "
                          f"{f(s.get('step_s'))} |")
    text = "\n".join(rows + detail) + "\n"
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
