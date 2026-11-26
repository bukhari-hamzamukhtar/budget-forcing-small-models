"""Scaling curves and the flip analysis, from results/records.json.

    python analyze_nlp.py --out results          # writes summary.json, summary.md and figures
    python analyze_nlp.py --out results --print  # also prints summary.json (for copying out of a notebook)

- Accuracy and mean thinking tokens per token budget and per number of "Wait"s,
  for MATH500 and AIME 2024, with 95% bootstrap intervals over questions.
- Scaling slope: accuracy gained per doubling of thinking tokens (fit on the budget curve).
- Flips: after each extra "Wait", how many answers go wrong -> right, right -> wrong,
  wrong -> a different wrong answer, or stay the same.
- MATH500 by difficulty level: where does extra thinking help?
- Variants (records from the second runs): accuracy per extension step for "Wait", rotating
  words and "Wait" with a frequency penalty, and the answers fixed and broken in total.
- Confidence: is the model's confidence in its first answer a good sign of being right?
- Gated "Wait" (our method): keep extending only while the confidence of the current answer
  is below a threshold. Because decoding is greedy, the extension a question would get is the
  same whether or not we gate, so every threshold is computed from the saved runs.
"""
import argparse
import glob
import json
import os

import numpy as np


def ci(x, rng):
    x = np.asarray(x, float)
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return [100 * x.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args()
    rec = [r for f in sorted(glob.glob(os.path.join(args.out, "records*.json"))) for r in json.load(open(f))]
    rng = np.random.default_rng(0)
    budgets = sorted({int(b) for r in rec for b in r["budget"]})
    waits = sorted({int(k) for r in rec for k in r.get("wait", {})})
    S = {}
    for st in ["MATH500", "AIME24"]:
        rs = [r for r in rec if r["set"] == st]
        if not rs:
            continue
        s = {"n": len(rs), "ended_by_itself_pct": 100 * np.mean([r["ended_by_itself"] for r in rs]),
             "natural_think_tokens_mean": float(np.mean([r["natural_think_tokens"] for r in rs])),
             "budget": {}, "wait": {}, "flips": {}}
        for B in budgets:
            s["budget"][B] = {"acc_ci": ci([r["budget"][str(B)]["correct"] for r in rs], rng),
                              "think_tokens_mean": float(np.mean([r["budget"][str(B)]["think_tokens"] for r in rs]))}
        for k in waits:
            s["wait"][k] = {"acc_ci": ci([r["wait"][str(k)]["correct"] for r in rs], rng),
                            "think_tokens_mean": float(np.mean([r["wait"][str(k)]["think_tokens"] for r in rs]))}
        for k in waits[1:]:
            a, b = [r["wait"][str(k - 1)] for r in rs], [r["wait"][str(k)] for r in rs]
            f = {"wrong_to_right": 0, "right_to_wrong": 0, "wrong_to_other_wrong": 0, "unchanged": 0}
            for x, y in zip(a, b):
                if x["answer"] == y["answer"] and x["correct"] == y["correct"]:
                    f["unchanged"] += 1
                elif not x["correct"] and y["correct"]:
                    f["wrong_to_right"] += 1
                elif x["correct"] and not y["correct"]:
                    f["right_to_wrong"] += 1
                else:
                    f["wrong_to_other_wrong"] += 1
            s["flips"][k] = f
        # slope: accuracy per doubling of mean thinking tokens, over the budget curve
        xs = np.log2([s["budget"][B]["think_tokens_mean"] for B in budgets])
        ys = [s["budget"][B]["acc_ci"][0] for B in budgets]
        s["slope_pct_per_doubling"] = float(np.polyfit(xs, ys, 1)[0])
        if st == "MATH500":
            s["by_level"] = {}
            for lv in sorted({r["level"] for r in rs if r.get("level") is not None}):
                rl = [r for r in rs if r["level"] == lv]
                s["by_level"][lv] = {"n": len(rl),
                                     "budget": {B: 100 * np.mean([r["budget"][str(B)]["correct"] for r in rl]) for B in budgets},
                                     "wait": {k: 100 * np.mean([r["wait"][str(k)]["correct"] for r in rl]) for k in waits}}
        if all("cont" in r for r in rs):
            add_variants(s, rs, rng)
        S[st] = s
    json.dump(S, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    for st, s in S.items():          # short lines that are easy to read in a notebook log
        print("RESULT %s budgets: %s" % (st, " ".join("%s:%.1f" % (b, v["acc_ci"][0]) for b, v in s["budget"].items())))
        for v, d in s.get("variants", {}).items():
            print("RESULT %s %s: %s | fixed %d broken %d" % (st, v, " ".join(
                "%s:%.1f/%.0ft" % (k, x["acc"], x["tokens"]) for k, x in d["steps"].items()), d["fixed"], d["broken"]))
        for v, rows in s.get("gated", {}).items():
            print("RESULT %s gated %s: %s" % (st, v, " ".join(
                "t%.2f:%.1f/%.0ft/%.0f%%" % (g["tau"], g["acc"], g["tokens"], g["extended_pct"]) for g in rows)))
        if "confidence" in s:
            print("RESULT %s confidence: %s" % (st, json.dumps(s["confidence"])))
    if args.print:
        print("SUMMARY_START")
        print(json.dumps(S))
        print("SUMMARY_END")
    plot(S, args.out)


TAUS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]


def add_variants(s, rs, rng):
    s["variants"], s["gated"] = {}, {}
    for v in rs[0]["cont"]:
        ks = sorted(int(k) for k in rs[0]["cont"][v])
        steps = {k: {"acc": 100 * np.mean([r["cont"][v][str(k)]["correct"] for r in rs]),
                     "tokens": float(np.mean([r["cont"][v][str(k)]["think_tokens"] for r in rs]))} for k in ks}
        fixed = sum(1 for r in rs for k in ks[1:] if not r["cont"][v][str(k - 1)]["correct"] and r["cont"][v][str(k)]["correct"])
        broken = sum(1 for r in rs for k in ks[1:] if r["cont"][v][str(k - 1)]["correct"] and not r["cont"][v][str(k)]["correct"])
        s["variants"][v] = {"steps": steps, "fixed": fixed, "broken": broken,
                            "acc_ci_last": ci([r["cont"][v][str(ks[-1])]["correct"] for r in rs], rng)}
        rows = []
        for tau in TAUS:
            picks = []
            for r in rs:
                k = 0
                while k < ks[-1] and r["cont"][v][str(k)]["conf"] < tau:
                    k += 1
                picks.append((r["cont"][v][str(k)], k))
            rows.append({"tau": tau, "acc": 100 * np.mean([p["correct"] for p, _ in picks]),
                         "acc_ci": ci([p["correct"] for p, _ in picks], rng),
                         "tokens": float(np.mean([p["think_tokens"] for p, _ in picks])),
                         "extended_pct": 100 * np.mean([k > 0 for _, k in picks])})
        s["gated"][v] = rows
    # is confidence a good sign of being right? first answer (no extension), by confidence band
    v0 = next(iter(rs[0]["cont"]))
    bands = [(0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)]
    s["confidence"] = {"%.2f-%.2f" % (lo, min(hi, 1)): {
        "n": int(sum(lo <= r["cont"][v0]["0"]["conf"] < hi for r in rs)),
        "acc": float(100 * np.mean([r["cont"][v0]["0"]["correct"] for r in rs if lo <= r["cont"][v0]["0"]["conf"] < hi]))
        if any(lo <= r["cont"][v0]["0"]["conf"] < hi for r in rs) else None} for lo, hi in bands}


def plot(S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, st in zip(axs, ["MATH500", "AIME24"]):
        if st not in S:
            continue
        s = S[st]
        for key, lab, mk in [("budget", "cut thinking at a budget", "o-"), ("wait", 'append "Wait" when it stops (0 to 3 times)', "s--")]:
            pts = sorted(s[key].items(), key=lambda kv: s[key][kv[0]]["think_tokens_mean"])
            x = [v["think_tokens_mean"] for _, v in pts]
            y = np.array([v["acc_ci"] for _, v in pts])
            ax.errorbar(x, y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt=mk, capsize=3, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("mean thinking tokens")
        ax.set_ylabel("accuracy (%)")
        ax.set_title("%s (n=%d)" % (st, s["n"]))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scaling.png"), dpi=160)


if __name__ == "__main__":
    main()
