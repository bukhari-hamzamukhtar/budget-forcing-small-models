"""Figures for experiments A and B, from results_r1/summary.json and results_dsr/summary.json.

    python compare_nlp.py

- results/models.png:     R1-Distill vs DeepScaleR on MATH500: cut-short curve and "Wait" curve.
- results/variants.png:   R1-Distill on MATH500: "Wait", rotating words, "Wait" with a frequency
                          penalty, and the confidence-gated versions (our method).
- results/confidence.png: how often the first answer is right, by the model's confidence in it.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def load(d):
    return json.load(open(os.path.join(HERE, d, "summary.json")))


def main():
    r1, dsr = load("results_r1"), load("results_dsr")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # A. two models
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for S, name, c in [(r1, "R1-Distill-1.5B", "C0"), (dsr, "DeepScaleR-1.5B (+ RL)", "C3")]:
        m = S["MATH500"]
        b = sorted(m["budget"].values(), key=lambda v: v["think_tokens_mean"])
        w = [m["wait"][k] for k in sorted(m["wait"], key=int)]
        ax.plot([v["think_tokens_mean"] for v in b], [v["acc_ci"][0] for v in b], "o-", color=c, label=name + ": cut short")
        ax.plot([v["think_tokens_mean"] for v in w], [v["acc_ci"][0] for v in w], "s--", color=c,
                label=name + ': + "Wait" x0-3')
    ax.set_xscale("log", base=2)
    ax.set_xlabel("mean thinking tokens")
    ax.set_ylabel("MATH500 accuracy (%)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "models.png"), dpi=160)

    # B. variants and gating
    m = r1["MATH500"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    names = {"wait": '"Wait"', "rotate": '"Wait", "Hmm", "Alternatively"', "wait_freqpen": '"Wait" + repetition penalty'}
    for (v, lab), c in zip(names.items(), ["C0", "C2", "C1"]):
        st = [m["variants"][v]["steps"][k] for k in sorted(m["variants"][v]["steps"], key=int)]
        axs[0].plot([s["tokens"] for s in st], [s["acc"] for s in st], "o-", color=c, label=lab)
        g = m["gated"][v]
        axs[1].plot([x["tokens"] for x in g], [x["acc"] for x in g], "o-", color=c, label=lab + ", only when unsure")
    for ax in axs:
        ax.axhline(m["wait"]["0"]["acc_ci"][0], color="grey", ls="--", lw=1)
        ax.set_xlabel("mean thinking tokens")
    axs[0].text(5200, m["wait"]["0"]["acc_ci"][0] - 0.7, "no extension", fontsize=8, color="grey")
    axs[0].set_ylabel("MATH500 accuracy (%)")
    axs[0].set_title("extend 0 to 3 times", fontsize=10)
    axs[1].set_title("extend only while confidence < threshold (0.3 to 0.99)", fontsize=10)
    axs[0].legend(fontsize=7.5)
    axs[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "variants.png"), dpi=160)

    # confidence vs being right
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for j, (S, name, c) in enumerate([(r1, "R1-Distill", "C0"), (dsr, "DeepScaleR", "C3")]):
        conf = S["MATH500"]["confidence"]
        xs = range(len(conf))
        ax.bar([x + (j - 0.5) * 0.38 for x in xs], [v["acc"] or 0 for v in conf.values()], 0.38, color=c, label=name)
        for x, v in zip(xs, conf.values()):
            ax.text(x + (j - 0.5) * 0.38, (v["acc"] or 0) + 1.5, "n=%d" % v["n"], ha="center", fontsize=7)
    ax.set_xticks(list(range(len(conf))), ["under 0.5", "0.5 to 0.9", "0.9 to 0.99", "over 0.99"])
    ax.set_xlabel("model's confidence in its first answer")
    ax.set_ylabel("answers right (%)")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confidence.png"), dpi=160)
    print("saved figures")


if __name__ == "__main__":
    main()
