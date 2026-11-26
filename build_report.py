"""Short project report (PDF) from results/summary.json and results/scaling.png.

    python build_report.py [--out results]
"""
import argparse
import json
import os
from xml.sax.saxutils import escape

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
S = {
    "t": ParagraphStyle("t", fontName="Times-Bold", fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=4),
    "a": ParagraphStyle("a", fontName="Times-Roman", fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=10),
    "h": ParagraphStyle("h", fontName="Times-Bold", fontSize=13, leading=16, spaceBefore=8, spaceAfter=3),
    "b": ParagraphStyle("b", fontName="Times-Roman", fontSize=11, leading=14.5, spaceAfter=5),
    "c": ParagraphStyle("c", fontName="Times-Roman", fontSize=10, leading=12),
    "cap": ParagraphStyle("cap", fontName="Times-Italic", fontSize=10, leading=12.5, spaceAfter=8),
}
W = A4[0] - 2 * inch


def p(text, st="b"):
    parts = escape(text).split("**")
    return Paragraph("".join(("<b>%s</b>" % x) if i % 2 else x for i, x in enumerate(parts)), S[st])


def table(rows, widths):
    t = Table([[p(str(c), "c") for c in r] for r in rows], colWidths=[W * w for w in widths])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, "black"), ("BACKGROUND", (0, 0), (-1, 0), "#E8E8E8"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def acc(v):
    return "%.1f [%.1f, %.1f]" % tuple(v["acc_ci"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--text", default="", help="JSON file with the discussion paragraphs (written after the run)")
    args = ap.parse_args()
    out = os.path.join(HERE, args.out)
    R = json.load(open(os.path.join(out, "summary.json")))
    T = json.load(open(args.text)) if args.text else {}
    s = [p(T.get("title", "How Far Can Thinking Longer Go? Budget Forcing for a Small Reasoning Model"), "t"),
         p("Syed Hamza Mukhtar Bukhari (2023682), Syed Ahmad Shah (2023667). Natural Language Processing, GIKI, "
           "November 2026", "a"),
         p("1. Summary", "h"),
         p(T.get("summary", "s1 (Muennighoff et al., 2025) showed that a 32B model gets better at competition maths "
                            "when budget forcing makes it think longer. We test the same control on "
                            "DeepSeek-R1-Distill-Qwen-1.5B, a model 20 times smaller, on free Kaggle GPUs.")),
         p("2. Method", "h"),
         p("Greedy decoding with vLLM in half precision on 2 T4 GPUs. Each question is thought through once (cap "
           "6,144 tokens). Because decoding is greedy, a run capped at B tokens equals the first B tokens of that "
           "trace, so each budget is read from it by cutting at B, closing the thinking and forcing an answer "
           "(\"The final answer is $\\boxed{\"). For thinking longer, each time the model ends its thinking we "
           "append \"Wait\" and continue, up to 3 times and 8,192 tokens, forcing an answer after each step. "
           "Answers are graded with Math-Verify. Data: the first 200 MATH500 problems and all 30 AIME 2024 problems.")]
    for st in ["MATH500", "AIME24"]:
        if st not in R:
            continue
        r = R[st]
        s += [p("3%s. %s (n=%d)" % ("a" if st == "MATH500" else "b", st, r["n"]), "h"),
              p("Left to itself the model thinks for %.0f tokens on average and ends its thinking on its own in "
                "%.0f%% of problems." % (r["natural_think_tokens_mean"], r["ended_by_itself_pct"])),
              table([["thinking budget", "mean thinking tokens", "accuracy % [95% CI]"]]
                    + [[b, "%.0f" % v["think_tokens_mean"], acc(v)] for b, v in r["budget"].items()],
                    [0.3, 0.3, 0.4]),
              Spacer(1, 6),
              table([['"Wait"s appended', "mean thinking tokens", "accuracy % [95% CI]"]]
                    + [[k, "%.0f" % v["think_tokens_mean"], acc(v)] for k, v in r["wait"].items()],
                    [0.3, 0.3, 0.4]),
              Spacer(1, 6),
              table([["after Wait no.", "wrong to right", "right to wrong", "wrong to other wrong", "unchanged"]]
                    + [[k] + [f[x] for x in ["wrong_to_right", "right_to_wrong", "wrong_to_other_wrong", "unchanged"]]
                       for k, f in r["flips"].items()], [0.2, 0.2, 0.2, 0.2, 0.2]),
              Spacer(1, 4),
              p("Scaling slope on the budget curve: %.1f accuracy points per doubling of thinking tokens."
                % r["slope_pct_per_doubling"])]
        if st == "MATH500" and r.get("by_level"):
            bl = r["by_level"]
            budgets = list(next(iter(bl.values()))["budget"])
            waits = list(next(iter(bl.values()))["wait"])
            s += [p("MATH500 accuracy by difficulty level (1 easiest, 5 hardest):"),
                  table([["level", "n"] + ["budget %s" % b for b in (budgets[0], budgets[2], budgets[-1])]
                         + ["Wait x%s" % waits[-1]]]
                        + [[lv, v["n"], "%.0f" % v["budget"][budgets[0]], "%.0f" % v["budget"][budgets[2]],
                            "%.0f" % v["budget"][budgets[-1]], "%.0f" % v["wait"][waits[-1]]] for lv, v in bl.items()],
                        [0.12, 0.1, 0.2, 0.2, 0.2, 0.18])]
    img = os.path.join(out, "scaling.png")
    if os.path.exists(img):
        from PIL import Image as PI
        w, h = PI.open(img).size
        s += [Spacer(1, 6), Image(img, width=W, height=W * h / w),
              p("Figure 1. Accuracy against mean thinking tokens: cutting the thinking at a budget (circles) and "
                "appending \"Wait\" (squares). 95% bootstrap intervals over questions.", "cap")]
    for sec in T.get("sections", []):      # extra sections: heading, paragraphs, table, figure
        s.append(p(sec["head"], "h"))
        s += [p(x) for x in sec.get("paras", [])]
        if sec.get("table"):
            s += [table(sec["table"], sec["widths"]), Spacer(1, 6)]
        if sec.get("image"):
            from PIL import Image as PI
            ip = os.path.join(HERE, sec["image"])
            w, h = PI.open(ip).size
            iw = W * sec.get("image_width", 1.0)
            s += [Image(ip, width=iw, height=iw * h / w), p(sec["caption"], "cap")]
        s += [p(x) for x in sec.get("after", [])]
    for head, key in [(T.get("findings_head", "4. What we found"), "findings"),
                      (T.get("limitations_head", "5. Limitations"), "limitations")]:
        if key in T:
            s.append(p(head, "h"))
            s += [p(x) for x in T[key]]
    s.append(p(T.get("files", "Code and all numbers: budget_forcing.py, analyze_nlp.py, kaggle_cell.txt, results/summary.json.")))
    pdf = os.path.join(HERE, "NLP_Project_Report_2023682_2023667.pdf")
    SimpleDocTemplate(pdf, pagesize=A4, leftMargin=inch, rightMargin=inch, topMargin=0.8 * inch,
                      bottomMargin=0.8 * inch, title="Budget Forcing for Small Reasoning Models",
                      author="Syed Hamza Mukhtar Bukhari, Syed Ahmad Shah").build(s)
    print(pdf)


if __name__ == "__main__":
    main()
