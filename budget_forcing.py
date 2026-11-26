"""Budget forcing (s1, Muennighoff et al. 2025) on small reasoning models. GPU; run on Kaggle or Colab.

    pip install vllm math-verify datasets
    python budget_forcing.py --out results_r1 --math-n 200 --cap 6144 --cap-total 8192 --waits 3 \
        --variants wait,rotate,wait_freqpen
    python budget_forcing.py --model agentica-org/DeepScaleR-1.5B-Preview --out results_dsr ... --variants wait

Budget forcing has two halves:
- cut thinking short: stop the thinking at a token budget, close it with the
  end-of-thinking token and force an answer;
- make it think longer: when the model wants to stop thinking, suppress the
  end-of-thinking token, append "Wait" and let it continue.

To save GPU time each question gets ONE greedy thinking run (cap --cap tokens).
- Token budgets: with greedy decoding, a run capped at B tokens is exactly the first
  B tokens of the uncapped run, so we cut that trace at B and force an answer.
- Extensions: we continue the same trace each time the model ends its thinking, up to
  --waits times and --cap-total thinking tokens, and force an answer after each step.
  Variants (each starts again from the same base trace):
    wait          append "Wait" (the paper's method)
    rotate        append "Wait", then "Hmm", then "Alternatively" (the paper's suggestion)
    wait_freqpen  append "Wait" with a frequency penalty of 0.3 on the new text, against loops
                  (the paper's other suggestion)
The answer is always forced the same way: end-of-thinking, then
"The final answer is $\\boxed{" and up to 48 tokens. We also record the model's
confidence in each forced answer: the probability of the answer tokens, up to the
closing brace. That lets the analysis test "only say Wait when the model is unsure"
for any threshold without running the model again.

Results are saved to <out>/records_<shard>.json after every stage, and a one-line score
is printed to the log after every stage.
"""
import argparse
import json
import math
import os
import time

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
BUDGETS = [256, 512, 1024, 2048, 4096, 8192]
CAP = 8192            # thinking cap for the base run
CAP_TOTAL = 12288     # thinking cap including the extensions
WAITS = 4
INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."
ANSWER_PREFIX = "\n\nThe final answer is $\\boxed{"
VARIANTS = {"wait": (["Wait"], 0.0), "rotate": (["Wait", "Hmm", "Alternatively"], 0.0),
            "wait_freqpen": (["Wait"], 0.3)}


def load_questions(limit):
    from datasets import load_dataset
    qs = []
    m = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for i, r in enumerate(m):
        qs.append({"id": "math500_%03d" % i, "set": "MATH500", "problem": r["problem"], "answer": r["answer"],
                   "level": r.get("level"), "subject": r.get("subject")})
    try:
        a = load_dataset("HuggingFaceH4/aime_2024", split="train")
        key_p, key_a = "problem", "answer"
    except Exception:
        a = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        key_p, key_a = "Problem", "Answer"
    for i, r in enumerate(a):
        qs.append({"id": "aime24_%02d" % i, "set": "AIME24", "problem": r[key_p], "answer": str(r[key_a])})
    if limit:
        qs = [q for q in qs if q["set"] == "MATH500"][:limit] + [q for q in qs if q["set"] == "AIME24"][:max(2, limit // 10)]
    return qs


def boxed_content(text):
    """Text up to the brace that closes the forced \\boxed{ (the prefix already opened it)."""
    depth, out = 1, []
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
    return "".join(out).strip()


def answer_confidence(token_texts, token_logprobs):
    """Probability of the answer: product of the token probabilities up to and including the closing brace."""
    depth, total = 1, 0.0
    for txt, lp in zip(token_texts, token_logprobs):
        total += lp
        for ch in txt:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
        if depth <= 0:
            break
    return math.exp(total)


def is_correct(pred, gold):
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$\\boxed{%s}$" % gold), parse("$\\boxed{%s}$" % pred)))
    except Exception:
        norm = lambda s: s.replace(" ", "").replace("\\!", "").replace("dfrac", "frac").strip("$.")
        return norm(pred) == norm(gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.9)
    ap.add_argument("--shard", type=int, default=0, help="with --nshards: run every nshards-th question (one per GPU)")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--math-n", type=int, default=0, help="use only the first N MATH500 problems (0 = all 500)")
    ap.add_argument("--waits", type=int, default=WAITS)
    ap.add_argument("--cap", type=int, default=CAP, help="thinking cap of the base run")
    ap.add_argument("--cap-total", type=int, default=CAP_TOTAL, help="thinking cap including the extensions")
    ap.add_argument("--variants", default="wait", help="comma list of: " + ", ".join(VARIANTS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    variants = args.variants.split(",")
    short = args.model.split("/")[-1]

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    end_think = tok.convert_tokens_to_ids("</think>")
    eos = tok.eos_token_id
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    llm = LLM(args.model, dtype="half", max_model_len=args.cap_total + 1024, gpu_memory_utilization=args.gpu_mem,
              enable_prefix_caching=True, seed=0)

    def greedy(n, freq=0.0):
        return SamplingParams(temperature=0.0, max_tokens=n, stop_token_ids=[end_think, eos], frequency_penalty=freq)
    answer_sp = SamplingParams(temperature=0.0, max_tokens=48, logprobs=1)

    qs = load_questions(args.limit)
    if args.math_n:
        qs = [q for q in qs if q["set"] != "MATH500"] + [q for q in qs if q["set"] == "MATH500"][:args.math_n]
    qs = qs[args.shard::args.nshards]
    tag = "_%d" % args.shard if args.nshards > 1 else ""
    prompts = []
    for q in qs:
        text = tok.apply_chat_template([{"role": "user", "content": q["problem"] + INSTR}], tokenize=False,
                                       add_generation_prompt=True)
        if not text.rstrip().endswith("<think>"):
            text += "<think>\n"
        prompts.append(enc(text))
    t0 = time.time()
    rec = []
    print("[%s shard %d] questions: %d, prompt tokens (max): %d" % (short, args.shard, len(qs), max(map(len, prompts))),
          flush=True)

    def save(stage, acc, tokens):
        """Save after every stage, so a run that is cut off still leaves results; print one score line."""
        json.dump(rec, open(os.path.join(args.out, "records%s.json" % tag), "w"), indent=1)
        print("STAGE %s shard %d | %-22s | accuracy %.3f | mean thinking %6.0f | %5.0f min" % (
            short, args.shard, stage, acc, tokens, (time.time() - t0) / 60), flush=True)

    def clean(ids):
        ids = list(ids)
        while ids and ids[-1] in (end_think, eos):
            ids.pop()
        return ids

    def force_answers(items):
        """items: list of (prompt_ids, think_ids) -> list of (boxed answer, confidence)."""
        tail = enc("\n") + [end_think] + enc(ANSWER_PREFIX)
        outs = llm.generate([{"prompt_token_ids": p + t + tail} for p, t in items], answer_sp, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            texts = [tok.decode([t]) for t in c.token_ids]
            lps = [lp[t].logprob if lp and t in lp else 0.0 for t, lp in zip(c.token_ids, c.logprobs or [])]
            res.append((boxed_content(c.text), answer_confidence(texts, lps)))
        return res

    def entry(tokens, a, conf, gold):
        return {"think_tokens": tokens, "answer": a, "conf": round(conf, 5), "correct": is_correct(a, gold)}

    # 1. one greedy thinking run per question
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], greedy(args.cap))
    think = [clean(o.outputs[0].token_ids) for o in outs]
    ended = [o.outputs[0].finish_reason == "stop" for o in outs]
    rec = [{"id": q["id"], "set": q["set"], "gold": q["answer"], "level": q.get("level"), "model": args.model,
            "natural_think_tokens": len(t), "ended_by_itself": e, "budget": {}, "cont": {}}
           for q, t, e in zip(qs, think, ended)]
    save("thinking (%.0f%% ended)" % (100 * sum(ended) / len(ended)), 0.0, sum(map(len, think)) / len(think))

    # 2. token budgets: cut the same trace at B and force an answer
    for B in [b for b in BUDGETS if b < args.cap] + [args.cap]:
        ans = force_answers([(p, t[:B]) for p, t in zip(prompts, think)])
        for r, t, (a, c) in zip(rec, think, ans):
            r["budget"][B] = entry(min(B, len(t)), a, c, r["gold"])
        save("budget %d" % B, sum(r["budget"][B]["correct"] for r in rec) / len(rec),
             sum(r["budget"][B]["think_tokens"] for r in rec) / len(rec))

    # 3. extensions: 0 to --waits steps of each variant, each from the same base trace
    for v in variants:
        words, freq = VARIANTS[v]
        cur = [list(t) for t in think]
        stopped = [not e for e in ended]          # hit the cap: nothing to extend
        for r in rec:
            r["cont"][v] = {}
        for k in range(args.waits + 1):
            if k > 0:
                w_ids = enc(words[(k - 1) % len(words)])
                todo = [i for i in range(len(qs)) if not stopped[i] and len(cur[i]) + len(w_ids) < args.cap_total]
                todo_set = set(todo)
                for i in range(len(qs)):
                    if i not in todo_set:
                        stopped[i] = True
                if todo:
                    outs = llm.generate([{"prompt_token_ids": prompts[i] + cur[i] + w_ids} for i in todo],
                                        [greedy(args.cap_total - len(cur[i]) - len(w_ids), freq) for i in todo])
                    for i, o in zip(todo, outs):
                        cur[i] = cur[i] + w_ids + clean(o.outputs[0].token_ids)
                        if o.outputs[0].finish_reason != "stop":
                            stopped[i] = True
            ans = force_answers([(p, t) for p, t in zip(prompts, cur)])
            for i, (r, (a, c)) in enumerate(zip(rec, ans)):
                r["cont"][v][k] = entry(len(cur[i]), a, c, r["gold"])
            save("%s %d" % (v, k), sum(r["cont"][v][k]["correct"] for r in rec) / len(rec),
                 sum(r["cont"][v][k]["think_tokens"] for r in rec) / len(rec))
        if v == "wait":
            for r in rec:
                r["wait"] = r["cont"]["wait"]     # same key as the first run, for the analysis
            save("wait done", sum(r["wait"][args.waits]["correct"] for r in rec) / len(rec),
                 sum(r["wait"][args.waits]["think_tokens"] for r in rec) / len(rec))
    print("[%s shard %d] all done in %.0f min" % (short, args.shard, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
