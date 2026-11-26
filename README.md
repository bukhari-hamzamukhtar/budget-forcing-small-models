# How Far Can Thinking Longer Go? Budget Forcing for Small Reasoning Models

NLP semester project. Syed Hamza Mukhtar Bukhari (2023682), Syed Ahmad Shah (2023667).

Paper: Muennighoff et al., *s1: Simple Test-Time Scaling*, 2025 ([arXiv](https://arxiv.org/abs/2501.19393), [code](https://github.com/simplescaling/s1)).

s1 showed that a 32B model gets better at competition maths when it is forced to think longer, using a trick called **budget forcing**:

- to cut thinking short, stop at a token budget, close the thinking and force an answer;
- to make it think longer, block the end of thinking and append "Wait", so the model checks its own work.

We test this on models 20 times smaller that run on free hardware (Kaggle's T4 GPUs), with no training, and we work on three limitations and open questions the paper itself lists.

## Summary

| question | what we did | answer |
|---|---|---|
| Does budget forcing work on a small model? | DeepSeek-R1-Distill-Qwen-1.5B, 200 MATH500 + 30 AIME problems | **Cutting short: yes**, smooth and predictable (74.5% down to 28%). **"Wait": no**, 74.5% to 71.5% with twice the thinking. |
| Paper's open question: does a model trained with reinforcement learning (RL) gain more from "Wait"? | Same test on DeepScaleR-1.5B, the same model plus RL training | **No.** It reaches the same accuracy with 21% less thinking, but "Wait" still costs accuracy (74.5% to 71.5%). |
| Paper's suggestion against loops: use other words than "Wait" | "Wait", then "Hmm", then "Alternatively" | **Same accuracy as "Wait"**, with 19% less thinking in total. |
| Paper's suggestion against loops: a repetition penalty | "Wait" with a frequency penalty of 0.3 | **Clearly worse**: 74.5% to 65%. Maths needs to repeat numbers and symbols. |
| Our idea: say "Wait" only when the model is unsure | Keep extending only while the model's confidence in its answer is below a threshold | **No gain** at any threshold (best 73.5%). But confidence is a **strong warning sign**: answers with confidence under 0.5 are right only 37% of the time, answers over 0.9 are right 97% of the time. |

**In one line:** for these small models, thinking time can be cut to save cost in a predictable way, but forcing more thinking does not make them more accurate, however it is done. Their own confidence tells you which answers to doubt, though extra thinking cannot fix them.

## 1. Budget forcing on R1-Distill-1.5B

Kaggle, 2 x T4. First 200 MATH500 problems (MATH500 is itself a random sample of MATH) and all 30 AIME 2024 problems. Thinking cap 6,144 tokens, up to 3 extensions and 8,192 tokens in total. 95% bootstrap intervals over problems. We ran this twice (versions 2 and 3 of the notebook) and report version 3. On MATH500 all budget results and the first two "Wait"s came out identical; after the third "Wait" one problem changed (72.0% then 71.5%), and on AIME one problem changed at the 6,144 cap (23.3% then 20%). These come from small rounding differences in half precision, so the setup is reproducible to within one problem.

![Accuracy against thinking length](results_r1/scaling.png)

**Cutting thinking short (MATH500, n=200):**

| thinking budget | mean thinking tokens | accuracy % [95% CI] |
|---|---|---|
| 256 | 256 | 28.0 [22.0, 34.0] |
| 512 | 512 | 46.0 [39.5, 52.5] |
| 1,024 | 985 | 63.0 [56.0, 69.0] |
| 2,048 | 1,635 | 70.5 [64.0, 76.5] |
| 4,096 | 2,466 | 73.5 [67.0, 79.5] |
| 6,144 (no cut) | 3,126 | **74.5** [68.5, 80.5] |

**Thinking longer with "Wait" (MATH500):**

| "Wait"s | mean thinking tokens | accuracy % [95% CI] | wrong to right | right to wrong | wrong to other wrong |
|---|---|---|---|---|---|
| 0 | 3,126 | **74.5** [68.5, 80.5] | | | |
| 1 | 4,419 | 73.0 [67.0, 79.0] | 2 | 5 | 5 |
| 2 | 5,736 | 72.0 [65.5, 78.0] | 0 | 2 | 4 |
| 3 | 6,858 | 71.5 [65.5, 77.5] | 2 | 3 | 4 |

**AIME 2024 (n=30):** 0% up to 512 tokens, 3.3% at 1,024, 6.7% at 2,048, 16.7% at 4,096 and 20% [6.7, 33.3] at 6,144. The model ends its thinking by itself on only 4 of 30 problems (it hits the cap on the rest), so "Wait" can only be tried on those 4, and it changes no answers.

**MATH500 by difficulty level** (accuracy %, 1 easiest, 5 hardest):

| level | n | 256 tokens | 1,024 | 6,144 | + 3 Waits |
|---|---|---|---|---|---|
| 1 | 21 | 48 | 81 | 86 | 81 |
| 2 | 44 | 43 | 86 | 89 | 86 |
| 3 | 41 | 41 | 83 | 83 | 83 |
| 4 | 44 | 11 | 55 | 70 | 61 |
| 5 | 50 | 10 | 26 | 54 | 54 |

- **Cutting the thinking short hurts a lot**, about 13 points per halving of the budget, mostly on hard problems (level 5: 54% to 10%). This half of budget forcing works as in the paper and gives clean control over cost against accuracy.
- **"Wait" does not help.** Three "Wait"s more than double the thinking and accuracy moves from 74.5% to 71.5%, inside the error bars. In the paper, "Wait" raised the 32B model's AIME 2024 score from about 50% to 57%.
- **After "Wait" the model mostly re-reads.** 188 of 200 answers stay the same after the first "Wait". Over three it fixes 4 answers and breaks 10, mostly on level 4 problems (70% to 61%): hard enough for the model to doubt itself, not easy enough for it to repair the work.

## 2. Experiment A: does RL training make "Wait" work? (the paper's open question)

The paper asks whether budget forcing extends better on a model trained with reinforcement learning. DeepScaleR-1.5B-Preview is exactly R1-Distill-1.5B plus RL training, so the two models differ only in that training.

![R1-Distill and DeepScaleR](results/models.png)

| MATH500 | R1-Distill-1.5B | DeepScaleR-1.5B (+ RL) |
|---|---|---|
| thinks by itself (mean tokens) | 3,126 | **2,455** |
| ends its thinking by itself | 68% | 86% |
| accuracy, no cut | 74.5% | 74.5% |
| accuracy, cut at 2,048 | 70.5% | 72.0% |
| accuracy, cut at 4,096 | 73.5% | 75.5% |
| + 3 "Wait"s | 71.5% | 71.5% |
| answers fixed / broken by the 3 "Wait"s | 4 / 10 | 4 / 10 |
| AIME 2024, no cut | 20% | 20% |

**Answer:** RL training made the model **more efficient** (the same accuracy with 21% less thinking, and a little better when cut to a medium budget, though within the error bars), but it did **not** make "Wait" useful. Both models lose 3 points and break more answers than they fix. At this size, RL teaches the model to stop at the right time, not to make good use of extra time.

## 3. Experiment B: other ways to make it think longer, and our "only when unsure" idea

The paper lists two limitations of forcing more thinking: the gains flatten out, and the model can fall into repetitive loops. It suggests, without testing them, rotating different words instead of "Wait" and using a repetition penalty. We tested both on R1-Distill, plus our own idea.

**Our idea, "only Wait when unsure":** our first experiment showed that "Wait" mostly breaks answers that were already right. So after each answer we read the model's **confidence**, the probability it gives to its own answer, and extend only while that is below a threshold. Confident answers are left alone. Because decoding is greedy, the extension a problem would get is the same whether or not we gate it, so every threshold (0.3 to 0.99) is computed from one run.

![Variants and gating](results/variants.png)

| MATH500, extend 3 times | accuracy | mean thinking tokens | fixed / broken |
|---|---|---|---|
| no extension | **74.5%** | 3,126 | |
| "Wait" (paper) | 71.5% | 6,858 | 4 / 10 |
| "Wait", "Hmm", "Alternatively" (paper's suggestion) | 72.0% | 5,562 | 4 / 9 |
| "Wait" + frequency penalty 0.3 (paper's suggestion) | 65.0% [58, 72] | 4,767 | 6 / 25 |
| "Wait" only when confidence < 0.3 (ours) | 72.5% | 3,488 (22% extended) | |
| rotating words only when confidence < 0.3 (ours) | 73.5% | 3,368 (22% extended) | |

**Is confidence a good warning sign?** Yes, a strong one:

![Confidence](results/confidence.png)

| confidence in the first answer | R1-Distill: problems, right | DeepScaleR: problems, right |
|---|---|---|
| under 0.5 | 68, **37%** | 55, **36%** |
| 0.5 to 0.9 | 54, 89% | 35, 69% |
| 0.9 to 0.99 | 72, **99%** | 96, **97%** |
| over 0.99 | 6, 83% | 14, 86% |

**What we found:**

- **Rotating words** gives the same accuracy as "Wait" with 19% less thinking in total (the model writes less after "Hmm" and "Alternatively"). It does not solve the problem.
- **The repetition penalty hurts badly** (74.5% to 65%, 25 answers broken). Maths has to repeat numbers, variables and symbols, so a penalty on repeating words damages correct work. This suggestion does not fit maths.
- **Gating by confidence keeps most of the cost saving but no extension beats no extension.** Gating protects the confident answers, as planned, but the unsure answers it extends are rarely fixed: the model cannot repair what it does not know.
- **The useful result is the confidence signal itself.** It comes for free with the answer and tells you which answers to distrust. If R1-Distill answers only when its confidence is at least 0.5, it answers 66% of the problems and gets 94% of those right (89% on 72.5% for DeepScaleR). That is a cheap way to know when to ask a bigger model or a person.

## Limitations

- 200 of the 500 MATH500 problems and only 30 AIME problems, so the AIME intervals are very wide. A first run on all 500 with an 8,192 / 12,288 cap was too slow on T4s (about 35 tokens per second per answer at long length) and was stopped after 8 hours.
- Greedy decoding only. The model card recommends sampling at temperature 0.6, which may loop less and give different results.
- A 6,144-token cap is below what the models need on AIME (most runs hit it), so AIME results are limited by the cap, not by "Wait".
- Two 1.5B models only. The paper's effect may appear between 1.5B and 32B; we could not test larger models on free GPUs.
- We did not fine-tune on s1K (the proposal's optional step).

## How we ran it

- **Models and decoding:** DeepSeek-R1-Distill-Qwen-1.5B and agentica-org/DeepScaleR-1.5B-Preview in half precision, greedy decoding, prompt "Please reason step by step, and put your final answer within \boxed{}".
- **One thinking run per question.** With greedy decoding, a run capped at B tokens is exactly the first B tokens of an uncapped run. So each question is thought through once (cap 6,144 tokens), and every budget (256 to 6,144) is read from that one trace by cutting it at B and forcing an answer. Extensions continue the same trace: each time the model ends its thinking we append the next word, up to 3 times and 8,192 thinking tokens in total, and force an answer after each step. Each variant starts again from the same base trace.
- **Forced answer:** end of thinking, then "The final answer is $\boxed{", up to 48 tokens. The same for every condition. **Confidence** is the probability of the answer tokens up to the closing brace.
- **Grading:** [Math-Verify](https://github.com/huggingface/Math-Verify), which checks that two answers are mathematically equal (for example 1/2 and 0.5).
- **Hardware:** Kaggle, 2 x T4 GPU, questions split across the two GPUs. Version 2 (section 1) took 105 minutes; version 3 (experiments A and B) took 4.7 hours. Results were saved after every stage.

## Files and how to run

- [budget_forcing.py](budget_forcing.py): the experiment (budgets, extensions, variants, confidence).
- [analyze_nlp.py](analyze_nlp.py): accuracy, intervals, fixed/broken answers, difficulty levels, variants, gating and confidence.
- [compare_nlp.py](compare_nlp.py): the comparison figures.
- [kaggle_cell.txt](kaggle_cell.txt): the Kaggle cell for each run.
- `results_r1/summary.json` (section 1 and experiment B), `results_dsr/summary.json` (experiment A) and `results/summary.json` (the earlier version 2 run): all the numbers above.
- [build_report.py](build_report.py) and [report_text.json](report_text.json): the PDF report.

On Kaggle (GPU T4 x2, internet on), attach `budget_forcing.py` and `analyze_nlp.py` as a dataset, paste the cell from `kaggle_cell.txt` and use "Save Version > Save & Run All".
