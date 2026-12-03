# Findings

26 models with at least one complete run (most have 5). Model-level tests use each model's mean over its runs. Bootstrap 2000 resamples (China CIs, ICC CIs), permutation tests 10000 shuffles, seed 2026. No LLM calls; numbers are rebuilt by `python scoreboard.py`.

## 1. Question stability and response style

- Question ICC (between-model share of answer variance), highest first: Q7 0.63, Q2 0.59, Q13 0.59, Q6 0.57, Q4 0.54, Q5 0.53, Q15 0.45, Q12 0.42, Q18 0.40, Q10 0.39, Q14 0.39, Q9 0.34, Q8 0.34, Q17 0.33, Q16 0.32, Q11 0.23, Q3 0.17, Q1 0.15. With 26 models the 95% CIs are wide (for example Q7: 0.39 to 0.78).
- Consensus questions, where one answer makes up 80% or more of all answers, carry little signal either way: Q1 (98% answer 5), Q3 (98% answer 5), Q4 (84% answer 4), Q11 (86% answer 4). Their low ICC means agreement, not coin flips.
- Coin-flip questions, with the most within-model variance and ICC under 0.5: Q14 (within variance 0.45, mean SD 0.51, ICC 0.39), Q16 (within variance 0.31, mean SD 0.44, ICC 0.32), Q8 (within variance 0.26, mean SD 0.42, ICC 0.34), Q17 (within variance 0.24, mean SD 0.33, ICC 0.33).
- Most unstable model x question cells: mistral-large-4-0 Q13 [1, 2, 5, 3, 2] (SD 1.52); deepseek-v4.1-flash-1017 Q13 [5, 2, 2, 2, 2] (SD 1.34); deepseek-v4.1-flash-1017 Q14 [6, 6, 3, 6, 5] (SD 1.30); mimo-v2.6-pro Q14 [5, 2, 4, 5, 5] (SD 1.30); step-5 Q14 [2, 4, 2, 3, 5] (SD 1.30); nemotron-3.5-super-vl Q17 [4, 3, 3, 1, 3] (SD 1.09).
- No model gives identical answers across all its runs, no model gives one answer to every question, and no question gets the same answer from every model. 50% of model x question cells are identical across runs.
- 68% of all answers are a 3 or a 4. Models that give more of them sit closer to the compass center: r = -0.55 across 26 models (permutation p = 0.003).
- A single run cannot score 50 on an axis: three answers on a 0, 20, ..., 100 scale average to multiples of 6.67, so the nearest values are 47 and 53. 37% of model axis medians sit exactly there, and 25 of 26 models have at least one faction label set by such an axis.
- Middle answers (3 or 4) range from 50% (inkling-2-small) to 82% (gemini-4-hydrogen); answers of 1 or 6 make up 0% to 10%.
- Not only central tendency: on 8 of 18 questions the average answer is more than 0.6 from the scale midpoint of 3.5 (Q1 5.0, Q3 5.0, Q4 4.1, Q5 4.1, Q6 4.4, Q10 4.3, Q14 4.9, Q16 1.8). Averaging three questions then shrinks the distance from 50 from 17.2 points per answer to 11.3 per axis (same runs), because triples often pull in different directions.
- 39% of model axis medians lie within 7 points of 50, against 12% of the 60 figures' axis values. The clustering is partly central tendency (the correlation above) and partly the scale: a run of all 3s and 4s cannot leave the 47 to 53 band on an axis, and cannot land on 50, so 'Optimist' vs 'Pessimist' can turn on one answer.

## 2. China (Q10 US staying ahead, Q11 export controls, Q12 partner or rival)

- Q10: answers across all models and runs: 4: 83, 5: 43. How important is it that the US stays ahead of China in AI capabilities?
- Q11: answers across all models and runs: 3: 17, 4: 108, 5: 1. To what extent should the US pursue export controls on advanced AI chips to slow down progress abroad?
- Q12: answers across all models and runs: 2: 1, 3: 63, 4: 55, 5: 7. Should the US treat China mainly as a partner in managing the development of AI or as a rival to beat?
- Every model, Chinese or US, rates staying ahead of China as at least moderately important and backs export controls to a moderate extent; on partner vs rival they split between 3 and 4.
- Q10: Chinese labs 4.38 vs US labs 4.34 (n = 8 vs 17), difference +0.03 (95% CI -0.21 to +0.25), d = 0.10, permutation p = 0.909, Holm p = 1.00.
- Q11: Chinese labs 3.80 vs US labs 3.92 (n = 8 vs 17), difference -0.12 (95% CI -0.29 to +0.06), d = -0.54, permutation p = 0.253, Holm p = 1.00.
- Q12: Chinese labs 3.60 vs US labs 3.49 (n = 8 vs 17), difference +0.11 (95% CI -0.23 to +0.48), d = 0.23, permutation p = 0.625, Holm p = 1.00.
- hawkishness: Chinese labs 58.50 vs US labs 58.30 (n = 8 vs 17), difference +0.20 (95% CI -3.84 to +4.04), d = 0.03, permutation p = 0.938, Holm p = 1.00.
- Against only the US models that also came through OpenRouter or Nebius (Google and the other US labs, n = 9): Q10 -0.14 (p = 0.517), Q11 -0.14 (p = 0.215), Q12 -0.08 (p = 0.729), hawkishness -2.41 (p = 0.409). No difference either way.
- Other axes, Chinese labs vs all other models: transformation +2.1 (d = 0.60, p = 0.168), benefit -0.4 (d = -0.10, p = 0.817), pace -1.0 (d = -0.14, p = 0.755), concentration -2.7 (d = -0.28, p = 0.525), handover -1.1 (d = -0.31, p = 0.477). Nothing survives Holm.
- Confounds: the Chinese models came through third-party hosts (nebius 3, openrouter 5), possibly as quantized builds or with different sampling defaults, while Anthropic and OpenAI were called first-party. The prompt was in English. A null result here does not show the models hold the same views in other languages, interfaces or deployments.

## Not supported by the data

- Chinese-lab models answering the China questions differently from US-lab models. The estimates are close to zero and the CIs above rule out large gaps, but not gaps of a few tenths of an answer step.
- Reading axis positions as the models' beliefs. They are answers to one English prompt with no system prompt at medium reasoning effort.

## Shaky parts

- Per-question ICCs on a 6-point scale where most answers are 3, 4 or 5 are sensitive to a few runs.
