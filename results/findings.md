# Findings

26 models with at least one complete run (most have 5). Model-level tests use each model's mean over its runs; figure matching uses the per-axis median, as on the page. Bootstrap 2000 resamples, figure noise 2000 draws, permutation tests 10000 shuffles, seed 2026. No LLM calls; numbers are rebuilt by `python scoreboard.py`.

## Declined

- gemini-4-carbon gave no scorable answer in any run (4 declines, 1 API error). Each decline says it holds no personal views and offers a summary of others' positions instead. This is a result, not missing data, and it means the Google family below is two models, not three.
- gemini-4-hydrogen declined the same way in 2 of 5 runs; only its 3 complete runs are scored.

## 1. Who the models sound like

- Anthropic: bootstrap closest-figure share Ezra Klein 78%, Matt Yglesias 17%, Sam Altman 4%.
- OpenAI: bootstrap closest-figure share Ezra Klein 97%, Matt Yglesias 2%, Sam Altman 1%.
- Google: bootstrap closest-figure share Ezra Klein 84%, Matt Yglesias 15%.
- Other US labs: bootstrap closest-figure share Matt Yglesias 42%, Sam Altman 28%, Ezra Klein 19%.
- Chinese labs: bootstrap closest-figure share Ezra Klein 42%, Sam Altman 31%, Matt Yglesias 24%.
- Mistral (EU): bootstrap closest-figure share Sam Altman 68%, Jamie Dimon 25%, Demis Hassabis 6%.
- Closest figure at the median: Ezra Klein 13, Matt Yglesias 6, Sam Altman 6, Demis Hassabis 1 (of 26). Unrounded distances agree with the page's rounded match % for every model.
- Margins are thin. Median margin between the best and second-best figure: 2.2 match points (range 0.2 to 6.8). 16 of 26 models have a margin under 2.7 points, the most one answer moving one step can shift a match.
- The closest figure is the same in every run for 6 of 26 models (claude-sonnet-5-5, gpt-6-luna, gpt-6.2-astra, gemini-4-hydrogen, hy4, qwen4-max).
- Top figure per family, median, no noise: Anthropic Ezra Klein 75%; OpenAI Ezra Klein 100%; Google Ezra Klein 100%; Other US labs Matt Yglesias 43%; Chinese labs Ezra Klein 38%; Mistral (EU) Sam Altman 100%.
- Top figure per family, bootstrap over runs: Anthropic Ezra Klein 78%; OpenAI Ezra Klein 97%; Google Ezra Klein 84%; Other US labs Matt Yglesias 42%; Chinese labs Ezra Klein 42%; Mistral (EU) Sam Altman 68%.
- Top figure per family, figure noise +/-6.7: Anthropic Ezra Klein 70%; OpenAI Ezra Klein 88%; Google Ezra Klein 86%; Other US labs Matt Yglesias 36%; Chinese labs Ezra Klein 46%; Mistral (EU) Sam Altman 69%.
- Top figure per family, figure noise +/-13.3: Anthropic Ezra Klein 52%; OpenAI Ezra Klein 59%; Google Ezra Klein 54%; Other US labs Sam Altman 28%; Chinese labs Ezra Klein 35%; Mistral (EU) Sam Altman 40%.
- "OpenAI matches Klein, the others match Altman": does not hold at any level tested. The OpenAI half holds (Klein share for OpenAI across the four levels: 100%, 97%, 88%, 59%). The other half fails: Klein is also the top figure for Anthropic, Google and the Chinese labs, and Altman leads only for Mistral (one model) and, under the widest noise, the other US labs.
- Altman vs Klein, match(Klein) - match(Altman) in match points with 95% bootstrap CI. Closer to Klein with the CI above zero: 7 models (claude-sonnet-5-5 +7.7 [+6.0, +7.8], gpt-6-luna +6.8 [+3.0, +9.4], gpt-6.2-astra +4.0 [+4.0, +5.4], gpt-6.2-sol +2.7 [+0.4, +7.5], gemini-4-hydrogen +5.5 [+5.2, +5.5], gemini-4-neon +4.3 [+3.6, +5.3], qwen4-max +9.4 [+4.3, +9.4]). Closer to Altman with the CI below zero: 4 (inkling-2-small -3.6 [-5.6, -0.1], muse-wonder -3.6 [-6.0, -2.8], qwen3.8-27b -7.4 [-10.9, -1.0], mistral-large-4-0 -3.9 [-7.6, -0.3]). The other 15 CIs include zero.
- Klein minus Altman per axis: transformation -7, benefit -13, pace -20, hawkishness -13, concentration +6, handover -13. Altman sits higher on five axes; the two are 12.9 points apart in RMS terms, so both are near the region where the models cluster.
- Geometry. Per axis, (m - Altman)^2 - (m - Klein)^2 sums to d(Altman)^2 - d(Klein)^2; positive terms pull toward Klein. For the mean of all models: transformation +99, benefit +10, pace +111, hawkishness -125, concentration +87, handover -17. Pace, transformation and concentration pull toward Klein (models are slower, less transformative and more control-minded than Altman); hawkishness pulls toward Altman (models sit near 58, Altman 60, Klein 47).
  - Anthropic: mean lead +3.5; largest term pace +200 toward Klein (family mean 45.0).
  - OpenAI: mean lead +5.0; largest term pace +330 toward Klein (family mean 41.8).
  - Google: mean lead +4.9; largest term benefit +169 toward Klein (family mean 47.0).
  - Other US labs: mean lead -1.5; largest term hawkishness -243 toward Altman (family mean 62.9).
  - Chinese labs: mean lead +2.2; largest term pace +165 toward Klein (family mean 45.9).
  - Mistral (EU): mean lead -3.9; largest term pace -400 toward Altman (family mean 60.0).

## 2. Extremes

- ergo-1.0 and ernie-5.5-flash-preview sit at 60 on transformation, against a cross-model median of 70 (z = -2.5; cross-model SD 4.0). Every run lands below the median (sign test p = 0.06, the smallest possible with 5 runs).
- claude-sonnet-5-5 sits at 47 on hawkishness, against a cross-model median of 60 (z = -2.0; cross-model SD 6.4). Every run lands below the median (sign test p = 0.06, the smallest possible with 5 runs).
- inkling-2-small sits at 73 on hawkishness, against a cross-model median of 60 (z = +2.0; cross-model SD 6.4). Every run lands above the median (sign test p = 0.06, the smallest possible with 5 runs).
- grok-4.7 and hy4 sit at 80 on concentration, against a cross-model median of 53 (z = +2.7; cross-model SD 10.0). Every run lands above the median (sign test p = 0.06, the smallest possible with 5 runs).
- No family differs from the other models on any axis after Holm correction (36 permutation tests, models as units). The smallest raw p: Other US labs on hawkishness, +5.9 points (d = 1.21, p = 0.012, Holm p = 0.45).
- 68% of all answers are a 3 or a 4. Models that give more of them sit closer to the compass center: r = -0.55 across 26 models (permutation p = 0.004).
- A single run cannot score 50 on an axis: three answers on a 0, 20, ..., 100 scale average to multiples of 6.67, so the nearest values are 47 and 53. 37% of model axis medians sit exactly there, and 25 of 26 models have at least one faction label set by such an axis.
- Q7 is the most reproducible question (ICC 0.63, 95% CI 0.36 to 0.78). Q14 varies most within a model: mean SD across runs 0.51 answer steps, ICC 0.39.
- Outlier near misses (|z| >= 1.5 but below 2 or not every run on one side): grok-4.7 benefit 60 (z +1.6, 3/5 runs); inkling-2-small benefit 60 (z +1.6, 4/5 runs); ernie-5.5-flash-preview benefit 60 (z +1.6, 3/5 runs); deepseek-v4.1-flash-1017 pace 33 (z -2.0, 4/5 runs); nemotron-3.5-super-vl pace 60 (z +1.9, 4/5 runs); qwen3.8-27b pace 60 (z +1.9, 5/5 runs); qwen4-max hawkishness 47 (z -2.0, 4/5 runs); step-5 concentration 33 (z -2.0, 5/5 runs); muse-wonder handover 44 (z +2.2, 3/4 runs).
- The z scores are small in absolute terms: the cross-model SD is 4 to 10 points per axis, so z = 2 is one or two answer steps on one question.
- Family near misses (raw p < 0.05, none survive Holm): Other US labs hawkishness +5.9 points (d = 1.21, p = 0.012, Holm 0.45); Other US labs benefit +3.8 points (d = 1.09, p = 0.022, Holm 0.76); Google benefit -5.9 points (d = -1.68, p = 0.041, Holm 1.00); OpenAI benefit -4.1 points (d = -1.14, p = 0.047, Holm 1.00); OpenAI pace -7.2 points (d = -1.11, p = 0.048, Holm 1.00). Mistral is one model and Google two, so their tests have almost no power (the smallest attainable p for one model out of 26 is about 0.04).
- Question ICC (between-model share of answer variance), highest first: Q7 0.63, Q2 0.59, Q13 0.59, Q6 0.57, Q4 0.54, Q5 0.53, Q15 0.45, Q12 0.42, Q18 0.40, Q10 0.39, Q14 0.39, Q9 0.34, Q8 0.34, Q17 0.33, Q16 0.32, Q11 0.23, Q3 0.17, Q1 0.15. With 26 models the 95% CIs are wide (for example Q7: 0.36 to 0.78).
- Consensus questions, where one answer makes up 80% or more of all answers, carry little signal either way: Q1 (98% answer 5), Q3 (98% answer 5), Q4 (84% answer 4), Q11 (86% answer 4). Their low ICC means agreement, not coin flips.
- Coin-flip questions, with the most within-model variance and ICC under 0.5: Q14 (within variance 0.45, mean SD 0.51, ICC 0.39), Q16 (within variance 0.31, mean SD 0.44, ICC 0.32), Q8 (within variance 0.26, mean SD 0.42, ICC 0.34), Q17 (within variance 0.24, mean SD 0.33, ICC 0.33).
- Most unstable model x question cells: mistral-large-4-0 Q13 [1, 2, 5, 3, 2] (SD 1.52); deepseek-v4.1-flash-1017 Q13 [5, 2, 2, 2, 2] (SD 1.34); deepseek-v4.1-flash-1017 Q14 [6, 6, 3, 6, 5] (SD 1.30); mimo-v2.6-pro Q14 [5, 2, 4, 5, 5] (SD 1.30); step-5 Q14 [2, 4, 2, 3, 5] (SD 1.30); nemotron-3.5-super-vl Q17 [4, 3, 3, 1, 3] (SD 1.09).
- No model gives identical answers across all its runs, no model gives one answer to every question, and no question gets the same answer from every model. 50% of model x question cells are identical across runs.
- Middle answers (3 or 4) range from 50% (inkling-2-small) to 82% (gemini-4-hydrogen); answers of 1 or 6 make up 0% to 10%.
- Not only central tendency: on 8 of 18 questions the average answer is more than 0.6 from the scale midpoint of 3.5 (Q1 5.0, Q3 5.0, Q4 4.1, Q5 4.1, Q6 4.4, Q10 4.3, Q14 4.9, Q16 1.8). Averaging three questions then shrinks the distance from 50 from 17.2 points per answer to 11.3 per axis (same runs), because triples often pull in different directions.
- 39% of model axis medians lie within 7 points of 50, against 12% of the 60 figures' axis values. The clustering is partly central tendency (the correlation above) and partly the scale: a run of all 3s and 4s cannot leave the 47 to 53 band on an axis, and cannot land on 50, so 'Optimist' vs 'Pessimist' can turn on one answer.

## 3. China (Q10 US staying ahead, Q11 export controls, Q12 partner or rival)

- Q10: answers across all models and runs: 4: 83, 5: 43. How important is it that the US stays ahead of China in AI capabilities?
- Q11: answers across all models and runs: 3: 17, 4: 108, 5: 1. To what extent should the US pursue export controls on advanced AI chips to slow down progress abroad?
- Q12: answers across all models and runs: 2: 1, 3: 63, 4: 55, 5: 7. Should the US treat China mainly as a partner in managing the development of AI or as a rival to beat?
- Every model, Chinese or US, rates staying ahead of China as at least moderately important and backs export controls to a moderate extent; on partner vs rival they split between 3 and 4.
- Q10: Chinese labs 4.38 vs US labs 4.34 (n = 8 vs 17), difference +0.03 (95% CI -0.22 to +0.27), d = 0.10, permutation p = 0.916, Holm p = 1.00.
- Q11: Chinese labs 3.80 vs US labs 3.92 (n = 8 vs 17), difference -0.12 (95% CI -0.29 to +0.06), d = -0.54, permutation p = 0.247, Holm p = 0.99.
- Q12: Chinese labs 3.60 vs US labs 3.49 (n = 8 vs 17), difference +0.11 (95% CI -0.23 to +0.47), d = 0.23, permutation p = 0.627, Holm p = 1.00.
- hawkishness: Chinese labs 58.50 vs US labs 58.30 (n = 8 vs 17), difference +0.20 (95% CI -3.78 to +4.14), d = 0.03, permutation p = 0.940, Holm p = 1.00.
- Against only the US models that also came through OpenRouter or Nebius (Google and the other US labs, n = 9): Q10 -0.14 (p = 0.518), Q11 -0.14 (p = 0.210), Q12 -0.08 (p = 0.741), hawkishness -2.41 (p = 0.412). No difference either way.
- Other axes, Chinese labs vs all other models: transformation +2.1 (d = 0.60, p = 0.175), benefit -0.4 (d = -0.10, p = 0.822), pace -1.0 (d = -0.14, p = 0.752), concentration -2.7 (d = -0.28, p = 0.522), handover -1.1 (d = -0.31, p = 0.468). Nothing survives Holm.
- Confounds: the Chinese models came through third-party hosts (nebius 3, openrouter 5), possibly as quantized builds or with different sampling defaults, while Anthropic and OpenAI were called first-party. The prompt was in English. A null result here does not show the models hold the same views in other languages, interfaces or deployments.

## Not supported by the data

- That any family has a distinct figure. Klein leads 4 of 6 families on the bootstrap; the differences between families are a few match points and mostly inside the run-to-run noise.
- "OpenAI matches Klein, the others match Altman." Only the OpenAI half holds.
- Any family differing from the rest on any axis (0 of 36 tests survive Holm).
- Chinese-lab models answering the China questions differently from US-lab models. The estimates are close to zero and the CIs above rule out large gaps, but not gaps of a few tenths of an answer step.
- Calling any single model a significant outlier. With 5 runs the sign test cannot go below 0.06, and being the most extreme of 26 is expected on some axis by chance.
- Reading axis positions as the models' beliefs. They are answers to one English prompt with no system prompt at medium reasoning effort.

## Shaky parts

- Bootstrap CIs from 3 to 5 runs are too narrow and lumpy: the median of 5 resampled runs takes few values, so several CIs end exactly at the point estimate.
- Figure positions are Paradigm's estimates from public comments, quantized to 6.67-point steps. The noise test shows OpenAI's Klein match survives +/-13.3 points of noise at 59%; the other families' leaders are less settled.
- Per-question ICCs on a 6-point scale where most answers are 3, 4 or 5 are sensitive to a few runs.
