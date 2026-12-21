# Can a small change to the language encoder anticipate NOAA misses?

A six-hour reading was available alongside NBM guidance and a witnessed discussion for 2,181 of the 2,304 scheduled held-out airport times. Both text models used the same 2,048 training and 2,048 development cases. Each read the first available discussion passage and predicted a signed adjustment to the published temperature. Neither saw the weather sensors.

| Six-hour method | Mean absolute error | ≥2°C event Brier score |
|---|---:|---:|
| Published NBM and training event rate | 0.98217°C | 0.11149 |
| Frozen MiniLM and trained linear head | 0.97419°C | 0.11288 |
| Last-layer rank-four LoRA and the same head | 0.97390°C | 0.11288 |

The adapted model reduced NBM’s average miss by 0.00827°C on this sample. Its advantage over the frozen encoder was 0.00029°C. The paired calendar-week 95% interval for adapted minus frozen error ran from −0.00202 to +0.00141°C. These records support very little incremental value from last-layer adaptation under this training budget.

Both fitted event calibrators chose zero slope on development data and gave roughly 16.83% to every test case. The measured event frequency was 12.75%. Their Brier scores trailed the simple training-rate estimate. This text-only probe did not discriminate risky cases after calibration.

The frozen and adapted arms trained 770 and 6,914 parameters respectively. Prefix states were cached in float16 and cast to float32 for both heads. The experiment took 43 seconds on an RTX 2080 Max-Q with the base weights already present. [Protocol](lora_protocol.md) · [Scores, coverage and uncertainty](lora_scores.json) · [All paired cases](lora_cases.csv.gz) · [Reproduction code](../adaptation.py)
