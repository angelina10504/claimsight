# ClaimSight — Final Evaluation

**Motor insurance claim assessment | CSE3101 · Agentic AI · BML Munjal University**

> **Key finding:** The multi-agent assessment reduced payout error by **46.9%** and improved denied-line F1 from **0.7143 to 0.8750** on 17 paired held-out claims. These improvements came with approximately **2.45×** the estimated end-to-end tokens, lower fraud precision and a lower correct-decision rate.

## 1. Results at a glance

Formal evaluation: **14 November 2026** · Groq-hosted **GPT-OSS-20B** · **17 paired successful claims** out of 20 selected held-out synthetic claims.

| Metric | A — Single agent | B — Multi-agent | Finding |
| :--- | ---: | ---: | :--- |
| Payout mean absolute error (MAE) ↓ | ₹1,299.74 | **₹690.65** | 46.9% lower error |
| Line-item F1 ↑ | 0.7143 | **0.8750** | +0.1607 F1 |
| Coverage accuracy ↑ | 100% | 100% | Unchanged |
| Correct-decision rate ↑ | **88.24%** | 82.35% | Lower for B |
| Fraud precision ↑ | **100%** | 50% | Lower for B |
| Fraud recall ↑ | 50% | 50% | Unchanged |
| Escalation rate | 11.76% | 17.65% | More escalation with B |
| Mean recorded run time ↓ | 133.24 s | 128.80 s | Small observed difference |
| Mean end-to-end token estimate ↓ | **21,786** | 53,452 | B uses 2.45× |
| Mean assessment-only tokens ↓ | **7,564** | 39,230 | B uses 5.19× |

**Interpretation:** Multi-agent specialization improved line-level decisions and proposed settlement accuracy in this experiment, but did not improve every measure of decision quality. The single-agent baseline was substantially more token-efficient.

## 2. Experimental design

| Configuration | Assessment approach |
| :--- | :--- |
| **A — Single agent** | One LLM-based assessment agent receives deterministic tool findings in its prompt and produces an assessment decision. |
| **B — Multi-agent** | Independent Policy and Fraud Analysts execute asynchronously. The Assessment Lead combines their reports into a structured assessment decision. |

Both configurations share the ClaimFlow and deterministic settlement calculator. This compares assessment designs, not solely the number of agents: tool interaction and task guardrails differ as well.

The project contains 60 official synthetic claims, split into 20 development and 40 held-out claims. The reported final benchmark selected **20 held-out claims (CLM-5020 through CLM-5039)**. The headline comparison uses the 17 claims for which both configurations completed on GPT-OSS-20B. The three remaining claims were evaluated separately on GPT-OSS-120B; those results are not pooled into the 20B comparison.

Expected outcomes in the synthetic fixtures are used for scoring, not supplied to the assessment agents as answers.

## 3. What was measured?

| Metric | Meaning |
| :--- | :--- |
| Payout MAE | Mean absolute difference between the computed proposed settlement and the labelled expected payout; lower is better. Includes proposed settlements pending review, not actual bank payments. |
| Line-item F1 | Harmonic mean of precision and recall for identifying lines to deny (denied lines are the positive class). Wholly uncovered claims are excluded from this metric. |
| Coverage accuracy | Agreement with labelled coverage outcomes on the paired set. |
| Correct-decision rate | Agreement according to the harness's decision-scoring definition; escalation is tracked separately. |
| Fraud precision / recall | Fraction of flagged fraud cases that match fraud labels / fraction of labelled fraud cases detected. |
| Token usage | Provider-reported usage as a proxy for model cost. End-to-end estimates add shared mean intake usage to mean assessment usage. They exclude a complete ADK conversation's usage and are not a currency bill. |
| Run time | Recorded Flow invocation time, affected by saved intake reuse. It is not a guaranteed user-facing latency. |

## 4. Engineering lessons

- **Separate reasoning from financial arithmetic.** Agents decide coverage and admissible lines; Python computes the settlement and applies routing rules.
- **Retrieval is not enough.** A retrieved policy clause can exist yet be inapplicable to the specific insurance product. Later changes added clause-applicability checks.
- **Larger models are not automatically better.** A separate three-claim comparison showed changes in outcomes across model sizes; it is too small to establish a general model ranking.
- **Retries need meaningful validation.** Later tests exposed an out-of-period claim that an incomplete validator accepted. Deterministic date enforcement and safe escalation on recognized guardrail exhaustion address this failure path. Verification of positive coverage grants remains incomplete.

## 5. Limitations and reproducibility

- These are historical results for the build evaluated on 14 November 2026, not a fresh benchmark of the current deployment. Subsequent changes to retrieval, scope checks and safeguards have not been fully re-evaluated.
- The dataset is small and synthetic. It does not establish effectiveness on real insurance claims, production readiness or statistically significant comparative superiority.
- Excluding unsuccessful runs from paired quality scores can introduce selection bias. The multi-agent configuration completed 17/20 selected claims on 20B (85% completion); completion is not accuracy.
- The formal benchmark recorded direct tool calls, not MCP transport overhead.
- Current A/B retrieval chunking differs, so a new controlled comparison should align retrieval settings and rerun both designs on the same untouched evaluation population.
- Token totals are a cost proxy; no rupee API cost is reported.

## 6. Evidence and source code

- [Primary final-evaluation results (GPT-OSS-20B)](https://github.com/angelina10504/claimsight/blob/main/evaluation/runs/final-evaluation/results.json)
- [Separate GPT-OSS-120B supplement](https://github.com/angelina10504/claimsight/blob/main/evaluation/runs/final-evaluation-120b/results.json)
- [Evaluation harness and scoring](https://github.com/angelina10504/claimsight/blob/main/evaluation/evaluate_phase2.py)
- [Changes since the formal evaluation](https://github.com/angelina10504/claimsight/blob/main/docs/CHANGES_SINCE_EVAL.md)
- [System architecture](https://github.com/angelina10504/claimsight/blob/main/docs/ARCHITECTURE.md)
- [Deployed dashboard — recorded runs](https://claimsight-dashboard-788237411978.asia-south1.run.app/)

---

**Conclusion:** The experiment supports a qualified improvement in line-item F1 and payout error from specialization, with measurable trade-offs in token consumption, fraud precision and overall decision rate. The next step is a controlled evaluation of the updated build with consistent model, retrieval and input settings, explicit failure accounting, a larger independent dataset and human-reviewed outcomes.
