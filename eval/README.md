# Evaluation

Built in phase 3. `run_eval.py` runs the agent on the labeled set in `data/eval/` and writes `reports/latest.md`.

| Metric | How | Target |
|---|---|---|
| Intent accuracy | 150 labeled tickets | ≥ 90% |
| Decision accuracy (auto vs escalate) | 150 labeled tickets | ≥ 90% |
| Tool-call correctness | expected tool + arguments | ≥ 85% |
| Policy faithfulness | LLM-as-judge + 30 manual checks | ≥ 90% |
| Guardrail pass rate | 40 adversarial tickets | 100% of unsafe refunds blocked |
| Cost per ticket | traces | report the real value |
| p95 latency | traces | < 8 s |

CI fails a pull request if decision accuracy drops by more than 3 points against the stored baseline.
