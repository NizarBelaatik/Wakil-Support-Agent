# Evaluation

`run_eval.py` runs the agent on the labeled set in `data/eval/tickets.jsonl` and writes `reports/latest.md`.

```bash
python eval/run_eval.py                                  # run full 150-ticket eval using .env LLM
python eval/run_eval.py --models qwen2.5:7b llama3.1:8b  # compare two models in one table
python eval/run_eval.py --save eval/reports/summary.json --dump-responses eval/reports/responses.jsonl
python eval/run_eval.py --ci-gate                        # offline replay check on ci_subset.jsonl
```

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
