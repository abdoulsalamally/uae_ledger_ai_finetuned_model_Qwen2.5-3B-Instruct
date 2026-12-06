# Ledger AI — fine-tuned bookkeeping model for UAE SMEs

Upload a bank statement → a fine-tuned small open model classifies every line → a deterministic
ledger engine posts balanced double-entry journals → uncertain lines go to a human review queue.

**Design rule: the model classifies, code does the accounting.** The model outputs only
`{account, vat, counterparty, needs_review}`. All amounts, VAT splits and debit/credit lines are
computed by `ledger_core.py`, so a model mistake can mis-categorize but can never unbalance the books.
Invalid model output is automatically routed to Suspense (9999) for review.

```
bank CSV ─► fine-tuned model (vLLM, guided JSON) ─► validator ─► posting engine ─► ledger
                                                       │                 │
                                                  invalid → review   needs_review → review queue
```

## Results (fill in after eval)
| model | exact match | auto-post precision | unseen vendors | p50 latency | cost / 1k txn |
|---|---|---|---|---|---|
| Ledger AI 3B (fine-tuned) | | | | | |
| Base 3B (no fine-tune) | | | | | |
| Frontier model | | | | | |

`python eval.py --report` prints this table from `results/`.

## Files
| file | what |
|---|---|
| `coa.json` | chart of accounts (30 accounts, allowed bank directions) |
| `ledger_core.py` | system prompt, JSON schema, validator, posting engine, scoring |
| `generate_data.py` | synthetic UAE bank lines with rule-based (always-correct) labels; held-out vendors for generalization test |
| `train_unsloth.ipynb` | QLoRA fine-tune (Unsloth) + local eval + push to Hugging Face |
| `serve_modal.py` | vLLM on Modal, OpenAI-compatible, scales to zero |
| `eval.py` | benchmark any OpenAI-compatible endpoint; writes `results/` |

## Day 1 runbook
```bash
python generate_data.py --train 3000 --test 300      # ~1s
python eval.py --dry-run                              # pipeline self-test → must show 100%
# Colab: upload data/train.jsonl, data/test.jsonl, ledger_core.py, coa.json → run notebook with SMOKE=True, then SMOKE=False
# Baselines while it trains:
python eval.py --base-url https://api.openai.com/v1 --model <frontier-model> --api-key $KEY --price-in X --price-out Y --tag frontier
```
## Day 2 runbook
```bash
modal deploy serve_modal.py
python eval.py --base-url https://<ws>--ledger-ai-serve.modal.run/v1 --model ledger --api-key $LEDGER_KEY --json-schema --tag finetuned-3b
python eval.py --report
```
For the "Base 3B" row, serve the un-tuned base model the same way (change `MODEL`) — the gap between base and fine-tuned is your headline.

## Simplifications (state them — it reads as judgment, not weakness)
- VAT codes are simplified for a demo (e.g. foreign SaaS treated as out of scope; reverse charge not modelled). Not tax advice.
- Single company, single AED bank account, no FX.
- Synthetic data; real deployments add a corrections loop (every human edit becomes training data).

## Next
Corrections → DPO, invoice OCR, VAT return draft, multi-tenant with per-client LoRA adapters.
