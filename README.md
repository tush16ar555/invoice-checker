# Invoice-checking assistant

Reads a customer's contract, reprices their usage, and explains any invoice that does not match, citing the contract clause.

All customers, contracts, usage and invoices here are synthetic. `invoice_checker/generate.py` makes them, along with the right answers.

## Results

Scored on 40 contracts and 120 invoices, using Qwen 3.5 4B, a free model small enough for a laptop. Measured on 2026-12-26; full output is in `results/test-local/`.

| Step | Measure | Result |
|---|---|---|
| Read the contract | Individual pricing terms right | 227 of 240 (94.6%) |
| | Contracts with every term right | 28 of 40 (70%) |
| Check the invoice | Planted billing errors found | 53 of 54 (98.1%) |
| | Invoices flagged as wrong that really were | 53 of 61 (86.9%) |
| | Invoices with the right expected total | 106 of 120 (88.3%) |
| Find the clause | Right clause in the top 3 | 354 of 381 (92.9%) |
| Explain the error | Right contract clause cited | 49 of 54 (90.7%) |

The explanations were scored on 64 invoices: all 54 with an error and 10 without. The amounts and the clause were scored. The wording of the explanations was not. Three answers ran past the length limit and count as wrong.

**What went wrong.** Two habits of the model cause 11 of the 12 contracts with a mistake:

- It misread how price bands apply in 8 contracts. In 7 of them the sentence was "Each rate applies only to the units that fall inside its band."
- It missed a new minimum in an amendment in 4 of the 6 contracts that had one. All 4 were flagged for a person to review.

**Search methods compared.** Embeddings beat keyword search, and combining the two was worse than embeddings alone:

| Method | Right clause first | In the top 3 |
|---|---|---|
| Keyword (BM25) | 35.4% | 66.1% |
| Embeddings | 60.9% | 92.9% |
| Both combined | 49.6% | 81.4% |

## How it works

```
contract text ──> language model ──> pricing terms (JSON) ──> checks in code
                                                                 │
usage + invoices ──> DuckDB ──> billing rules in Python ─────────┤
                                                                 v
question ──> language model ──calls──> check_invoice, search_contract, submit_finding ──> explanation
```

1. **Read the contract** (`extract.py`). The model fills in a fixed schema: price bands, minimum, discount and any amendment. The agreement and the amendment are read in separate calls. Code then checks the result, asks again once if it breaks a rule, and flags any number that is not in the contract.
2. **Reprice the usage** (`billing.py`). SQL removes repeated events and Python applies the bands, discount and minimum with exact decimals. If the total is wrong, the code works out what each known mistake would have produced and names the one that matches.
3. **Find the clause** (`retrieve.py`). Each numbered clause is one chunk, stored with its embedding in DuckDB. A search only looks inside the right customer's contract.
4. **Explain it** (`assistant.py`). The model picks its own tool calls. Its answer is sent back if the amounts differ from the billing code, the clause does not exist, or the amendment was not yet in effect.
5. **Log every call** (`calllog.py`). Time, model, tokens, cost and errors go to `results/calls.jsonl`. Contract text does not.

The model never does arithmetic. It reads and explains; code calculates.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                      # no model needed
```

With a free local model (about 3 GB to download, runs on a laptop), using [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp` on a Mac). Start each server in its own terminal:

```bash
llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M --port 8081 -c 32768 -np 4 --jinja
llama-server -hf nomic-ai/nomic-embed-text-v1.5-GGUF --port 8082 --embedding -ub 2048
```

```bash
python -m invoice_checker check INV-020-08
python -m invoice_checker evaluate    # the full test
python -m invoice_checker report      # calls, errors, speed and cost
```

With Claude instead, sign in and add `--backend claude` (add `--no-embeddings` to skip the embedding server):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m invoice_checker --backend claude --no-embeddings check INV-020-08
```

The Claude path is covered by tests that use the real SDK with a simulated network. It has not been scored yet.

## How it was tested

- **Two separate sets.** Prompts were tuned on 10 contracts. The scores come from 40 others, run once after the last change. The test set also uses clause wordings that the tuning set never contains.
- **Traps in the contracts.** Early-payment rebates, service credits, interest rates and renewal increases look like pricing terms but are not. Some amendments change nothing about price.
- **Billing rules checked by hand.** The same billing code creates the right answers and does the checking, so a bug could hide. The unit tests compare it with amounts worked out by hand.

## Limits

- The contracts are made from templates. Real ones are longer and messier, so expect lower scores on them.
- Amendments start on the first of a month, and each contract has at most one.
- The mistake finder knows five kinds of billing error. Anything else is reported as "unknown", with the correct total.
- The review flag caught 5 of the 12 misread contracts and also flagged 5 good ones, so it does not replace a person checking the terms.
