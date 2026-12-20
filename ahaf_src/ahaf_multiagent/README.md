# AHAF multi-agent reference implementation and tests (Fig. 6)

This is executable code for the multi-agent configuration of the AI Hallucination Assurance Framework (AHAF),
plus a test suite for it. In that configuration, stages 1–3 run once, stages 4–7 are each carried out by *n*
agents, and every record is written to a single hash-chained ledger. Setting *n* = 1 gives the single-agent
flow of Fig. 5.

## Run

```bash
pip install -r requirements.txt        # cryptography, pytest
python -m pytest -q tests              # 61 tests
python demo.py                         # one request, n = 3, prints the ledger
python demo.py --n 1                   # same request, single-agent flow
python demo.py --export ledger.json    # also write decision + ledger as JSON
python simulate.py                     # Monte Carlo: n = 1, 3, 5 (about 45 s)
```

Requires Python 3.10+.

## Where the paper maps into the code

| Paper (Section V-C, Fig. 6) | Code |
|---|---|
| Stage 1 Requester: use case, risk, purpose | `records.Request` |
| Stage 2 Context validation: risk classification, source checks | `grounding.ContextValidator` (high-risk terms; untrusted sources dropped) |
| Stage 3 Grounding: one grounded context for every generator | `grounding.GroundingLayer.ground()` |
| Stage 4 *n* independent models | `agents.Generator` protocol; `ScriptedGenerator`, `NoisyGenerator`, `CallableGenerator` (wrap a real LLM) |
| Stage 5 every evaluator assesses every response (*n* × *n*), claim-level verdicts, HRS per response | `agents.Evaluator` (families `exact`, `normalized`, `token`); `AHAFPipeline.run()` |
| HRS = 0.40G + 0.30F + 0.20Q + 0.10C (Eq. 8), Table VI bands | `hrs.hrs()`, `hrs.risk_level()` |
| Robust aggregate (median), lowest aggregated HRS selected, disagreements flagged | `AHAFPipeline.run()`, `_flag_disagreements()` |
| Stage 6 signed approve/reject votes, *k*-of-*n* quorum rising with the risk band, dissent recorded | `agents.PolicyApprover`, `pipeline.QuorumPolicy`, `DECISION` record |
| Table VI: Critical → block and regenerate; Unacceptable → block, escalate, record exception | `Status.BLOCKED_REGENERATE`, `Status.BLOCKED_ESCALATED`, `EXCEPTION` record |
| Stage 7 independent re-check and audit, signed attestations | `agents.Verifier`; `Status.RELEASE_REVOKED` if a majority do not confirm |
| Stage 8 single permissioned ledger, each block holds the previous block's hash | `ledger.Ledger` (SHA-256 chain, Ed25519 signatures, registered agents only) |
| A claim whose status is missing is treated as unverified (Section V-B) | `pipeline.claim_status_from_ledger()` |

**Default quorum** (configurable with `QuorumPolicy`):

| Risk band | Default rule |
|---|---|
| Low | one approval |
| Moderate and High | a majority |
| Critical | blocked for regeneration |
| Unacceptable | blocked and escalated |

A request classed as high risk in stage 2 needs at least a majority of approvals, whatever its band.

## What the tests check

| File | Checks |
|---|---|
| `test_hrs.py` | Eq. (8) weights; Table VI band boundaries; HRS cannot exceed 70 with claim-level components (see findings) |
| `test_flow.py` | Untrusted sources are dropped; all generators receive the same context; *n*² evaluations for *n* = 1, 2, 3; G, F, Q and C computed correctly; the median ignores one faulty evaluator; the lowest-HRS response is selected; cross-model disagreement is flagged; evaluator families must differ |
| `test_approval_verification.py` | Quorum per band; dissent recorded; rejection when the quorum is not reached; high-risk minimum quorum; Critical blocked; Unacceptable escalated; attestations signed; verifier objections raise an exception, and a majority of objections revokes the release |
| `test_ledger.py` | All record types land in one chain; several requests share one ledger; detection of edited payloads, re-hashed blocks, and deleted or reordered blocks; only registered agents with valid signatures can write; missing claim status reads as UNVERIFIED; *n* = 1 reproduces the Fig. 5 flow; the multi-agent flow recovers a request on which the single agent fails |

## Simulation (synthetic, not an empirical result)

The simulation used 400 requests per row, `--seed 1`. Detector misses: a contradicted claim is judged
supported with probability 0.30.

| Scenario | n | Released | Released with a false claim | Evaluations/request |
|---|---|---|---|---|
| Independent detector misses | 1 | 0.640 | 0.168 | 1 |
| | 3 | 0.882 | 0.030 | 9 |
| | 5 | 0.958 | 0.005 | 25 |
| Correlated detector misses | 1 | 0.730 | 0.258 | 1 |
| | 3 | 0.935 | 0.083 | 9 |
| | 5 | 0.975 | 0.022 | 25 |
| Shared knowledge-base error | 1 | 0.647 | 0.647 | 1 |
| | 3 | 0.882 | 0.882 | 9 |
| | 5 | 0.955 | 0.955 | 25 |

These rows reproduce the qualitative claims in the paper:

- More agents lower the rate of wrong releases and raise availability.
- The gain shrinks when detectors share blind spots, which is why the paper requires diversity.
- The evaluation cost grows with *n*².
- An error that is in the knowledge base itself passes every check whatever *n* is, so it has to be
  fixed in the grounding layer.

## Findings for the paper

1. **The Unacceptable band cannot be reached with claim-level components.**
   - G and F are shares of the same claims (NO COVERAGE and CONTRADICT), so G + F ≤ 100. That gives
     0.40G + 0.30F ≤ 40, and the HRS is at most 40 + 20 + 10 = 70.
   - The Unacceptable band (81–100) can therefore be reached only when F comes from the response-level
     detector fallback. Critical (61–80) needs reasoning errors (Q).
   - `test_claim_level_hrs_cannot_exceed_70` documents this. Consider rescaling the components or the band
     limits during calibration.
2. **The Critical band has two rules in the paper.** Section V-C gives "unanimity or escalation" for the
   Critical band, while Table VI says "Block; regenerate". The code follows Table VI by default; set
   `QuorumPolicy().rules[RiskLevel.CRITICAL] = "all"` to require unanimity instead.

## Limits of this implementation

- **Approvers:** `PolicyApprover` is an automated stand-in. In AHAF, approvers are accountable people
  (Table V), and their decisions would enter the ledger as signed `VOTE` records in the same way.
- **The "blockchain":** it is a single-node, permissioned hash chain with Ed25519-signed records. It shows
  tamper evidence and signer accountability, but it is not a distributed ledger with replicated consensus.
  For that, back `Ledger.append()` with a permissioned platform such as Hyperledger Fabric.
- **Evaluators:** they check atomic (subject, attribute, value) claims against the grounded context. With a
  real LLM, `CallableGenerator` must also extract atomic claims from the answer, and the validated detectors
  from Stage A (MiniCheck, SummaC, UQLM non-contradiction) can be wrapped as additional evaluator families.

## Kaggle RAG dataset run

`experiments/kaggle_rag/` runs the package on the Kaggle *LLM RAG Hallucination Dataset* (30,000 rows, CC0).
`REPORT.md` there has the results and compares them with the dataset's Kaggle notebooks and with the Axis
Intelligence hallucination statistics.

```bash
pip install pandas scikit-learn
python experiments/kaggle_rag/run_kaggle.py --csv RAG_Context_Adherence_And_Hallucination_Benchmark.csv \
       --out experiments/kaggle_rag/results          # about 7 minutes
python experiments/kaggle_rag/make_report.py
```

## Improvements (see CORRECTIONS.md)

- `ahaf/calibration.py`: HRS weight fitting and data-driven band limits (Section V-E-2); `AHAFConfig(bands=...)`.
- `ahaf/text_eval.py`: template-free sentence claims and model-free evaluator families (number, entity, overlap).
- `ahaf/detectors.py`: plug-in for validated detectors (MiniCheck, SummaC, Ollama judge) as evaluator families.
- `experiments/ragtruth/run_ragtruth.py`: real-data test on RAGTruth (six LLMs per source), about 40 s with the
  model-free evaluators.

```bash
git clone https://github.com/ParticleMedia/RAGTruth
python experiments/ragtruth/run_ragtruth.py --data RAGTruth/dataset
```

## Real-time detector selection for the single-agent fast path (`ahaf/selector.py`)

Non-critical requests (Low/Moderate risk at stages 1–2) can be released by one detector that is chosen and
recalibrated continuously; critical requests always take the full path.

* Per operating context (e.g. domain × generator model) the selector keeps a window of the 300 most recent
  **unbiased** full-review labels: a random audit sample (20%) plus every request reviewed while the fast path is closed.
  All candidates are scored in shadow on these requests.
* After every label: AUROC of each candidate; floor 0.65; a challenger replaces the champion only if it is ≥ 0.02
  better and the paired-bootstrap 95% lower bound of the gain is > 0; threshold = largest score whose one-sided 95%
  Clopper–Pearson upper bound of the hallucinated share among would-be releases is ≤ the target (5%), with ≥ 30 support.
* Label-free guards every 5 requests (after 20): KS test of live scores vs. scores at promotion, and a one-sided
  binomial test of the live release rate. p < 0.001 suspends the champion and closes the fast path.
* New detectors can be registered at run time (`add_candidate`). Every promotion, switch, suspension and
  recalibration is a signed ledger record with the AUROCs, threshold and SHA-256 of the label window.

```python
from ahaf import DetectorSelector, SelectorConfig
sel = DetectorSelector({"minicheck": minicheck_risk, "summac": summac_risk}, SelectorConfig(target_rate=0.05),
                       ledger, governance_identity)
r = sel.route(("finance", "gpt-4o"), answer, context, critical=False)
if r.path == "fast": release(answer)
else: label = full_review(answer)              # AHAF full path
if r.unbiased: sel.feedback(key, sel.score_all(answer, context), label)
```

Experiments
* `experiments/selector_sim/run_sim.py` — controlled stream (detectors of known AUROC, a degradation, a new detector),
  10 seeds → `results.json`, traces for Fig. 14.
* `experiments/ragtruth/score_candidates.py` then `replay_selector.py` — all 17,790 RAGTruth answers replayed as a
  stream, with and without a detector fault → `results/selector_replay.json`.
* Tests: `tests/test_selector.py`.
