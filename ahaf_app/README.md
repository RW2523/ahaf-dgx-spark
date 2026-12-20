# AHAF test bench

A web application around the AHAF multi-agent reference implementation (`../ahaf_src/ahaf_multiagent`,
unmodified). Every result in the browser is computed by that package.

    ./run.sh            # then open http://127.0.0.1:8765
    ./run.sh 9000       # another port

Needs Python 3.10+ with the package requirements plus `fastapi` and `uvicorn`.

| Tab | What it does | Code it calls |
|---|---|---|
| Run a request | One request through the eight stages on editable claims and knowledge base; 7 scenarios | `AHAFPipeline.run` |
| Free-text check | Sentences of pasted answers checked against a pasted context | `ahaf.text_eval.TextEvaluator` |
| Ledger audit | All blocks, re-verification, tampering (edit, edit + re-hash, delete), export | `Ledger.verify_chain` |
| Simulation | Single vs multi-agent Monte Carlo with adjustable probabilities | `simulate.run` |
| Reproduced results | The five-step run on this machine against the Windows log | `data/results.json` |
| Unit tests | Runs the package's pytest suite | `pytest tests` |

`build_results.py <windows log>` rebuilds `data/results.json` from `../ahaf_src/run_out`.
The server listens on 127.0.0.1 only and keeps the ledger in memory (it is cleared on restart).

## Public static build

`python3 build_static.py` writes `../ahaf_site`: the same page plus `py.zip` (core.py, the `ahaf` package, `simulate.py`,
the tests and `data/results.json`). With no server to answer `/api/health`, the page starts `worker.js`, which runs
the same Python code in the visitor's browser under Pyodide. Each visitor has a private in-memory ledger.
The unit tests take about three minutes there.
