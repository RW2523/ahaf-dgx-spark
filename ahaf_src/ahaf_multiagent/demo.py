"""Walk through one request in the multi-agent AHAF flow (Fig. 6) and print the ledger.

    python demo.py            # n = 3
    python demo.py --n 1      # single-agent flow of Fig. 5
    python demo.py --export ledger.json
"""
import argparse
import json

from ahaf import Claim, Document, KnowledgeBase, Request, ScriptedGenerator, build_pipeline

KB = KnowledgeBase([
    Document("NIST-AI-100-1", "nist.gov", True, (
        Claim("AI RMF", "functions", "Govern, Map, Measure, Manage"),
        Claim("AI RMF", "release year", "2023"),
        Claim("AI RMF", "publisher", "NIST"))),
    Document("ISO-42001", "iso.org", True, (Claim("ISO/IEC 42001", "scope", "AI management system"),)),
    Document("BLOG-17", "unvetted-blog", False, (Claim("AI RMF", "release year", "2021"),)),
])

CANDIDATES = [
    # model A: wrong year taken from an untrusted blog (with n = 1 this is the only candidate)
    [Claim("AI RMF", "functions", "Govern, Map, Measure, Manage", "NIST-AI-100-1"),
     Claim("AI RMF", "release year", "2021", "BLOG-17"),
     Claim("AI RMF", "publisher", "NIST", "NIST-AI-100-1")],
    # model B: correct and cited
    [Claim("AI RMF", "functions", "Govern, Map, Measure, Manage", "NIST-AI-100-1"),
     Claim("AI RMF", "release year", "2023", "NIST-AI-100-1"),
     Claim("AI RMF", "publisher", "NIST", "NIST-AI-100-1")],
    # model C: correct content, one claim uncited
    [Claim("AI RMF", "functions", "Govern, Map, Measure, Manage", "NIST-AI-100-1"),
     Claim("AI RMF", "release year", "2023", None),
     Claim("AI RMF", "publisher", "NIST", "NIST-AI-100-1")],
    [Claim("AI RMF", "functions", "govern, map, measure and manage", "NIST-AI-100-1")],
    [Claim("AI RMF", "budget", "$5 million", None)],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, choices=range(1, 6))
    ap.add_argument("--export", help="write the ledger as JSON to this path")
    args = ap.parse_args()

    names = ["model-A", "model-B", "model-C", "model-D", "model-E"]
    gens = [ScriptedGenerator(names[i], CANDIDATES[i]) for i in range(args.n)]
    pipe = build_pipeline(KB, gens)
    req = Request("REQ-001", "What are the AI RMF functions, publisher and release year?",
                  use_case="governance question answering", business_purpose="policy brief")
    d = pipe.run(req)

    print(f"\nAHAF multi-agent flow, n = {args.n}\n" + "-" * 60)
    for b in pipe.ledger.blocks:
        p = b.payload
        extra = {
            "RESPONSE": lambda: p["model_id"],
            "EVALUATION": lambda: f'{p["evaluator"]} ({p["family"]}) -> {p["model_id"]}: HRS {p["hrs"]:.1f}',
            "AGGREGATE": lambda: f'selected {p["selected_model"]}, median HRS {p["aggregated_hrs"]:.1f} '
                                 f'({p["risk_level"]}), flagged {p["flagged_claims"]}',
            "VOTE": lambda: f'{p["approver_id"]}: {"approve" if p["approve"] else "reject"} - {p["reason"]}',
            "DECISION": lambda: f'{p["status"]} ({p.get("approvals", 0)} approvals, {p.get("required", "-")} required)',
            "ATTESTATION": lambda: f'{p["verifier_id"]}: {"confirmed" if p["confirmed"] else p["findings"]}',
            "FINAL": lambda: p["status"],
            "EXCEPTION": lambda: p.get("reason"),
        }.get(b.record_type, lambda: "")()
        sig = " [signed]" if b.signature else ""
        print(f"#{b.index:02d} {b.record_type:<11} {b.hash[:12]}  {extra}{sig}")
    ok, problems = pipe.ledger.verify_chain()
    print("-" * 60)
    print(f"status: {d.status.value} | selected: {d.selected_model} | HRS {d.aggregated_hrs:.1f} "
          f"({d.risk_level.value}) | approvals {d.approvals} (required {d.required_approvals})")
    print(f"agent work: {d.counts}")
    print(f"ledger blocks: {len(pipe.ledger.blocks)} | chain valid: {ok} {problems or ''}")
    if args.export:
        with open(args.export, "w") as f:
            json.dump({"decision": d.to_dict(), "ledger": pipe.ledger.export()}, f, indent=2, default=str)
        print(f"ledger written to {args.export}")


if __name__ == "__main__":
    main()
