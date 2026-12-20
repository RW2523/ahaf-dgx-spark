"""Print the stored AHAF results as plain tables.

    python3 show_results.py final     final test on RepLiQA (out/v3_test.json)
    python3 show_results.py sets      hallucinated per 100 on all four question sets
    python3 show_results.py live      fully live run and ledger attack probes
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).parent / "out"


def final():
    r = json.loads((OUT / "v3_test.json").read_text())
    rows = [("Best small model, no gate", "no gate: qwen2.5:7b-instruct"),
            ("32B model, no gate", "no gate: qwen2.5vl:32b"),
            ("AHAF original", "AHAF as published"),
            ("Stage 5 fix", "stage 5 fix, one refusal"),
            ("AHAF v3", "AHAF v3"),
            ("AHAF v3, high-risk limit", "AHAF v3, high-risk limit")]
    print(f"Final test: RepLiQA, {r['requests']} requests, half unanswerable. Settings frozen {r['frozen']}.\n")
    print(f"{'Setup':<28}{'Halluc./100':>12}{'Correct/100 ans.':>18}{'Halluc. share':>15}")
    print("-" * 73)
    for label, key in rows:
        o = r["outcomes"][key]
        print(f"{label:<28}{o['hallucinated_per_100']:>12.1f}{o['correct_per_100_answerable']:>18.1f}"
              f"{o['hallucinated_share_of_released']:>14.1f}%")
    p = r["paired"]["AHAF as published"]
    print(f"\nv3 minus original: {p['hallucinated']['difference_per_100']:+.1f} hallucinated per 100 "
          f"(95% CI {p['hallucinated']['ci95'][0]} to {p['hallucinated']['ci95'][1]}), "
          f"{p['correct']['difference_per_100']:+.1f} correct (CI {p['correct']['ci95'][0]} to {p['correct']['ci95'][1]})")
    m = r["AHAF v3 meta"]
    print(f"Ledger: {m['ledger_blocks']} blocks, ledger and anchor valid: {m['ledger_and_anchor_valid']}")


def sets():
    data = [("Design (240)", 30.4, 11.3, 4.2), ("Held-out (400)", 31.8, 8.5, 2.8),
            ("RGB news (598)", 14.9, 3.3, 3.2)]
    r = json.loads((OUT / "v3_test.json").read_text())["outcomes"]
    data.append(("RepLiQA unseen (600)", r["AHAF as published"]["hallucinated_per_100"],
                 r["stage 5 fix, one refusal"]["hallucinated_per_100"], r["AHAF v3"]["hallucinated_per_100"]))
    print("Hallucinated answers per 100 requests\n")
    print(f"{'Question set':<24}{'Original':>10}{'Stage 5 fix':>13}{'Version 3':>11}")
    print("-" * 58)
    for name, a, b, c in data:
        print(f"{name:<24}{a:>10.1f}{b:>13.1f}{c:>11.1f}")
    print("\nOnly RepLiQA is unseen by version 3; the other sets were used to develop it.")


def live():
    e = json.loads((OUT / "e2e_v3" / "live.json").read_text())
    print(f"Fully live run: {e['requests']} requests, four models on the GPU, {round(e['wall_s'] / 60)} min")
    print(f"  outcomes: {e['outcomes']}")
    print(f"  same decision as stored-answer run: {e['same_decision_as_stored']} of {e['requests']}")
    print(f"  ledger: {e['ledger_blocks']} blocks reloaded and verified: {e['ledger_reloaded_and_verified']}, "
          f"anchor verified: {e['anchor_verified']}")
    print(f"  median {e['median_seconds']} s per request, live probes holding: {e['probes_hold']}\n")
    p = json.loads((OUT / "v3_probes.json").read_text())["P8 ledger attacks caught"]
    print(f"{'Ledger attack':<52}{'Original':>10}{'v3':>6}")
    print("-" * 68)
    for attack, caught in p["original"].items():
        new = p["signed headers + anchor"][attack]
        print(f"{attack:<52}{'caught' if caught else 'MISSED':>10}{'caught' if new else 'MISSED':>8}")
    n0, n1 = sum(p["original"].values()), sum(p["signed headers + anchor"].values())
    print(f"{'Total caught':<52}{f'{n0} of 9':>10}{f'{n1} of 9':>8}")


if __name__ == "__main__":
    {"final": final, "sets": sets, "live": live}[sys.argv[1] if len(sys.argv) > 1 else "final"]()
