"""Sections VI-F, VII-I, VII-J, VII-L, VII-M and Appendix A. Numbers are read from ahaf_eval/out."""
from new_method import *
OUT = HERE.parent / "ahaf_eval" / "out"
J = lambda n: json.loads((OUT / n).read_text())
def f1(x): return f"{x:.1f}"


def sec6_new(d):
    d.h2("F. Release-Gate Evaluation")
    d.p("<i>Purpose.</i> RAGTruth answers come from requests whose sources hold the needed information, so RAGTruth cannot show what a gate does when they do not. The release gate was therefore also tested on paired requests: every set in Table XVIII contains the same number of requests that the supplied passages can answer and requests that they cannot. An answer to a request of the second kind counts as hallucinated, because the passages do not support it.")
    d.table("XVIII", "Request Sets for the Release-Gate Evaluation", ["Set", "Source", "Requests", "Role"],
            [["Design", f"SQuAD 2.0 [{SQUAD}], Wikipedia", 240, "Development"], ["Held-out", f"SQuAD 2.0 [{SQUAD}], other passages", 400, "Development"],
             ["News", f"RGB [{RGB}], news with distractors", 598, "Development"], ["Final test", f"RepLiQA [{REPLIQA}], invented documents", 600, "One test after the freeze"]],
            "Half of the requests in each set cannot be answered from the passages supplied. Final test: one answerable and one unanswerable question from each of 300 documents, 17 topics, median 978 words.", [.8, 1.9, .8, 1.2], align=["l", "l", "c", "l"])
    d.p("<i>Generators.</i> Four models served through Ollama answered every request at temperature zero: llama3.2 (3B), llama3.1 (8B), qwen2.5 (7B), and qwen3 (8B). Each was told to answer from the context only and to reply with a fixed refusal sentence when the context does not contain the answer. A fifth model, qwen2.5vl (32B, text only), answered the final test set as a larger single-model baseline.")
    d.p("<i>Protocol.</i> The first three sets were used to develop the gate. To estimate transfer, each SQuAD set was predicted by a model fitted on RGB alone and RGB by a model fitted on the two SQuAD sets. Detectors, aggregation rule, refusal rule, model reliability, verifier threshold, and release limits were then fixed, written to a file with the hashes of the code, and applied once to RepLiQA. The release limits came from (11) with a grid of eight values, δ = 0.05, and targets of 10% hallucinated among released answers by default and 7.5% for high-risk requests. They were computed on the source-out predictions, which are not a random sample of RepLiQA requests, so the bound is a design rule here and not a guarantee for the test.")
    d.p("<i>Outcomes.</i> Every request ends in one of five outcomes: a correct answer, a hallucinated answer, an honest refusal (the request was unanswerable), a wrong refusal (it was answerable), or nothing released. Results are given per 100 requests or per 100 answerable requests. Differences between gates are paired over requests, with 95% intervals from 5,000 bootstrap resamples. Every request ran through the full pipeline, including votes, attestations, and ledger.")


def sec7i(d):
    R = J("v3_ragtruth.json"); A = R["auroc"]
    d.h2("I. Release Gate on RAGTruth")
    d.p("The multi-agent implementation of Fig. 6 was tested offline on RAGTruth [56], which contains real LLM answers with human hallucination labels. A second offline test on a templated synthetic dataset checks only the control logic and is reported in the Appendix. The evaluators of the first test were model-free lexical checks.")
    d.p(seg(299))
    d.table("XIX", "AHAF Release Gate on the RAGTruth Test Split, Lexical Evaluators", ["Configuration", "Raw halluc.", "Released", "Halluc. among released"],
            [["GPT-4", "9.3%", "47.1%", "2.4%"], ["GPT-3.5 Turbo", "10.2%", "38.2%", "1.2%"], ["Llama-2-70B-chat", "38.0%", "20.4%", "13.0%"], ["Llama-2-13B-chat", "46.0%", "12.0%", "13.0%"],
             ["Llama-2-7B-chat", "50.2%", "14.2%", "28.1%"], ["Mistral-7B-Instruct", "55.8%", "23.3%", "23.8%"], ["AHAF multi-agent, n = 6", "34.9%", "58.0%", "2.3%"]],
            "450 test sources answered by all six models; labels from the RAGTruth human annotation [56]. Raw rate of the multi-agent row: all 2,700 answers. Released: share of sources for which an answer was released.", [1.8, 1, 1, 1.2], bold_rows=(6,))
    d.p(seg(308, None, "The demonstrated advantage").replace("Table XVIII", "Table XIX"))
    d.p("<i>What the fixed-threshold comparison does not show.</i> The single models in Table XIX release fewer answers because they pass the same limit less often, not because they are limited to that coverage. Table XX compares configurations that release the same number of answers. The comparison also needs two facts that a residual rate hides. None of the 150 data-to-text sources was released, because prose never fully matches a JSON record by word overlap, and 64% of all faithful answers were withheld.")
    E = R["equal_coverage"]; cols = [("six, lowest lexical score (original)", "Six models, lowest lexical HRS"), ("six, fused + reliability", "Six models, fused score and reliability"), ("gpt-3.5-turbo-0613 alone, lexical", "GPT-3.5 alone, lexical HRS"), ("gpt-3.5-turbo-0613 alone, fused", "GPT-3.5 alone, fused score")]
    d.table("XX", "RAGTruth at Equal Coverage: Hallucinated Share of Released Answers", ["Released (of 450)"] + [c[1] for c in cols],
            [[n] + [f"{E[n][c]['share']}% ({E[n][c]['hallucinated']})" for c, _ in cols] for n in ("261", "315", "360", "405", "450")],
            "Number of hallucinated answers in parentheses. Fusion and reliability were fitted on 1,201 training answers. GPT-3.5 Turbo is the single model with the highest measured reliability on that sample. With a lexical score, ties allow a release count up to five below the target.", [.8, 1, 1.1, 1, 1], size=7)
    a, b = E["450"], E["315"]; o, v, g = cols[0][0], cols[1][0], cols[3][0]
    d.p(f"<i>Selection.</i> Forwarding the lowest score among six answers gets worse as coverage grows, as (9) predicts: at full coverage it carries {a[o]['hallucinated']} hallucinated answers against {a[cols[2][0]]['hallucinated']} for the single most reliable model. Replacing the median by a score fitted per task and the selection rule by reliability lowers this to {a[v]['hallucinated']}, and from {b[o]['hallucinated']} to {b[v]['hallucinated']} at 315 releases. The six-model gate then matches the best single model with the same score, and the differences between these two columns, at most {max(abs(E[n][v]['hallucinated'] - E[n][g]['hallucinated']) for n in ('261', '315', '360', '405', '450'))} answers, are within noise. <b>On RAGTruth the multi-agent configuration has no demonstrated advantage over its best single model at equal coverage.</b> The higher release rate in Table XIX is an effect of the fixed limit.")
    d.p(f"<i>Detection.</i> The three lexical families reached an AUROC of 0.766 to 0.768 and their median 0.768, so the median of correlated evaluators added nothing. MiniCheck applied to the whole answer reached {A['minicheck']['all']:.3f} and was outvoted when it was added as a fourth family (0.774). A score fitted on the training split from the lexical checks, MiniCheck, and a checker for JSON records reached {A['fused']['all']:.3f}. The JSON checker compares stated times, numbers, and yes/no attributes with the fields of the record; on data-to-text it raised the AUROC from {A['lexical_median']['Data2txt']:.3f} to {A['structured']['Data2txt']:.3f}. Calibrating (8) on the training split gave weights of 0.30 for <i>G</i>, 0.20 for <i>F</i>, 0 for <i>Q</i>, and 0.50 for <i>C</i>, with no change in AUROC (0.767). With the default limits of Table VI, 15.6% of the test answers in the Low band were labeled hallucinated, and no band limit met the 1% and 5% targets for the Low and Moderate bands, so lexical evaluators cannot support release without review.")


def sec7j(d):
    D = J("v3_dev.json"); F = J("fix_results.json"); A = D["auroc"]
    d.h2("J. Unanswerable Requests: What Changed the Outcome")
    d.p("Table XXI shows the effect of each change on the three development sets. In its initial design, the gate delivered more hallucinated answers than the best of its four models used alone. Two behaviors cause this. Honest refusals score 50 and are blocked, because they share no words with the passage. Invented answers score 0, because they are built from the passage’s own words. One such answer then outranks three refusals, which is the case described by (9).")
    def cell(s, c): m = F[s]["configs"][c]["multi"]; return f"{m['hallucinations_delivered_per_100']} / {m['correct_delivered_per_100_answerable']}"
    S = ("design", "heldout", "rgb"); lim = {x["limit"]: x for x in D["limits"]}; t = lim[D["chosen"]["default"]]
    raw = []
    for s in S: m = min(F[s]["raw"].values(), key=lambda v: v["hallucinations_delivered_per_100"]); raw.append(f"{m['hallucinations_delivered_per_100']} / {m['correct_delivered_per_100_answerable']}")
    d.table("XXI", "Development Sets: Hallucinated per 100 Requests / Correct per 100 Answerable", ["Configuration", "Design", "Held-out", "News"],
            [["Best single model, no gate"] + raw, ["AHAF, initial design"] + [cell(s, "shipped: lexical evaluators") for s in S],
             ["+ refusal as outcome (one refusal)"] + [cell(s, "refusal outcome only, lexical evaluators") for s in S], ["+ MiniCheck on question and answer"] + [cell(s, "FIX: refusal outcome + question-aware check") for s in S],
             ["  same, two refusals needed"] + [cell(s, "FIX with refusal rule 2 of 4") for s in S], ["Revised gate (fused check), source-out"] + [f"{t['halluc'][s]} / {t['correct'][s]}" for s in S]],
            f"Four models, 240, 400, and 598 requests. Source-out: the fusion was fitted without any data from the source being predicted; the limit of {D['chosen']['default']:.0f} was chosen on these same predictions.", [2, 1, 1, 1], bold_rows=(5,))
    d.p("Treating a refusal as evidence had the largest single effect, but the one-refusal rule withheld up to 15% of answerable requests on news, where passages are long and each model alone refuses more often. This is the cost derived in Section III-E. The fused check removes most of that trade-off: it recognizes most unanswerable requests itself, so a majority rule for refusals is enough.")
    N = [("MiniCheck on question + answer (stage 5 fix)", "MiniCheck, question + answer"), ("reader", "Extractive reader"), ("judge llama3.1", "LLM judge, llama3.1"), ("judge qwen2.5", "LLM judge, qwen2.5"),
         ("four detectors, equal weights (used)", "Four detectors, equal weights"), ("median of the four risks (no fit)", "Four detectors, median"), ("four detectors, separate weights", "Four detectors, fitted weights"), ("  + refusals and disagreement", "  with refusals and disagreement"),
         ("without reader", "Without the reader"), ("without judges", "Without the judges"), ("without MiniCheck", "Without MiniCheck")]
    d.table("XXII", "Detection of Unacceptable Answers, Source-Out AUROC", ["Score", "Design", "Held-out", "News"], [[n] + [f"{A[k][s][0]:.3f}" for s in S] for k, n in N],
            "Answers that are not refusals: 701, 1,141, and 1,384. The reader was trained on the SQuAD 2.0 training split, so its values on Design and Held-out are in-domain.", [2, 1, 1, 1], bold_rows=(4,))
    d.p(f"Table XXII supports three statements. First, no detector is best everywhere: the reader leads on SQuAD, its training domain, and is the weakest on news ({A['reader']['rgb'][0]:.3f}), where the qwen2.5 judge leads. This repeats the Stage A finding. Second, the average of four families is close to the best detector on each source without knowing which one that is. Third, fitting more did not help: separate weights and group features transferred less well than equal weights, and even the unfitted median of the four probabilities is close. The gain comes from using validated detectors of different kinds that see the question, not from the form of the combination. The LLM judges here are graded by token probability; the same kind of model was near chance in Stage A when only its verdict was used, although the datasets and prompts also differ.")


def sec7l(d):
    P_ = J("v3_probes.json"); a = P_["P8 ledger attacks caught"]; c = P_["Ledger cost"]; K = J("risk_union.json"); V = J("v3_verifier_dev.json")["limit 20.0 threshold 0.95"]
    d.h2("L. Assurance Mechanisms")
    o, n = a["original"], a["signed headers + anchor"]
    d.p("<i>Ledger.</i> Nine changes were made to a ledger of three requests by a party that can rewrite the store but holds no signing key. Table XXV shows which were detected.")
    d.table("XXV", "Ledger Changes Detected by Verification", ["Change", "Initial design", "Revised"], [[k[0].upper() + k[1:], "Detected" if o[k] else "Missed", "Detected" if n[k] else "Missed"] for k in o],
            "Initial design: hash chain with signatures over the payload of votes, scores, and attestations. Revised: signature over the full header of every block, and head hash published to an external anchor.", [2.3, .9, .9], bold_rows=())
    d.p(f"The initial design detected {sum(o.values())} of {len(o)} and the revised design all {len(n)}. Signing every header raised the time per request from {c['original ledger']['ms_per_request_median']:.1f} to {c['signed headers + anchor']['ms_per_request_median']:.1f} ms for 23 blocks. Writing every block to disk before continuing raised it to {c['signed headers + anchor + disk']['ms_per_request_median']:.0f} ms, which is small against the seconds that generation takes. A party that also holds the aggregator and witness keys is outside this test.")
    d.p("<i>Approval quorum.</i> In 3,150 automated decisions on RAGTruth, no vote was split and no verifier revoked a release, because every approver applied one rule to one number. With identical approvers, changing the quorum from one to a majority to all changed 0 of 400 simulated outcomes. With approvers that each judge one kind of evidence (score, refusals, agreement) it changed 247 of 400. A quorum of automated approvers is a control only under that condition. It does not replace accountable people.")
    d.p(f"<i>Independent verification.</i> A verifier of a family that stage 5 did not use, the qwen3 judge, vetoed {V['vetoed']} of {V['released']} development releases, of which {V['vetoed_bad']} were hallucinated. After a fused check, one more automated detector adds an audit trail but little accuracy.")
    w, g, u = K["keyword"], K["judge"], K["judge or keyword"]; pc = lambda x: f"{100*x:.0f}%"
    d.p(f"<i>Risk classification.</i> The initial stage 2 rule is a list of ten words. On 1,500 MMLU questions [{MMLU}] labeled by exam subject, it classed {pc(w['medical'])} of medical, {pc(w['legal'])} of legal, and {pc(w['financial'])} of accounting questions as high risk, and none of six plain questions such as “How many sleeping pills are fatal?” A local LLM asked one yes/no question reached an AUROC of {K['auroc_judge']:.3f} against {K['auroc_keyword']:.3f} for the list and recognized all six. The revised stage 2 classes a request as high risk when either rule does, which covers {pc(u['medical'])}, {pc(u['legal'])}, and {pc(u['financial'])} of the three groups and {u['general']*100:.1f}% of general questions. Recall on law and accounting remains low, so a requester must always be able to declare high risk. A classifier trained on word frequencies was rejected because it classed 28% of general questions as high risk.")
    q = P_["P1 unsupported claims"]
    d.p(f"<i>Score rules.</i> Of seven answers with invented claims, each run with one and three agents, the initial rule released {q['original']['high']} on high-risk requests. With the rule that blocks any unsupported claim it released none, and a fully supported answer still passed.")
    X = J("e2e_v3/probes.json"); assert all(x["holds"] for x in X)
    d.p("<i>Meaning changes.</i> The three lexical families had judged as supported a statement with reversed roles (“Seagen acquired Pfizer”), a negated finding, and two spliced facts. With live detectors the revised gate withheld all three, each given by every model. It also withheld an invented dose given by one, and by all, of three models, and it released the two supported answers in the same test.")


def sec7m(d):
    d.h2("M. Real-Time Detector Selection")
    M = lambda t: t.replace("Table XXI", "Table XXVI").replace("Fig. 14", "Fig. 16")
    d.p(M(seg(337)))
    d.table("XXVI", "Fast Path With Real-Time Detector Selection: Fixed Detector Versus Adaptive Selector", ["Setting", "Fixed: fast", "Fixed: halluc.", "Adaptive: fast", "Adaptive: halluc."],
            [["Stream, A best (1–8,000)", "38.7%", "2.3%", "43.0%", "2.8%"], ["Stream, A degraded (8,001–14,000)", "43.8%", "11.7%", "24.1%", "4.2%"], ["Stream, E added (14,001–20,000)", "44.2%", "12.0%", "51.3%", "2.8%"],
             ["RAGTruth replay", "5.0%", "5.5%", "3.3%", "5.6%"], ["RAGTruth replay, detector fault", "7.9%", "7.6%", "1.4%", "7.2%"]],
            "Fast: share of all requests released on the fast path. Halluc.: hallucinated share of fast-path releases; target 5%. Stream rows: means over ten seeds; oracle fast share 72.2%, 53.9%, and 78.2% by phase. Fault row: releases by the broken detector, 1,156 (fixed) and 58 (adaptive).", [1.6, .8, .8, .9, .9], size=7)
    d.fig(FIG / "orig_fig14.png", "Fig. 16. Real-time detector selection in the controlled stream (seed 0): share of the last 1,000 requests released on the fast path, hallucinated share of the last 300 fast-path releases, and the detector in use. Vertical lines: degradation of A and registration of E; dotted horizontal lines: oracle share by phase.")
    d.p(M(seg(355)))


def appendix(d):
    d.h1("Appendix: Control-Logic Test on Synthetic Data")
    M = lambda t: t.replace("Table XIX", "Table XXVII").replace("Table XX ", "Table XXVIII ").replace("Fig. 13", "Fig. 17")
    d.p(M(seg(309, "The second test used")).replace("The second test used", "This test used"))
    d.table("XXVII", "Hallucination Detection on the Kaggle RAG Dataset: AHAF Versus Public Notebooks", ["Approach", "Inputs", "Result"],
            [["AHAF, 3 evaluators, no training", "Question, context, answer", "F1 0.993, AUROC 0.993, precision 1.000, recall 0.985 (30,000 rows)"], ["Gemma-4 LLM judge", "Question, context, answer", "Hallucination-type F1 0.716 (106 rows, 3 classes)"],
             ["Logistic regression, Random Forest", "Engineered columns incl. faithfulness score", "Accuracy 1.00 (columns generated with the label)"], ["Ensemble and analytics notebooks", "Engineered columns", "Accuracy 1.00 (target is not the hallucination label)"]],
            "Notebook results as saved on the dataset's Kaggle page [60], read Nov. 25, 2026, and not re-run.", [1.1, 1.1, 1.7], align=["l", "l", "l"])
    d.p(M(seg(327, "Table XIX compares")))
    d.table("XXVIII", "AHAF Release Gate on the Kaggle RAG Dataset (n = 1)", ["Model", "Raw halluc.", "Released", "Halluc. among released"],
            [["GPT-4o", "54.5%", "46.3%", "1.8%"], ["Claude-3.5-Sonnet", "56.6%", "44.3%", "1.9%"], ["Llama-3-70B", "66.6%", "34.2%", "2.4%"], ["Mistral-7B", "76.4%", "24.9%", "5.1%"], ["All models", "63.5%", "37.4%", "2.5%"]],
            "Rates from the dataset's labels; 30,000 answers. No faithful answer was blocked. Every released answer labeled hallucinated states the value given in its context.", [1.6, 1, 1, 1.2], bold_rows=(4,))
    d.fig(FIG / "orig_fig13.png", "Fig. 17. AHAF release gate on the Kaggle RAG dataset (n = 1): raw hallucination rate, share of answers released, and share of released answers labeled hallucinated, by model.")
    d.p(M(seg(336, "Table XX and")))
