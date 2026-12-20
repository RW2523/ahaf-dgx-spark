"""Section VII-K (the final test), front matter, discussion, limitations and conclusion."""
from new_results_a import *
T = J("v3_test.json"); H = J("v3_posthoc.json"); Z = J("v3_frozen.json"); O = T["outcomes"]; PR = T["paired"]
ci = lambda k, w="hallucinated": "{:.1f} to {:.1f}".format(*sorted(abs(x) for x in PR[k]["hallucinated" if w == "hallucinated" else "correct"]["ci95"]))
V3, PUB, FIX1, FIX2, HI = "AHAF v3", "AHAF as published", "stage 5 fix, one refusal", "stage 5 fix, two refusals", "AHAF v3, high-risk limit"
B7, B32 = T["best ungated small model"], "no gate: qwen2.5vl:32b"
N1, N32 = "AHAF v3, n = 1 (llama3.1:latest)", "AHAF v3, n = 1 (qwen2.5vl:32b)"
h = lambda k: O[k]["hallucinated_per_100"]; c = lambda k: O[k]["correct_per_100_answerable"]


def sec7k(d):
    L = J("e2e_v3/live.json"); A = T["auroc"]; Q = T["all_answered_unanswerable"]; R = H["recalibration"]; E = H["equal_release"]
    d.h2("K. Final Test on an Unseen Dataset")
    d.p(f"The frozen gate was applied once to 600 RepLiQA requests. It delivered {h(V3)} hallucinated answers per 100 requests, against {h(PUB)} for the initial gate, a reduction of {abs(PR[PUB]['hallucinated']['difference_per_100'])} (95% interval {ci(PUB)}). Correct answers changed from {c(PUB)} to {c(V3)} per 100 answerable requests, a difference whose interval includes zero. Table XXIII and Fig. 98 give all configurations.")
    rows = [(B7, "qwen2.5 7B, no gate (best of four)"), (B32, "qwen2.5vl 32B, no gate"), (PUB, "AHAF, initial design, n = 4"), (FIX1, "+ refusal as outcome, Q + A check"), (FIX2, "  same, two refusals needed"), (V3, "Revised gate, n = 4"),
            (HI, "Revised gate, high-risk limit"), (N1, "Revised gate, n = 1 (llama3.1 8B)"), (N32, "Revised gate, n = 1 (32B)")]
    d.table("XXIII", "Final Test on RepLiQA, 600 Requests", ["Configuration", "Halluc. per 100", "Correct per 100 ans.", "Safe per 100 unans.", "Halluc. among released"],
            [[n, f1(h(k)), f1(c(k)), f1(O[k]["safe_per_100_unanswerable"]), f"{O[k]['hallucinated_share_of_released']}%"] for k, n in rows],
            "Halluc. per 100: hallucinated answers delivered per 100 requests. Correct: per 100 of the 300 answerable requests. Safe: refusal or nothing released, per 100 of the 300 unanswerable requests.", [2.1, .85, .95, .95, 1], size=7, bold_rows=(5,))
    d.fig(FIG / "new_fig_outcomes.png", "Fig. 98. Final test on RepLiQA: hallucinated answers delivered and correct answers delivered. The gate configuration was fixed before any result on this set was computed.")
    d.p(f"<i>A larger model is not a substitute.</i> The 32B model without a gate delivered {h(B32)} hallucinated answers per 100, about the same as the best small model ({h(B7)}). All five models answered at least 98% of answerable requests correctly. They differ little in what they know how to answer and fail in the same way, by answering when they should refuse. Behind the revised gate the 32B model delivered {h(N32)}.")
    d.p(f"<i>The hardest failure is about halved.</i> On {Q['requests']} of the 300 unanswerable requests all four models gave an answer, so no rule on refusals can help. The initial gate withheld {Q[PUB]} of these, the question-and-answer check with MiniCheck {Q[FIX1]}, and the fused check {Q[V3]}.")
    d.p(f"<i>Detection transferred.</i> On {T['auroc_n']['answers']:,} answers that were not refusals, the fused score reached an AUROC of {A['fused (frozen)'][0]:.3f}, equal to the best single detector on this set ({A['judge-qwen2.5'][0]:.3f}, the qwen2.5 judge) and above MiniCheck ({A['minicheck-qa'][0]:.3f}), the reader ({A['reader'][0]:.3f}), and the llama3.1 judge ({A['judge-llama3.1'][0]:.3f}). Which detector would be best could not be known in advance: on SQuAD it was the reader.")
    cb = {tuple(x["bin"]): x for x in T["calibration"]}; b = cb[(5, 10)]; U = H["answering_rate_unanswerable"]
    d.p(f"<i>The release limit did not transfer.</i> The limit was chosen for at most 10% hallucinated among released answers. On RepLiQA the share was {O[V3]['hallucinated_share_of_released']}%. The high-risk limit, chosen for 7.5%, gave {O[HI]['hallucinated_share_of_released']}% and {h(HI)} hallucinated answers per 100, at the cost of {f1(100 - c(HI))} of 100 answerable requests. The score ranked answers well but was too optimistic: of the answers with an estimated probability between 5% and 10%, {100*b['rate']:.0f}% were unacceptable. The reason is a change in how often the models answer when they should not. All four models answered {U['repliqa']['all four']:.0f}% of the unanswerable RepLiQA requests, against {U['rgb']['all four']:.0f}% to {U['design']['all four']:.0f}% on the development sets. This is the situation that the guarantee of Section III-G excludes.")
    d.fig(FIG / "new_fig_curve.png", "Fig. 97. Risk and coverage on RepLiQA for four models with reliability-based selection. Circles: the two limits fixed before the test. At the default limit the share of hallucinated answers exceeds the target of 10%.", 3.1)
    d.p(f"<i>Recalibration (exploratory, after the test).</i> Fig. 97 shows that the target could have been met at about half the requests answered. To see how much labeled data that takes, the two calibration parameters and the limit were refitted on a random sample of RepLiQA requests and applied to the remaining documents, 300 times for each sample size. With 100 labeled requests the hallucinated share of released answers averaged {R['100']['hallucinated_share_of_released']}% (10th to 90th percentile {R['100']['p10_p90'][0]}% to {R['100']['p10_p90'][1]}%), with {R['100']['hallucinated_per_100']} hallucinated answers per 100 requests and {R['100']['correct_per_100_answerable']} correct per 100 answerable. With 300 the average was {R['300']['hallucinated_share_of_released']}% ({R['300']['p10_p90'][0]}% to {R['300']['p10_p90'][1]}%). Recalibration on a modest sample from the target domain is therefore required before release is authorized, as Section V-E already states for the HRS.")
    best = {n: min(v["hallucinated"] for k, v in E[n].items() if k != "four models") for n in E}
    d.p(f"<i>Four models against one.</i> At the same limit, four models delivered {abs(PR[N1]['hallucinated']['difference_per_100'])} more hallucinated answers per 100 than llama3.1 alone behind the same gate (95% interval {ci(N1)}) and {PR[N1]['correct']['difference_per_100']} more correct answers per 100 requests ({ci(N1, 'correct')}). This is a move along the curve and not a better curve. When the same number of answers is released, the four-model gate and the best single model are level: {E['300']['four models']['hallucinated']} against {best['300']} hallucinated answers among 300 released, and {E['350']['four models']['hallucinated']} against {best['350']} among 350 (exploratory). Together with Table XX, this means that neither dataset shows a quality advantage for several generators once a strong answer check is in place. Their value lies in the refusal signal when the check is weak, and in coverage.")
    d.p(f"<i>Selection and verification.</i> Reliability-based selection, which helped on RAGTruth, changed one outcome here, because the four models are about equally accurate. The independent verifier vetoed one release, which was correct.")
    pa = H["partial_as_hallucinated"]
    d.p(f"<i>Grading.</i> Answers to answerable requests were graded against the annotators’ answer: 682 of 1,241 distinct answers by a strict word-and-number rule, the rest by the 32B model acting as grader, and the 45 that it doubted by hand against the document. Six were judged wrong. Thirteen were true but incomplete and are counted as correct; counting them as hallucinated changes the revised gate from {h(V3)} to {pa[V3]} per 100 and the initial gate from {h(PUB)} to {pa[PUB]}.")
    d.p(f"<i>Live run.</i> {L['requests']} of these requests were also run end to end on one machine, with generation, all detectors, votes, attestations, and the ledger in one process and nothing precomputed. {L['same_decision_as_stored']} of {L['requests']} decisions matched the run on stored answers. The other three differ because the models reworded some answers between runs at temperature zero; in one of them a score moved across the limit, from 20.2 to 18.8, and an unsupported answer was released. The median request took {L['median_seconds']:.0f} s on a GPU shared with other jobs, of which generation took {100*L['share_of_time']['generators']:.0f}% and the LLM judges {100*L['share_of_time']['judges']:.0f}%. All {L['ledger_blocks']} ledger blocks were read back from disk and verified against the external anchor.")


ABSTRACT = None


def front(d):
    d.title("Governed Retrieval and Verification for Reducing Large Language Model Hallucinations: An Empirical Benchmark and the AI Hallucination Assurance Framework")
    d.center("<sup>1</sup>Bharat S. Rawal and Dharmavir Agrawal", 11); d.center("Computer Science and Digital Technologies Department", 11)
    d.center("<sup>1</sup><i>Grambling State University, Grambling, LA, USA: *rawalb@gram.edu</i>", 9, 10)
    d.columns(2)
    fused = T["auroc"]["fused (frozen)"][0]; A = J("v3_ragtruth.json"); R = H["recalibration"]["100"]
    d.small(f"<i>Abstract</i>—Large language models (LLMs) produce fluent text that is not always supported by evidence. This article treats hallucination control as a combined technical and governance problem. In a two-stage benchmark, only three of twelve detector scores reach an AUROC of 0.65 on 567 labeled answers. For five local models, removing the grounding context raises measured risk far more than any mitigation method lowers it, and chain-of-verification raises risk at 4.5 times the latency. We present the AI Hallucination Assurance Framework (AHAF), an eight-stage release process with a risk score, approval, verification, and a governance ledger, and test it on requests whose sources do or do not contain the answer. Its initial design, which scores answers against the sources alone, blocks honest refusals and releases answers to unanswerable questions: on 600 requests over invented documents it delivers {h(PUB)} hallucinated answers per 100, against {h(B7)} for its best model without a gate. A revised gate treats refusal as an outcome, fuses four detector families that check the answer against its question, and signs every ledger record. Fixed before the test, it delivers {h(V3)} per 100 (95% CI of the reduction {ci(PUB)}) and still answers {c(V3)} of 100 answerable requests correctly; an ungated 32-billion-parameter model delivers {h(B32)}. Two limits remain. The release limit did not transfer to the new domain ({O[V3]['hallucinated_share_of_released']}% of released answers hallucinated, target 10%) and needs recalibration there. At equal coverage, several generators showed no advantage over the best single one.", bold=True)
    d.small("<i>Index Terms</i>—Abstention, AI governance, hallucination detection, large language models, retrieval-augmented generation, risk scoring, selective prediction, tamper-evident logging.", bold=True, after=4)


def intro(d):
    d.h1("I. Introduction")
    t = seg(10, "Large language models now draft"); a = t.index("The contributions are as follows.")
    body = t[:a].strip(); k1 = body.index("Research on the problem has grown"); k2 = body.index("Two observations motivate"); k3 = body.index("This article addresses both needs.")
    d.p(body[:k1]); d.p(body[k1:k2]); d.p(body[k2:k3])
    d.p("This article addresses both needs. We compare four candidate mitigation methods under a common harness, with five models and three validated detectors, and report where the methods help, where they do not, and what they cost. We use the findings to specify a governance framework, and we then test the framework itself, including on requests that its sources cannot answer. That test exposed failures in our first design. We report them, revise the design, and evaluate the revision on a dataset that played no part in it.")
    d.p("The contributions are as follows.", 0.14)
    d.items(["1) A two-stage benchmark: validation of twelve detector scores on 567 labeled answers, followed by a paired comparison of five conditions against a context-grounded baseline on five models in four repeated runs, with a supplementary detector study (Sections VI and VII-A to VII-H).",
             "2) The AI Hallucination Assurance Framework: eight stages, a RACI matrix, a Hallucination Risk Score with a calibration protocol, single-agent and multi-agent configurations, and real-time detector selection (Section V).",
             "3) An analysis of release gates that choose among several answers. Choosing the lowest score makes added models a liability on unanswerable requests, counting refusals can make them an asset, and a share-based score releases answers with up to 80% unsupported claims (Section III).",
             f"4) A revised gate that treats refusal as an outcome and fuses four question-aware detector families into one calibrated probability. With all settings fixed beforehand, it reduced hallucinated answers on an unseen dataset from {h(PUB)} to {h(V3)} per 100 requests with correct answers nearly unchanged (Sections V-G to V-I and VII-K).",
             "5) A ledger whose records are signed over their full header and anchored externally, which detected nine of nine tested changes against two of nine for a plain hash chain (Sections V-J and VII-L).",
             "6) Negative results that bear on practice: self-refinement and chain-of-verification did not reduce measured risk, several generators gave no advantage at equal coverage, replicated approvers never disagreed, and a release limit did not transfer to a new domain."])
    d.p("Section II reviews related work, Section III gives the formal analysis, Section IV describes the retrieval and verification pipeline, Section VIII discusses the results, and Section IX states the limitations.")


def sec8(d):
    d.h1("VIII. Discussion")
    d.h2("A. Grounding Is the Dominant Effect"); d.p(seg(356, "The presence of the context")); d.p(seg(357)); t = seg(358); i = t.index("<i>B. Post-Generation"); d.p(t[:i])
    d.h2("B. Post-Generation Methods Did Not Help"); d.p(t[i:].replace("<i>B. Post-Generation Methods Did Not Help</i>", "").strip())
    t = seg(359); i = t.index("<i>C. Most Detectors"); d.p(t[:i])
    d.h2("C. Most Detectors Were Close to Chance"); d.p(t[i:].replace("<i>C. Most Detectors Were Close to Chance</i>", "").strip()); d.p(seg(360)); d.p(seg(361, None, "<i>D. Implications"))
    d.h2("D. What the Tests Say About AHAF")
    d.p("<i>A grounding check is not an answer check.</i> The initial gate compared sentences with sources. That catches content added to a source and misses an answer to a question that the source does not address. RAGTruth does not record which requests lack an answer in their sources, so the first evaluation could not show the difference. A release gate should be tested on requests that its sources cannot answer.")
    d.p("<i>The answer check carries the result.</i> The gain from the initial to the revised gate comes from two changes to stage 5: refusals count, and validated detectors see the question. How the detectors are combined matters less. An unfitted median of the same four probabilities ranks answers almost as well as the calibrated average, and separate fitted weights transferred worse.")
    d.p("<i>Several generators are not a quality control in themselves.</i> On two datasets the multi-agent configuration was level with the best single model at equal coverage. The case for several generators is narrower than the first version of this framework assumed: they supply a refusal signal when the answer check is weak, protect against an unnoticed decline of one model, and raise coverage. Where the check is strong, the single-agent configuration costs a fraction as much.")
    d.p("<i>Governance stages provide accountability, and their effect on accuracy must be measured.</i> Replicated automated approvers never split a vote, and an independent verifier after a fused check removed almost no errors. The human roles of Table V are not replaced by these agents. What the stages provide is a record of who or what accepted a risk and on what evidence, which the revised ledger can show was not altered by a party without the signing keys.")
    d.h2("E. Practical Guidance"); d.p("For practitioners, the results and the framework together suggest the following.")
    d.items(["1) Ground generation in evidence first; in the retrieval pipeline give priority to chunking, hybrid retrieval, and reranking, in that order.",
             "2) Tell the generator how to refuse, record refusals as outcomes, and never score them as unsupported answers.",
             "3) Check each answer together with its question, with at least two validated detectors of different kinds. Read a judge model’s token probability and not only its word.",
             "4) Validate every detector on labeled data from the target domain, and do not assume that an LLM judge works.",
             "5) Recalibrate the release limit for each domain. Around 100 labeled requests, half of them unanswerable, brought the average error share within the target here.",
             "6) Compare gates at equal coverage and report every outcome, including correct answers withheld.",
             "7) Measure any self-refinement or verification stage before adopting it; here such stages added latency without reducing measured risk.",
             "8) Block any unsupported claim on high-risk requests; a share-based score dilutes it.",
             "9) Sign whole records, publish the head of the ledger outside it, and retain human review for high-risk outputs.",
             "10) Carry the verification status of each claim through every hand-off and treat a claim with missing status as unverified."])


def sec9(d):
    d.h1("IX. Limitations")
    d.p("<i>Status of the evidence.</i> The results of Stages A and B are classified by the benchmark’s own report as not yet reportable research evidence, for the reasons given in this section. They are presented as a documented, repeatable measurement and should be read with these limits in mind.")
    for i in (383,): d.p(seg(i).replace("No answers were reviewed by humans.", "No Stage B answers were reviewed by humans."))
    for i in (384, 385, 386): d.p(seg(i))
    d.p(seg(387))
    d.p("<i>Release-gate evaluation.</i> An answer to an unanswerable request counts as hallucinated by construction, and half of the requests in each set are unanswerable, which is more than most deployments will see; absolute rates depend on that share. The passages were supplied with each request, so errors of a real retriever were not tested. The four generators have 3 to 8 billion parameters, and the larger baseline has 32 billion; frontier models were not tested. The three judge models also served as generators. Each ranked the answers of its own model as well as those of the others (AUROC within 0.03), but the qwen2.5 judge gave its own unsupported answers a lower mean risk (0.56 against 0.65). The grader of the final test is a larger model of the qwen family. One reviewer checked the doubtful answers and knew their origin. The generators were instructed to refuse; without that instruction the refusal signal would be weaker. The development sets were used repeatedly, so only the RepLiQA results are free of selection, and the equal-coverage and recalibration analyses on RepLiQA were made after the test.")
    d.p("<i>Framework.</i> AHAF has not been evaluated in deployment, and no human took part as approver or verifier in any test. The default bands of Table VI must not authorize release before calibration. On RAGTruth, MiniCheck was applied to whole answers and not sentence by sentence, and SummaC has not been run as an AHAF evaluator. The risk classifier misses most accounting questions and many legal ones. The ledger test covers a party without signing keys. The generator’s own refusal flag, an alternative to recognizing refusals by their wording, is implemented but was not measured. The synthetic test in the Appendix uses a templated dataset that a generic number check alone separates.")
    d.p("<i>Detector selection.</i> The real-time detector selection of Section V-F was tested on a simulated stream with detectors of known quality and on a replay of RAGTruth in which the labels stood in for full review; its window, audit rate, and test levels were not tuned, and with model-free detectors its fast path rarely opened. It was not tested with the fused check.")


def sec10(d):
    d.h1("X. Conclusion")
    d.p(seg(389, "This article examined")); d.p(seg(390))
    d.p(f"The AI Hallucination Assurance Framework places these controls in an eight-stage process with defined accountability. Testing it on requests that the sources cannot answer showed that a gate which checks answers only against sources can do harm: it delivered {h(PUB)} hallucinated answers per 100 requests where its best model alone delivered {h(B7)}. Treating refusal as an outcome and checking each answer against its question with four detector families reduced this to {h(V3)} on an unseen dataset, with {c(V3)} of 100 answerable requests still answered correctly. A stricter limit reduced it to {h(HI)} and withheld {f1(100 - c(HI))} of 100 answerable requests.")
    d.p("Two findings qualify these gains. A release limit set on other datasets was too lenient on the new one, so calibration on the target domain is part of the method and not an option. Several generators gave no advantage over the best single model at equal coverage, so the multi-agent configuration has to be justified by its refusal signal, its resilience, or its record of accountability, and not by answer quality.")
    d.p("Future work includes a test in deployment with human approvers, a real retriever, and the natural share of unanswerable requests; annotation of model answers by at least two reviewers; frontier-scale generators; sentence-level detectors and hidden-state probes as additional families; online recalibration that joins the fused check with the selector of Section V-F; component ablations of Chain-of-Verification and iterative retrieval-verification; and a ledger operated by separate parties.")


def back(d):
    d.h1("Acknowledgment")
    d.p("The authors used Claude, an AI assistant developed by Anthropic, to support program code and figures in the original study. For this revision, Claude also implemented the changes to the reference implementation, ran the experiments of Sections VII-I to VII-L, and drafted the corresponding text. <b>[Authors: this draft has not yet been reviewed by you. Confirm the content and restore your statement of responsibility here before submission.]</b>")
    d.h1("Data and Code Availability")
    d.p("The revised implementation, its tests, the frozen configuration with code hashes, and the per-request results accompany this manuscript. RAGTruth, SQuAD 2.0, RGB, RepLiQA, and MMLU are public. <b>[Authors: add repository address.]</b>")


def build(number=None):
    d = Paper(number); front(d); intro(d); sec2(d); sec2_new(d); sec3(d); sec3_new(d); sec4(d); sec5(d); sec6_orig(d); sec6_new(d); sec7_orig(d)
    sec7i(d); sec7j(d); sec7k(d); sec7l(d); sec7m(d); sec8(d); sec9(d); sec10(d); appendix(d); back(d)
    d.h1("References"); d.refs(references() + NEW_REFS)
    return d


if __name__ == "__main__":
    a = build(); u = {k: a.used[k] - set(a.order[k]) for k in "TF"}; assert not any(u.values()), u
    build(a.order).save(HERE / "AHAF_revised_manuscript.docx"); print("tables", len(a.order["T"]), "figures", len(a.order["F"]))
