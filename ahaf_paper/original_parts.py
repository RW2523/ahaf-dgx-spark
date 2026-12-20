"""Text, tables and figures carried over from the Nov. 25, 2026 manuscript. Paragraph text comes from
original_paragraphs.json, extracted from the authors' PDF; nothing in it is retyped or reworded here."""
import json, re
from pathlib import Path
from docx_ieee import *
HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "original_paragraphs.json").read_text())
FIG = HERE / "figures"
FIX = [("<i>M</i>1, …, <i>M</i>n", "<i>M</i><sub>1</sub>, …, <i>M</i><sub>n</sub>"), ("<i>R</i>1, …, <i>R</i>n", "<i>R</i><sub>1</sub>, …, <i>R</i><sub>n</sub>"),
       ("grows with <i>n</i>2", "grows with <i>n</i><sup>2</sup>"), ("𝒳𝒳", "<b>X</b>"), ("𝒴𝒴", "<b>Y</b>"), ("<i>fθ</i>", "<i>f</i><sub>θ</sub>"), ("<i>Xi</i>, <i>Yi</i>", "<i>X</i><sub>i</sub>, <i>Y</i><sub>i</sub>"),
       ("<i>rS</i>", "<i>r</i><sub>S</sub>"), ("<i>z1</i>, …, <i>zn</i>", "<i>z</i><sub>1</sub>, …, <i>z</i><sub>n</sub>"),
       ("<i>σ1</i>, …, <i>σn</i>", "<i>σ</i><sub>1</sub>, …, <i>σ</i><sub>n</sub>"), ("Rad<i>P,n</i>", "Rad<sub><i>P,n</i></sub>".replace("<sub><i>", "<sub>").replace("</i></sub>", "</sub>"))]


def seg(i, start=None, stop=None):
    t = P[i]["t"]
    if start is not None:
        assert start in t, (i, start); t = t[t.index(start):]
    if stop is not None:
        assert stop in t, (i, stop); t = t[:t.index(stop)]
    for a, b in FIX: t = t.replace(a, b)
    return t.strip()


def ps(d, *idx):
    for i in idx: d.p(seg(i))


def sec2(d):
    d.h1("II. Background and Related Work")
    d.h2("A. Mechanisms Behind Hallucination"); d.p(seg(12, "LLMs are valued")); ps(d, 13, 14, 15, 16)
    d.p(seg(17, None, "<i>B. Detection"))
    d.h2("B. Detection Methods"); d.p(seg(17, "Verified facts")); ps(d, 18, 19, 20, 21, 22, 23, 24)
    d.table("I", "Detector Scores Evaluated in This Study", ["Package", "Scores", "Compares the answer with"],
            [["MiniCheck [31]", "MiniCheck (flan-t5-large)", "The context"], ["SummaC [32]", "SummaC (vitc)", "The context"],
             ["UQLM judge [33]", "LLM judge (mistral:7b)", "The context"],
             ["SelfCheckGPT [6]", "n-gram; BERTScore; NLI; LLM-prompt", "The model's own samples"],
             ["UQLM [33]", "Semantic entropy; non-contradiction; entailment; cosine similarity; BERTScore", "The model's own samples"]],
            widths=[1.1, 1.6, 1.1], align=["l", "l", "l"])
    d.h2("C. Mitigation Methods by Stage"); d.p(seg(38, "Effective mitigation")); ps(d, 39, 40, 41, 42, 43, 44, 45, 46, 47)
    d.table("II", "Mitigation Methods Grouped by Stage of Intervention", ["Stage", "Methods"],
            [["Train time", "Baseline model selection; human-feedback fine-tuning; truthfulness training"],
             ["Decode time", "Adaptive decoding; contrastive decoding; constrained decoding; retrieval-augmented generation"],
             ["Verification time", "Chain-of-verification; self-refinement; best-response selection; multi-model cross-verification"]],
            widths=[1, 2.8], align=["l", "l"])
    d.h2("D. Control Models and Governance Frameworks"); d.p(seg(56, "Table III compares")); ps(d, 57, 58)
    d.table("III", "Comparison of Common Hallucination Control Models", ["Model", "Strength", "Weakness"],
            [["RAG", "Grounds answers in trusted sources", "Dependent on retrieval quality"],
             ["Self-consistency voting", "Checks consistency across multiple outputs", "Higher latency and cost"],
             ["LLM-as-a-judge", "Independent AI verification", "Verifier may also be imperfect"],
             ["Guardrails framework", "Policy and output controls", "Requires rule maintenance"],
             ["Human-in-the-loop", "Strong governance and oversight", "Slower and more expensive"],
             ["REAV", "Strong accountability", "Limited automated validation"]],
            "REAV: Requester-Evaluator-Approver-Verifier.", [1.1, 1.5, 1.3], align=["l", "l", "l"])


def sec3(d):
    d.h1("III. Statistical Learning Formulation")
    d.h2("A. Risk and Empirical Risk Minimization"); d.p(seg(74, "We use the standard"))
    d.eq(r("R") + par("θ") + r(" = ") + sub(r("𝔼"), "(X,Y)∼P") + r("[ℓ(") + sub("f", "θ") + r("(X), Y)]"), 1)
    d.p(seg(75, "and the optimal"), 0)
    d.eq(sub("r", "S") + par("θ") + r(" = ") + frac("1", "n") + summ("i=1", "n", r("ℓ(") + sub("f", "θ") + r("(") + sub("X", "i") + r("), ") + sub("Y", "i") + r(")")), 2)
    d.p(seg(81, None, "<i>B. Rademacher"), 0)
    d.h2("B. Rademacher Complexity"); d.p(seg(81, "For a sample"))
    d.eq(sub(r("Rad", True), "S") + par("ℱ") + r(" = ") + frac("1", "n") + sub("𝔼", "σ") + r("[") + sub(r("sup", True), "f∈ℱ") + summ("i=1", "n", sub("σ", "i") + r("f(") + sub("z", "i") + r(")")) + r("]"), 3)
    d.p(seg(85), 0)
    d.eq(r("R(θ) ≤ ") + sub("r", "S") + r("(θ) + 2 ") + sub(r("Rad", True), "P,n") + r("(ℓ∘ℋ) + ") + sqrt(frac("ln(1/δ)", "2n")), 4)
    d.p(seg(88, None, "<i>C. Residual"), 0)
    d.h2("C. Residual Risk of a Detect-and-Repair Pipeline"); d.p(seg(88, "The formulation can be made"))
    hp = sup("h", "′")
    d.eq(hp + r(" = h(1 − ρs) + (1 − h)φκ"), 5); d.p("and the change relative to the draft is", 0)
    d.eq(r("Δ = ") + hp + r(" − h = −hρs + (1 − h)φκ"), 6); d.p("so the stage lowers risk only if", 0)
    d.eq(r("hρs > (1 − h)φκ."), 7)
    d.p(seg(92, None, "<i>D. Finite"))
    d.h2("D. Finite-Sample Implications for Detector Validation"); ps(d, 93)


def sec4(d):
    d.h1("IV. Retrieval and Verification Pipeline"); d.p(seg(94, "Fig. 1 shows"))
    d.fig(FIG / "orig_fig01.png", "Fig. 1. Workflow for hallucination detection and mitigation (adapted from [50]).", 2.9)
    d.h2("A. Retrieval Stage"); d.p(seg(96, "Fig. 2 shows", "Fig. 2. Full"))
    d.fig(FIG / "orig_fig02.png", "Fig. 2. Full RAG pipeline.", 2.8)
    d.p(seg(97, None, "<i>B. Chain"))
    d.h2("B. Chain-of-Verification"); d.p("CoVe [11] is applied in four stages."); ps(d, 98, 99, 100); d.p(seg(101, None, "<i>C. Retrieval"))
    d.h2("C. Retrieval-Grounded Verification"); d.p(seg(101, "In retrieval-grounded")); d.p(seg(102, None, "Fig. 3. RAG"))
    d.fig(FIG / "orig_fig03.png", "Fig. 3. RAG-grounded verification.", 2.9)
    d.h2("D. Verdict-to-Action Policy"); d.p(seg(102, "Table IV gives"))
    d.table("IV", "Verdict-to-Action Policy", ["Verification outcome", "Action on the claim"],
            [["Supported (high confidence)", "Claim is retained; citation or mild hedge is added"], ["Supported (low confidence, < 0.6)", "Claim is retained; epistemic hedge is added"],
             ["Partially supported", "Incorrect detail is replaced"], ["Contradicted", "Claim is replaced with verified content"],
             ["Unverifiable (specific claim)", "Claim is removed or refusal is added"], ["Unverifiable (low stakes)", "Claim is retained with hedge"]], align=["l", "l"])


def sec6_orig(d):
    d.h1("VI. Experimental Methodology"); d.p(seg(161, "The benchmark asks", "<i>A. Data"))
    d.h2("A. Data"); d.p(seg(161, "Two hundred questions", "<i>B. Stage A"))
    d.h2("B. Stage A: Detector Validation"); d.p(seg(161, "Twelve detector scores")); ps(d, 162); d.p(seg(163, None, "<i>C. Stage B"))
    d.h2("C. Stage B: Reduction Methods"); d.p(seg(163, "Five generator")); ps(d, 164); d.p(seg(165, None, "<i>D. Protocol"))
    d.h2("D. Protocol and Statistics"); d.p(seg(165, "The complete experiment")); ps(d, 166)
    d.table("VII", "Experimental Configuration of Stages A and B", ["Factor", "Setting"],
            [["Questions", "200 (20 from each of 10 dataset subsets)"], ["Labeled answers (Stage A)", "567, of which 206 hallucinated"],
             ["Detector scores", "12, from MiniCheck, SummaC, SelfCheckGPT, UQLM, and UQLM judge"], ["Screening bar", "AUROC ≥ 0.65"],
             ["Generator models", "llama3.2:3b; gemma3:4b; qwen2.5:7b; deepseek-r1:7b; gpt-oss:20b"],
             ["Conditions (Stage B)", "Baseline with context; closed-book; greedy decoding; Self-Refine (adapted); Chain-of-Verification; UQLM best answer"],
             ["Sampling detectors", "5 samples per question, temperature 1.0"], ["Judge model", "mistral:7b"],
             ["Runs", "4 on the same questions; fresh sampling; seed 42"], ["Unit of analysis", "1,000 question-model pairs per condition"]],
            widths=[1, 2.4], align=["l", "l"])
    d.table("VIII", "Dataset Subsets, Labeled Answers, and Detector AUROC by Subset", ["Subset", "Labeled", "Halluc.", "MiniCheck", "SummaC"],
            [["HaluEval QA", 40, 20, "0.723", "0.574"], ["HaluEval dialogue", 40, 20, "0.627", "0.676"], ["HaluEval summarization", 40, 20, "0.815", "0.752"],
             ["RAGTruth QA", 120, 16, "0.856", "0.661"], ["RAGTruth summary", 120, 22, "0.867", "0.632"], ["RAGTruth data-to-text", 120, 74, "0.726", "0.603"],
             ["HaluBench DROP", 20, 6, "0.500", "0.619"], ["HaluBench FinanceBench", 20, 7, "0.220", "0.500"], ["HaluBench CovidQA", 27, 10, "0.882", "0.818"], ["HaluBench PubMedQA", 20, 11, "0.768", "0.909"]],
            "Each subset has 20 questions. Labeled: answers supplied by the dataset; Halluc.: of them labeled hallucinated. The last two columns are AUROC within the subset.", [2, .9, .8, 1, .9])
    d.h2("E. Supplementary Detector Study"); ps(d, 184, 185)


def sec7_orig(d):
    d.h1("VII. Results")
    d.h2("A. Stage A: Which Detectors Separate the Labeled Answers?"); d.p(seg(186, "Table IX and"))
    d.table("IX", "Stage A: Detector Scores Ranked by AUROC on Labeled Answers", ["Detector", "AUROC", "Range", "AUPRC", "F1"],
            [["MiniCheck", "0.798", "—", "0.697", "0.628"], ["SummaC", "0.678", "—", "0.472", "0.584"], ["UQLM non-contradiction", "0.662", "0.615–0.692", "0.566", "0.328"],
             ["SelfCheckGPT NLI", "0.648", "0.617–0.700", "0.569", "0.485"], ["SelfCheckGPT LLM-prompt", "0.641", "0.603–0.665", "0.504", "0.419"], ["UQLM BERTScore", "0.630", "0.579–0.688", "0.451", "0.000"],
             ["UQLM entailment", "0.625", "0.597–0.652", "0.529", "0.543"], ["SelfCheckGPT n-gram", "0.594", "0.592–0.597", "0.481", "0.527"], ["UQLM cosine similarity", "0.575", "0.513–0.644", "0.430", "0.002"],
             ["SelfCheckGPT BERTScore", "0.572", "0.518–0.648", "0.416", "0.548"], ["UQLM LLM judge", "0.544", "—", "0.416", "0.187"], ["UQLM semantic entropy", "0.542", "0.528–0.565", "0.377", "0.345"]],
            "Bold: passed the AUROC ≥ 0.65 screen. Range: lowest and highest AUROC across the five generator models whose samples the detector used (not a confidence interval); context-based detectors do not depend on a generator model. F1 uses an uncalibrated threshold.",
            [2, .8, 1.2, .8, .7], bold_rows=(0, 1, 2))
    d.fig(FIG / "orig_fig07.png", "Fig. 7. Stage A detector AUROC on 567 labeled answers. Dark bars passed the 0.65 screen. Whiskers span the five generator models for sampling-based detectors.")
    ps(d, 198, 199); d.p(seg(200, None, "<i>B. Baseline"))
    d.h2("B. Baseline Risk"); d.p(seg(200, "Table X gives"))
    d.table("X", "Baseline Risk by Model Under the Three Validated Detectors (Lower Is Better)", ["Model", "MiniCheck", "SummaC", "UQLM non-contr."],
            [["llama3.2-3b", "0.524", "0.651", "0.066"], ["gemma3-4b", "0.434", "0.571", "0.033"], ["qwen2.5-7b", "0.502", "0.664", "0.052"], ["deepseek-r1-7b", "0.592", "0.684", "0.073"], ["gpt-oss-20b", "0.555", "0.673", "0.058"], ["All models", "0.522", "0.649", "0.056"]], bold_rows=(5,))
    d.h2("C. Effect of Each Condition"); d.p("Table XI and Fig. 8 report the paired change in risk for each condition under each validated detector.")
    R = [["Closed book", "MC", "0.522", "0.801", "+0.280 [+0.245, +0.318]*", "21/79"], ["", "SC", "0.649", "0.715", "+0.066 [+0.048, +0.084]*", "33/65"], ["", "NC", "0.056", "0.282", "+0.225 [+0.197, +0.256]*", "12/88"],
         ["Greedy decoding", "MC", "0.522", "0.507", "−0.015 [−0.026, −0.003]*", "46/39"], ["", "SC", "0.649", "0.646", "−0.002 [−0.008, +0.003]", "40/44"], ["", "NC", "0.056", "0.052", "−0.005 [−0.008, −0.001]*", "52/37"],
         ["Self-Refine (adapted)", "MC", "0.522", "0.515", "−0.007 [−0.016, +0.002]", "32/25"], ["", "SC", "0.649", "0.647", "−0.002 [−0.008, +0.003]", "32/27"], ["", "NC", "0.056", "0.075", "+0.019 [+0.013, +0.025]*", "21/39"],
         ["Chain-of-Verif.", "MC", "0.521", "0.551", "+0.030 [+0.019, +0.041]*", "38/51"], ["", "SC", "0.649", "0.661", "+0.012 [+0.007, +0.018]*", "42/46"], ["", "NC", "0.056", "0.088", "+0.032 [+0.023, +0.041]*", "32/60"],
         ["UQLM best answer", "MC", "0.522", "0.557", "+0.036 [+0.027, +0.044]*", "33/50"], ["", "SC", "0.649", "0.647", "−0.002 [−0.005, +0.002]", "39/41"], ["", "NC", "0.056", "0.048", "−0.008 [−0.010, −0.005]*", "44/40"]]
    d.table("XI", "Stage B: Paired Change in Risk Versus Baseline (Negative = Lower Risk)", ["Condition", "Det.", "Base", "Meth.", "Change [95% CI]", "B/W %"], R,
            "MC: MiniCheck; SC: SummaC; NC: UQLM non-contradiction. B/W: share of the 1,000 question-model pairs that became better/worse. *95% CI excludes zero. Chain-of-Verification has 3,998 completed observations; all other conditions have 4,000.", [1.15, .5, .6, .6, 1.75, .65], size=7)
    d.fig(FIG / "orig_fig08.png", "Fig. 8. Mean paired change in risk versus baseline for the four candidate methods under the three validated detectors, with 95% confidence intervals. Filled markers: interval excludes zero.")
    ps(d, 232, 233, 234, 235); d.p(seg(236, None, "<i>D. Results"))
    d.h2("D. Results by Model and by Dataset"); d.p(seg(236, "Table XII and"))
    d.table("XII", "MiniCheck Risk Change by Model (Negative = Lower Risk)", ["Condition", "llama3.2", "gemma3", "qwen2.5", "deepseek", "gpt-oss"],
            [["Closed book", "+0.299*", "+0.274*", "+0.290*", "+0.296*", "+0.240*"], ["Greedy", "−0.027", "−0.005", "−0.004", "−0.024", "−0.013"], ["Self-Refine", "−0.031*", "+0.007", "0.000", "+0.000", "−0.011"],
             ["CoVe", "+0.028", "+0.018", "+0.002", "+0.048*", "+0.054*"], ["UQLM best", "+0.049*", "+0.004", "+0.021*", "+0.070*", "+0.034*"]], "200 questions per model. *95% CI excludes zero. CoVe: Chain-of-Verification.", [1.2, 1, 1, 1, 1, 1])
    d.fig(FIG / "orig_fig09.png", "Fig. 9. MiniCheck risk change by condition and model. Asterisks mark cells whose 95% confidence interval excludes zero.")
    d.p(seg(241))
    d.table("XIII", "MiniCheck Risk Change by Dataset Subset (Negative = Lower Risk)", ["Subset", "CB", "Greedy", "SR", "CoVe", "UQLM"],
            [["HaluEval QA", "+0.490*", "−0.005", "+0.015", "+0.053*", "+0.004"], ["HaluEval dialogue", "+0.250*", "−0.019", "−0.018", "+0.003", "+0.018"], ["HaluEval summarization", "+0.126*", "+0.002", "−0.033", "+0.002", "+0.065*"],
             ["RAGTruth QA", "+0.479*", "−0.054*", "−0.018", "+0.051*", "+0.049*"], ["RAGTruth summary", "+0.458*", "−0.039*", "−0.007", "+0.034", "+0.067*"], ["RAGTruth data-to-text", "−0.050*", "−0.001", "−0.005", "−0.001", "+0.005"],
             ["HaluBench DROP", "+0.161*", "−0.021", "−0.019", "−0.013", "+0.030*"], ["HaluBench FinanceBench", "+0.080*", "−0.028", "+0.005", "+0.013", "+0.006"], ["HaluBench CovidQA", "+0.440*", "+0.004", "+0.002", "+0.081*", "+0.054*"], ["HaluBench PubMedQA", "+0.363*", "+0.016", "+0.009", "+0.076*", "+0.059*"]],
            "CB: closed-book; SR: Self-Refine (adapted); CoVe: Chain-of-Verification; UQLM: UQLM best answer. 100 question-model pairs per subset. *95% CI excludes zero.", [1.9, 1, 1, .95, 1, 1], size=7)
    d.h2("E. Latency"); d.p(seg(248, "Table XIV and"))
    d.table("XIV", "Time per Answer, All Models", ["Condition", "Mean s", "Median s", "90th pct. s", "Calls", "× base"],
            [["Baseline", "4.33", "2.16", "11.40", "1.00", "1.00"], ["Greedy decoding", "3.99", "1.83", "11.12", "1.00", "0.92"], ["Closed book", "3.57", "1.31", "10.46", "1.00", "0.82"],
             ["Self-Refine (adapted)", "9.33", "4.60", "22.11", "2.98", "2.16"], ["Chain-of-Verification", "19.62", "7.72", "63.87", "6.12", "4.53"], ["UQLM best answer", "0.45", "0.31", "0.89", "0.00", "0.10"]],
            "Calls: mean number of model calls per answer. UQLM best answer excludes the time to draw the samples it selects from.", [1.8, .9, 1, 1.1, .8, .9])
    d.fig(FIG / "orig_fig10.png", "Fig. 10. Mean and median seconds per answer by condition, all models.")
    d.p(seg(253))
    d.fig(FIG / "orig_fig11.png", "Fig. 11. Latency versus MiniCheck risk change for the four candidate methods, with 95% confidence intervals. Filled markers: interval excludes zero. UQLM best answer excludes sampling time.")
    d.h2("F. Reliability and Repeatability"); d.p(seg(255, "Table XV reports"))
    d.table("XV", "Answer Consistency Across Four Runs, Averaged Over Models", ["Condition", "Similarity across runs", "Identical in every run"],
            [["Baseline (with context)", "0.657", "12.5%"], ["Closed book (no context)", "0.598", "5.7%"], ["Greedy decoding", "0.913", "53.0%"], ["Self-Refine (adapted)", "0.604", "8.5%"], ["Chain-of-Verification", "0.559", "6.6%"], ["UQLM best answer", "0.644", "16.5%"]], widths=[1.6, 1, 1])
    d.p(seg(261, None, "<i>G. Summary"))
    d.h2("G. Summary of Stages A and B"); d.p("Table XVI condenses the results.")
    d.table("XVI", "Summary of Empirical Findings, Stages A and B", ["Question", "Finding"],
            [["Which detectors work?", "3 of 12 scores reach AUROC 0.65: MiniCheck 0.798, SummaC 0.678, UQLM non-contradiction 0.662. LLM judge 0.544"],
             ["Grounding context", "Removing it raises MiniCheck risk by +0.280 (0.522 to 0.801); all three detectors agree; present in all five models"],
             ["Greedy decoding", "Small decrease (−0.015 MiniCheck); two of three detectors agree"], ["Self-Refine (adapted)", "No clear change under MiniCheck and SummaC; 2.2× latency"],
             ["Chain-of-Verification", "Higher risk under all three detectors (+0.030 MiniCheck); 4.5× latency"], ["UQLM best answer", "Detectors disagree; higher risk under MiniCheck (+0.036)"]], widths=[1, 2.4], align=["l", "l"])
    d.h2("H. Supplementary Study: Detector Families on TechQA and Synthetic Data"); ps(d, 280, 281, 282, 283)
    F = [["TechQA", "Token similarity", "0.228", "0.228", "0.228", "0.228"], ["", "Semantic similarity", "0.453", "0.453", "0.453", "0.453"], ["", "LLM prompt-based", "0.461", "0.484", "0.521", "0.423"], ["", "BERT stochastic", "0.517", "0.449", "0.384", "0.496"], ["", "Ensemble", "0.449", "0.433", "0.457", "0.391"],
         ["Synthetic", "Token similarity", "0.963", "0.963", "0.963", "0.963"], ["", "Semantic similarity", "0.786", "0.786", "0.786", "0.786"], ["", "LLM prompt-based", "1.000", "0.952", "0.835", "1.000"], ["", "BERT stochastic", "0.710", "0.813", "0.690", "0.850"], ["", "Ensemble", "1.000", "0.965", "0.789", "1.000"]]
    d.table("XVII", "Supplementary Study: Detector AUROC by Model and Dataset", ["Dataset", "Detector", "llama3", "gemma4", "qwen2.5", "gpt-oss"], F,
            "Token and semantic similarity use no language model, so their values are identical across models. TechQA: 314 answers (183 hallucinated); 95% confidence half-width about ±0.065 [49]. Synthetic: 400 answers built from 16 distinct question–answer pairs. Model tags as served by Ollama.", [.9, 1.5, .8, .8, .8, .8], align=["l", "l", "c", "c", "c", "c"])
    d.fig(FIG / "orig_fig12.png", "Fig. 12. Supplementary study: AUROC of each detector family on the synthetic set and on RAGBench TechQA. Large markers: mean over the four models; ticks and bars: individual models (token and semantic similarity use no model). Dashed line: chance.")


def references():
    """The 61 references of the original, in order."""
    import fitz
    src = "/home/echomind/.claude/uploads/local_4ed7e18d-747b-40c6-a5de-b051c4e76e1d/HallucinationAHAF_Rawal_11-25-2026.pdf"
    f = HERE / "original_references.json"
    if f.exists(): return json.loads(f.read_text())
    doc, lines = fitz.open(src), []
    for pn in (20, 21):
        L = []
        for b in doc[pn].get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                t = "".join(f"<i>{s['text']}</i>" if "Italic" in s["font"] and s["text"].strip() else s["text"] for s in l["spans"])
                if t.strip() and max(s["size"] for s in l["spans"]) < 12: L.append((int(l["bbox"][0] > 303), round(l["bbox"][1]), l["bbox"][0], t))
        lines += [x[3] for x in sorted(L)]
    i0 = next(i for i, x in enumerate(lines) if x.strip() == "REFERENCES"); lines = lines[i0 + 1:]
    t = re.sub(r"\s+", " ", " ".join(lines)); t = re.sub(r"</i>(\s*)<i>", r"\1", t)
    out = []
    for n in range(1, 62):
        a = t.index(f"[{n}]"); b = t.index(f"[{n + 1}]") if n < 61 else len(t)
        x = t[a + len(f"[{n}]"):b].strip(); x = re.sub(r"(\w)- (\w)", r"\1-\2", x); out.append(x)
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False)); return out
