"""Test doubles."""
from dataclasses import dataclass

from ahaf import Evaluator, HRSComponents, hrs
from ahaf.records import Evaluation, Verdict


@dataclass
class FixedEvaluator(Evaluator):
    """Evaluator that ignores the evidence and reports fixed components (e.g. a faulty or broken detector)."""
    fixed: HRSComponents = None
    fixed_verdict: Verdict = Verdict.NO_COVERAGE

    def evaluate(self, resp, ctx):
        return Evaluation(self.agent_id, self.family, resp.model_id,
                          [self.fixed_verdict] * len(resp.claims), self.fixed, hrs(self.fixed))
