from .base import EvaluationContext, EvaluationResult, Evaluator
from .diversity import DiversityEvaluator
from .judge import AlignmentEvaluator, CorrectnessEvaluator
from .length import ContextLengthEvaluator
from .naturalness import NaturalnessEvaluator
from .redundancy import RedundancyEvaluator

EVALUATORS = {
    evaluator.name: evaluator
    for evaluator in (
        CorrectnessEvaluator,
        NaturalnessEvaluator,
        AlignmentEvaluator,
        DiversityEvaluator,
        ContextLengthEvaluator,
        RedundancyEvaluator,
    )
}

__all__ = ["EVALUATORS", "EvaluationContext", "EvaluationResult", "Evaluator"]
