"""Periodic, storage-agnostic score tuning for analyzer recommendations.

The analyzer's human verdicts are useful feedback, but they are only a proxy for
the underlying improvement goal.  This module therefore accepts fully loaded
label and recommendation rows, fits only in a periodic batch, and validates the
fit on a held-out gold slice before returning any proposed recommendation updates.
It neither persists state nor exposes a per-verdict update path.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from aido.analyzer.calibration import CalibrationConfig
from aido.analyzer.deterministic import MUST_FIX
from aido.analyzer.recommendations import Recommendation, score_recommendation
from aido.analyzer.shadow import RUBRICS


class MustFixAuthorityError(ValueError):
    """Raised when a non-deterministic recommendation is given must-fix authority."""


@dataclass(frozen=True)
class TuningConfig:
    """Controls for one periodic tuning batch (config over hardcoded values).

    ``calibration`` deliberately reuses :class:`CalibrationConfig`, including its
    ``minimum_label_floor``.  The tuning and calibration gates therefore cannot
    disagree about how much per-rubric evidence is enough to adjust automatically.
    """

    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    few_shot_exemplars_per_verdict: int = 2
    proxy_gold_drift_threshold: float = 0.1
    platt_l2: float = 0.1
    platt_max_iterations: int = 50

    def __post_init__(self) -> None:
        if self.few_shot_exemplars_per_verdict < 1:
            raise ValueError("few_shot_exemplars_per_verdict must be at least 1")
        if self.proxy_gold_drift_threshold < 0.0:
            raise ValueError("proxy_gold_drift_threshold must not be negative")
        if self.platt_l2 <= 0.0:
            raise ValueError("platt_l2 must be positive")
        if self.platt_max_iterations < 1:
            raise ValueError("platt_max_iterations must be at least 1")


@dataclass(frozen=True)
class FewShotExemplar:
    """A stored human correction selected for the next prompt/rubric revision."""

    rec_id: str
    human_verdict: str
    actioned: bool


@dataclass(frozen=True)
class PlattParameters:
    """The two parameters of ``sigmoid(slope * logit(confidence) + intercept)``."""

    slope: float
    intercept: float


@dataclass(frozen=True)
class RubricTuningResult:
    """Observable result of assessing one rubric during a periodic tuning pass."""

    rubric: str
    status: Literal["tuned", "skipped_label_floor", "skipped_outcome_balance", "drift_detected"]
    training_label_count: int
    gold_label_count: int
    recalibration_method: Literal["platt"] | None
    platt_parameters: PlattParameters | None
    exemplars: tuple[FewShotExemplar, ...]
    prompt_rubric_guidance: str | None
    proxy_improvement: float | None
    gold_improvement: float | None


@dataclass(frozen=True)
class TuningPassResult:
    """The proposed updates and observable safety outcome for one whole batch."""

    status: Literal["completed", "skipped", "halted"]
    rubrics: tuple[RubricTuningResult, ...]
    recommendations: tuple[Recommendation, ...]


def _validate_rubric(rubric: str) -> None:
    if rubric not in RUBRICS:
        raise ValueError(f"Unknown analyzer rubric: {rubric}")


def _score(label: Mapping[str, Any]) -> float:
    score = label.get("original_confidence")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError("tuning label missing original_confidence")
    score = float(score)
    if not 0.0 <= score <= 1.0:
        raise ValueError("original_confidence must be between 0 and 1")
    return score


def _outcome(label: Mapping[str, Any]) -> bool | None:
    """Return the implemented-accept/reject signal, excluding unfinished accepts."""
    verdict = label.get("human_verdict")
    if verdict == "accept" and label.get("actioned") is True:
        return True
    if verdict == "reject":
        return False
    return None


def _eligible_labels(labels: Iterable[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
    eligible: list[Mapping[str, Any]] = []
    for label in labels:
        rubric = label.get("rubric")
        if not isinstance(rubric, str):
            raise TypeError("tuning label missing rubric")
        _validate_rubric(rubric)
        if _outcome(label) is not None:
            _score(label)
            eligible.append(label)
    return tuple(eligible)


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _logit(probability: float) -> float:
    """Map a bounded confidence to the unbounded score Platt scaling calibrates."""
    clipped = min(max(probability, 1e-6), 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))


def _fit_platt(examples: Iterable[Mapping[str, Any]], config: TuningConfig) -> PlattParameters:
    """Fit a regularized two-parameter logistic calibration without ML dependencies."""
    pairs = [(_score(example), _outcome(example)) for example in examples]
    if len({outcome for _, outcome in pairs}) < 2:
        raise ValueError("Platt scaling requires both accepted and rejected labels")

    slope = 1.0
    intercept = 0.0
    for _ in range(config.platt_max_iterations):
        gradient_slope = config.platt_l2 * slope
        gradient_intercept = config.platt_l2 * intercept
        hessian_slope = config.platt_l2
        hessian_cross = 0.0
        hessian_intercept = config.platt_l2
        for score, outcome in pairs:
            feature = _logit(score)
            probability = _sigmoid(slope * feature + intercept)
            error = probability - float(outcome)
            curvature = probability * (1.0 - probability)
            gradient_slope += error * feature
            gradient_intercept += error
            hessian_slope += curvature * feature * feature
            hessian_cross += curvature * feature
            hessian_intercept += curvature

        determinant = hessian_slope * hessian_intercept - hessian_cross * hessian_cross
        slope_step = (
            hessian_intercept * gradient_slope - hessian_cross * gradient_intercept
        ) / determinant
        intercept_step = (
            hessian_slope * gradient_intercept - hessian_cross * gradient_slope
        ) / determinant
        slope -= slope_step
        intercept -= intercept_step
        if max(abs(slope_step), abs(intercept_step)) < 1e-8:
            break
    return PlattParameters(slope, intercept)


def _brier_score(
    examples: Iterable[Mapping[str, Any]], parameters: PlattParameters | None
) -> float:
    pairs = [(_score(example), _outcome(example)) for example in examples]
    if not pairs:
        raise ValueError("Brier score requires at least one label")
    errors = []
    for score, outcome in pairs:
        prediction = score
        if parameters is not None:
            prediction = _sigmoid(parameters.slope * _logit(score) + parameters.intercept)
        errors.append((prediction - float(outcome)) ** 2)
    return sum(errors) / len(errors)


def _exemplars(
    labels: Iterable[Mapping[str, Any]], config: TuningConfig
) -> tuple[FewShotExemplar, ...]:
    selected: list[FewShotExemplar] = []
    for outcome in (True, False):
        candidates = sorted(
            (label for label in labels if _outcome(label) is outcome),
            key=lambda label: str(label.get("rec_id", "")),
        )
        selected.extend(
            FewShotExemplar(
                rec_id=str(label.get("rec_id", "")),
                human_verdict=str(label["human_verdict"]),
                actioned=label.get("actioned") is True,
            )
            for label in candidates[: config.few_shot_exemplars_per_verdict]
        )
    return tuple(selected)


def _guidance(rubric: str, exemplars: tuple[FewShotExemplar, ...]) -> str:
    accepted = [exemplar.rec_id for exemplar in exemplars if exemplar.actioned]
    rejected = [exemplar.rec_id for exemplar in exemplars if not exemplar.actioned]
    return (
        f"For {rubric}, require trace evidence that distinguishes implemented accepts "
        f"({', '.join(accepted)}) from rejects ({', '.join(rejected)}); use these "
        "counterexamples as few-shot rubric guidance without changing severity authority."
    )


def _as_recommendation(value: Recommendation | Mapping[str, Any]) -> Recommendation:
    if isinstance(value, Recommendation):
        return value
    return Recommendation(**value)


def _assert_must_fix_floor(recommendations: Iterable[Recommendation]) -> None:
    for recommendation in recommendations:
        if recommendation.severity == MUST_FIX and not recommendation.corroborated:
            raise MustFixAuthorityError(
                "must-fix authority requires tier-1 deterministic corroboration"
            )


def run_tuning_pass(
    training_labels: Iterable[Mapping[str, Any]],
    held_out_gold: Iterable[Mapping[str, Any]],
    recommendations: Iterable[Recommendation | Mapping[str, Any]],
    config: TuningConfig | None = None,
) -> TuningPassResult:
    """Run one periodic batch and return proposed, non-persisted score adjustments.

    Labels are ``analyzer_labels``-shaped mappings with an added
    ``original_confidence`` score snapshot.  ``training_labels`` supplies only
    the fitting proxy; ``held_out_gold`` is never fitted and detects proxy-gaming
    drift.  The function has no persistent state and deliberately accepts batches
    rather than individual verdicts, making online per-verdict adjustment
    structurally unavailable.
    """
    config = config or TuningConfig()
    training = _eligible_labels(training_labels)
    gold = _eligible_labels(held_out_gold)
    current = tuple(_as_recommendation(recommendation) for recommendation in recommendations)

    training_by_rubric: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    gold_by_rubric: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for label in training:
        training_by_rubric[str(label["rubric"])].append(label)
    for label in gold:
        gold_by_rubric[str(label["rubric"])].append(label)

    results: list[RubricTuningResult] = []
    parameters_by_rubric: dict[str, PlattParameters] = {}
    drift_detected = False
    for rubric in sorted(set(training_by_rubric) | set(gold_by_rubric)):
        rubric_training = training_by_rubric[rubric]
        rubric_gold = gold_by_rubric[rubric]
        if (
            len(rubric_training) < config.calibration.minimum_label_floor
            or len(rubric_gold) < config.calibration.minimum_label_floor
        ):
            results.append(
                RubricTuningResult(
                    rubric=rubric,
                    status="skipped_label_floor",
                    training_label_count=len(rubric_training),
                    gold_label_count=len(rubric_gold),
                    recalibration_method=None,
                    platt_parameters=None,
                    exemplars=(),
                    prompt_rubric_guidance=None,
                    proxy_improvement=None,
                    gold_improvement=None,
                )
            )
            continue
        if len({_outcome(label) for label in rubric_training}) < 2:
            results.append(
                RubricTuningResult(
                    rubric=rubric,
                    status="skipped_outcome_balance",
                    training_label_count=len(rubric_training),
                    gold_label_count=len(rubric_gold),
                    recalibration_method=None,
                    platt_parameters=None,
                    exemplars=(),
                    prompt_rubric_guidance=None,
                    proxy_improvement=None,
                    gold_improvement=None,
                )
            )
            continue

        parameters = _fit_platt(rubric_training, config)
        proxy_improvement = _brier_score(rubric_training, None) - _brier_score(
            rubric_training, parameters
        )
        gold_improvement = _brier_score(rubric_gold, None) - _brier_score(rubric_gold, parameters)
        is_drifted = (
            proxy_improvement > 0.0
            and gold_improvement < 0.0
            and proxy_improvement - gold_improvement > config.proxy_gold_drift_threshold
        )
        exemplars = _exemplars(rubric_training, config)
        results.append(
            RubricTuningResult(
                rubric=rubric,
                status="drift_detected" if is_drifted else "tuned",
                training_label_count=len(rubric_training),
                gold_label_count=len(rubric_gold),
                recalibration_method="platt",
                platt_parameters=parameters,
                exemplars=exemplars,
                prompt_rubric_guidance=_guidance(rubric, exemplars),
                proxy_improvement=proxy_improvement,
                gold_improvement=gold_improvement,
            )
        )
        if is_drifted:
            drift_detected = True
        else:
            parameters_by_rubric[rubric] = parameters

    if drift_detected:
        return TuningPassResult("halted", tuple(results), ())
    if not parameters_by_rubric:
        return TuningPassResult("skipped", tuple(results), ())

    adjusted = []
    for recommendation in current:
        parameters = parameters_by_rubric.get(recommendation.rubric)
        if parameters is None:
            continue
        _assert_must_fix_floor((recommendation,))
        adjusted.append(
            score_recommendation(
                replace(
                    recommendation,
                    confidence=_sigmoid(
                        parameters.slope * _logit(recommendation.confidence) + parameters.intercept
                    ),
                    severity=recommendation.severity,
                )
            )
        )
    return TuningPassResult("completed", tuple(results), tuple(adjusted))
