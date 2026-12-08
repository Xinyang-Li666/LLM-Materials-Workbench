"""Offline metrics for fixed annotations. Real adapters are deferred to P1 and later."""

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from statistics import fmean

from .chunking import Chunk
from .evidence import EvidenceRef, KnowledgeError, _check_count, _check_sha256, _json
from .retrieval import RetrievedEvidence

RankedEvidence = Chunk | EvidenceRef | RetrievedEvidence


@dataclass(frozen=True, slots=True)
class EvidenceLocation:
    """A source locator with an optional half-open range within the located block."""

    sha256: str
    page: int | None = None
    paragraph: int | None = None
    table: int | None = None
    start: int | None = None
    end: int | None = None

    def __post_init__(self) -> None:
        _check_sha256(self.sha256)
        locators = (self.page, self.paragraph, self.table)
        if all(value is None for value in locators):
            raise KnowledgeError("INVALID_PARAMETER", "annotation needs a source locator")
        for value in locators:
            if value is not None:
                _check_count(value, "source locator")
        if self.start is not None or self.end is not None:
            _check_count(self.start, "character start", minimum=0)
            _check_count(self.end, "character end", minimum=self.start + 1)

    def matches(self, ref: EvidenceRef, window: tuple[int, int] | None) -> bool:
        """Require all annotated locators and positive overlap for ranged labels."""
        return (
            ref.sha256 == self.sha256
            and all(
                expected is None or expected == actual
                for expected, actual in (
                    (self.page, ref.page),
                    (self.paragraph, ref.paragraph),
                    (self.table, ref.table),
                )
            )
            and (
                self.start is None
                or (window is not None and window[0] < self.end and self.start < window[1])
            )
        )


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Fixed relevant source locations and expected JSON field values for one query."""

    case_id: str
    relevant: frozenset[EvidenceLocation]
    fields: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class FieldScores:
    """Exact field matches, predictions, and expected fields pooled across cases."""

    matched: int
    predicted: int
    expected: int

    @property
    def precision(self) -> float:
        """Return exact matches divided by predicted fields, or zero for an empty set."""
        return self.matched / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        """Return exact matches divided by annotated fields, or zero for an empty set."""
        return self.matched / self.expected if self.expected else 0.0


@dataclass(frozen=True, slots=True)
class EvalResult:
    """Macro retrieval recall and micro field counts over a fixed annotation set."""

    recall_at_k: float
    fields: FieldScores
    case_count: int


def recall_at_k(ranked: Sequence[RankedEvidence], relevant: Set[EvidenceLocation], k: int) -> float:
    """Count each matching annotation once among the first k ranked positions."""
    _check_count(k, "k")
    if not relevant:
        raise KnowledgeError("INVALID_PARAMETER", "relevant annotations cannot be empty")
    matched = set()
    for item in ranked[:k]:
        if isinstance(item, Chunk):
            ref, window = item.evidence, (item.start, item.end)
        elif isinstance(item, RetrievedEvidence):
            ref, window = item.ref, item.char_range
        else:
            ref, window = item, None
        matched.update(label for label in relevant - matched if label.matches(ref, window))
    return len(matched) / len(relevant)


def score_fields(
    predicted: Mapping[str, object],
    expected: Mapping[str, object],
) -> FieldScores:
    """Require exact field names and exact JSON values, including value types."""
    matches = sum(
        _json(predicted[key]) == _json(expected[key]) for key in predicted.keys() & expected.keys()
    )
    return FieldScores(matches, len(predicted), len(expected))


def evaluate(
    cases: Sequence[EvalCase],
    rankings: Mapping[str, Sequence[RankedEvidence]],
    predictions: Mapping[str, Mapping[str, object]],
    *,
    k: int,
) -> EvalResult:
    """Evaluate fixed annotations; missing outputs are scored as empty."""
    _check_count(k, "k")
    if len({case.case_id for case in cases}) != len(cases):
        raise KnowledgeError("INVALID_PARAMETER", "duplicate evaluation case ID")
    retrieval = [recall_at_k(rankings.get(case.case_id, ()), case.relevant, k) for case in cases]
    scores = [score_fields(predictions.get(case.case_id, {}), case.fields) for case in cases]
    totals = FieldScores(
        sum(score.matched for score in scores),
        sum(score.predicted for score in scores),
        sum(score.expected for score in scores),
    )
    return EvalResult(fmean(retrieval) if retrieval else 0.0, totals, len(cases))
