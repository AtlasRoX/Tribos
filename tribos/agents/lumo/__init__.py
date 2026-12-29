"""Lumo Admission Gate: deterministic, source-weighted admission of retrieved evidence for language models."""

from .admission import (
           Dispute,
           Fact,
           GateResult,
           Variant,
           calibrate,
           gate,
           is_self_referential,
)
from .answers import Candidate, Verdict, weigh_answers
from .quantities import Quantity
from .relation import relate, variant
from .screen import instruction_in
from .sources import SOURCE_WEIGHTS, passage_class, url_class
from .text import split_sentences

__version__ = "1.5.0"

__all__ = ["SOURCE_WEIGHTS", "Candidate", "Dispute", "Fact", "GateResult", "Quantity", "Variant", "Verdict", "__version__", "calibrate", "gate", "instruction_in",
           "is_self_referential", "passage_class", "relate", "split_sentences", "url_class",
           "variant", "weigh_answers"]
