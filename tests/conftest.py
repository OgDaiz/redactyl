import re

import pytest

from redactyl.detectors import Ensemble, RuleDetector
from redactyl.entities import Entity, Span
from redactyl.redactor import Redactor


class FakeModel:
    """Stands in for the ONNX model: tags a fixed gazetteer of names/conditions."""

    name = "model"
    TERMS = {
        "Ada Lovelace": Entity.PERSON,
        "Chidi Okonkwo": Entity.PERSON,
        "Grace": Entity.PERSON,
        "type 2 diabetes": Entity.MEDICAL_CONDITION,
        "metformin": Entity.MEDICATION,
        "14 Allen Avenue, Ikeja": Entity.ADDRESS,
    }

    def detect(self, text):
        out = []
        for term, ent in self.TERMS.items():
            for m in re.finditer(re.escape(term), text):
                out.append(Span(m.start(), m.end(), ent, 0.95, "model"))
        return out


@pytest.fixture
def redactor():
    return Redactor(Ensemble([RuleDetector(), FakeModel()]))


@pytest.fixture
def synth_redactor():
    return Redactor(Ensemble([RuleDetector(), FakeModel()]), mode="synthetic")
