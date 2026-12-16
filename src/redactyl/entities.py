"""Entity types and the Span record every detector produces."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Entity(str, Enum):
    # --- found by the model (context needed) ---
    PERSON = "PERSON"
    ADDRESS = "ADDRESS"
    MEDICAL_CONDITION = "MEDICAL_CONDITION"
    MEDICATION = "MEDICATION"

    # --- found by rules / validators ---
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    CREDIT_CARD = "CREDIT_CARD"
    IBAN = "IBAN"
    SSN = "SSN"
    NHS_NUMBER = "NHS_NUMBER"
    IP_ADDRESS = "IP_ADDRESS"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    MEDICAL_RECORD_NUMBER = "MEDICAL_RECORD_NUMBER"
    HEALTH_INSURANCE_ID = "HEALTH_INSURANCE_ID"

    # --- secrets ---
    API_KEY = "API_KEY"
    PASSWORD = "PASSWORD"
    PRIVATE_KEY = "PRIVATE_KEY"
    CONNECTION_STRING = "CONNECTION_STRING"
    JWT = "JWT"


# Labels the token-classification model is trained on (BIO scheme).
MODEL_ENTITIES: tuple[Entity, ...] = (
    Entity.PERSON,
    Entity.ADDRESS,
    Entity.MEDICAL_CONDITION,
    Entity.MEDICATION,
)

SECRET_ENTITIES = frozenset(
    {Entity.API_KEY, Entity.PASSWORD, Entity.PRIVATE_KEY, Entity.CONNECTION_STRING, Entity.JWT}
)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    entity: Entity
    score: float = 1.0
    source: str = "rule"

    def text(self, s: str) -> str:
        return s[self.start : self.end]

    def __len__(self) -> int:
        return self.end - self.start
