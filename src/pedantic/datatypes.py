import datetime
from enum import Enum
from typing import Literal
from pydantic import BaseModel

from pedantic.dataset_creation.rejection_schema import (
    indefiniteness_categories,
    IndefinitenessCategoryEnum as IndefinitenessCategoryEnumOriginal,
)

IndefinitenessCategoryEnum = Enum(
    "IndefinitenessCategoryEnum",
    {ic.key: ic.value for ic in indefiniteness_categories if ic.key not in {"dependence", "other"}},
)


class ClaimRecitationOccurrence(BaseModel):
    start: int
    stop: int
    text: str


class ClaimRecitation(BaseModel):
    cited_text: str
    occurrences: list[ClaimRecitationOccurrence]


class RejectionReason(BaseModel):
    usc_code: str
    category: IndefinitenessCategoryEnumOriginal  # type: ignore
    reason_text: str
    claim_recitations: list[ClaimRecitation]
    p_indefinite: float

    model_config = {"use_enum_values": True}


class ClaimExamination(BaseModel):
    claim: int
    rejection_reasons: list[RejectionReason]
    p_indefinite: float

    def is_indefinite(self, threshold=0.5) -> bool:
        return self.p_indefinite >= threshold


class Claim(BaseModel):
    number: int
    text: str
    parents: list[int]
    independent: bool
    canceled: bool


class Section(BaseModel):
    heading: str
    paragraphs: list[str]


class Application(BaseModel):
    number: str
    claims: dict[int, Claim]
    specification: list[Section]
    rejections: dict[int, ClaimExamination]
    dataset_split: Literal["train", "test", "val"]
    filing_date: datetime.datetime


class Sample(BaseModel):
    application: Application
    claim_number: int

    @property
    def id(self):
        return f"{self.application.number}-{self.claim_number}"

    @property
    def claim(self):
        return self.application.claims[self.claim_number]

    @property
    def specification(self):
        return self.application.specification

    @property
    def rejection(self):
        return self.application.rejections.get(
            self.claim_number,
            ClaimExamination(claim=self.claim_number, rejection_reasons=[], p_indefinite=0.0),
        )

    @property
    def dataset_split(self):
        return self.application.dataset_split

    @property
    def is_indefinite(self):
        return self.claim_number in self.application.rejections
