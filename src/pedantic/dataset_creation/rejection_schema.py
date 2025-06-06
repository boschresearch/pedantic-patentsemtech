import json
from enum import Enum
import re

import jsonref
from pydantic import BaseModel, Field, model_validator


class IndefinitenessCategory(BaseModel):
    key: str
    description: str
    example: str

    @property
    def value(self) -> str:
        return self.key.replace("_", " ")


indefiniteness_categories = [
    IndefinitenessCategory(
        key="antecedent_basis",
        description="Claim contains a term referencing an element lacking a clear prior introduction, creating ambiguity what it references.",
        example=(
            "Claim 11 recites the limitations 'the text input...' in line 7, and 'the one or more annotated tokens...' "
            "in line 13. There is insufficient antecedent basis for these limitations in the claim."
        ),
    ),
    IndefinitenessCategory(
        key="undefined_term",
        description="A term lacks a clear, accepted and/or unambiguous meaning to a person of ordinary skill in the art (POSITA), making the claim's scope uncertain.",
        example=(
            "Claims 7 and 18 recite the limitations 'applying a first weighting for the inside domain data size and applying a second weighting for outside domain data size for each group.'"
            "The claims neither the specification does not disclose what an inside domain or an outside domain are. As such the claims are indefinite."
        ),
    ),
    IndefinitenessCategory(
        key="relative_term",
        description="A relative or subjective term (e.g., 'thin,' 'substantial') is used without providing a clear point of comparison, rendering the claim's scope indefinite.",
        example=(
            "The term 'faster' in claims 1, 7 and 10 is a relative term which renders the claim indefinite. The term is not defined by the claim, "
            "the specification does not provide a standard for ascertaining the requisite degree, and one of ordinary skill in the art would not be "
            "reasonably apprised of the scope of the invention. The recited steps of processing the text and content are rendered indefinite by the use of the term."
        ),
    ),
    IndefinitenessCategory(
        key="exemplary_phrasing",
        description="Claim uses 'such as,' or similar phrasing, making it unclear whether the listed items are exhaustive or merely examples, leading to indefiniteness.",
        example=(
            "Regarding claims 1-9, the phrase 'such as' renders the claim indefinite because it is unclear whether the limitations following "
            "the phrase are part of the claimed invention. See MPEP § 2173.05(d)"
        ),
    ),
    IndefinitenessCategory(
        key="functional_claiming",
        description="Claim recites 'means for' or 'step for' without disclosing adequate corresponding structure, material, or acts in the specification, as required under 35 U.S.C. 112(f).",
        example="""
Claim 1 limitations 'user intent detection control logic, identifying user intents ...;' 'user intent detection system control logic, applying natural language processing ...;' and 'user intent detection control logic, applying dynamic confidence scaling ...' have been interpreted under 35 U.S.C. 112(f) or pre-AIA 35 U.S.C. 112, sixth paragraph, because they use the generic placeholder 'user intent detection control logic' coupled with functional language 'identifying user intents ...', 'applying natural language processing ...' and 'applying dynamic confidence scaling ...' without reciting sufficient structure, material or acts to achieve the function. Furthermore, the generic placeholder is not preceded by a structural modifier.

A review of the specification does not show definite structures for the 'user intent detection control logic, identifying user intents ...;' 'user intent detection system control logic, applying natural language processing ...;' and 'user intent detection control logic, applying dynamic confidence scaling ...' to perform the entire claimed functions and fails to provide a single algorithm which clearly link the structure, material, or acts to the recited functionalities. Therefore, the claim is indefinite. Claims 2-11 by being dependents of Claim 1 are also rejected.
        """.strip(),
    ),
    IndefinitenessCategory(
        key="contradicting_limitations",
        description="Claim includes an element that contradicts or is inconsistent with other claim limitations, making the claim's scope unclear.",
        example=(
            "Regarding claim 20, this claim states that 'the instructions further cause the computer system to perform the repeating a predetermined number of times, "
            "regardless of the confidence score.' However, parent claim 19 explicitly claims that the steps are repeated 'until no documents have a confidence score "
            "below a threshold.' Thus, dependent claim 20 directly contradicts parent claim 19 because the system cannot repeat the claimed steps based on the confidence "
            "score and regardless of the confidence score, rendering it indefinite."
        ),
    ),
    IndefinitenessCategory(
        key="omission_of_essential_element_or_step",
        description="Claim fails to recite an element, step, or cooperative relationship between elements/steps that is essential to the invention as disclosed.",
        example=(
            "Claims 1-19 are rejected under 35 U.S.C. 112(b) or 35 U.S.C. 112 (pre-AIA), second paragraph, as being incomplete for omitting essential structural "
            "cooperative relationships of elements, such omission amounting to a gap between the necessary structural connections. See MPEP § 2172.01. "
            "The omitted structural cooperative relationships are: extraction of text data from data of document, extract feature elements from text data, "
            "determine position of delimitation in list, use of sub-lists, see Figure 3 and Figure 1."
        ),
    ),
    IndefinitenessCategory(
        key="dependence",
        description="Claim depends on an indefinite claim.",
        example="Claim 7, being dependent on Claim 6, inherits the deficiency of Claim 6.",
    ),
    IndefinitenessCategory(
        key="other",
        description="Catch-all category for indefiniteness reasons not covered above.",
        example="",
    ),
]


def format_category_descriptions(indent="\t\t", ignore=set(), show_example=True) -> str:
    return "\n\n".join(
        f'{indent} * "{ic.value}"\n'
        + f"{indent}   Description: {ic.description}\n"
        + (f"{indent}   Example: {ic.example}" if show_example else "")
        for ic in indefiniteness_categories
        if ic.key not in ignore
    )


IndefinitenessCategoryEnum = Enum(
    "IndefinitenessCategoryEnum", {ic.key: ic.value for ic in indefiniteness_categories}
)


class RejectionReason(BaseModel):
    reasonText: str
    reasonContext: str
    claims: list[int | str]
    reasonCategory: IndefinitenessCategoryEnum  # type: ignore
    claimRecitations: list[str]

    @model_validator(mode="after")
    def validate_reason_context_not_missing(self):
        if (
            not self.reasonContext
            and self.reasonCategory.value != "dependence"
            and any(
                re.search(pattern, self.reasonText)
                for pattern in (
                    r"similarly\s*rejected",
                    r"similar\s*reasons",
                )
            )
        ):
            raise ValueError(f"Sounds like a reasonContext would be required: {self.reasonText}")
        return self


class Rejection112b(BaseModel):
    rejectedClaims: list[int | str]
    rejectionReasons: list[RejectionReason]


class Rejection(BaseModel):
    rejection_112_b: Rejection112b = Field(..., alias="112(b)")


schema_dict = jsonref.replace_refs(Rejection.model_json_schema(), lazy_load=False)
if isinstance(schema_dict, dict) and "$defs" in schema_dict:
    del schema_dict["$defs"]
schema_str = json.dumps(schema_dict, indent=4, sort_keys=False)


if __name__ == "__main__":
    print(schema_str)
