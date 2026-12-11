"""Model-free classifier DTOs. Scores contain all authoritative probabilities."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.topics.taxonomy import load_taxonomy, validate_labels


Probability = Annotated[float, Field(ge=0, le=1)]
QuestionId = Annotated[int, Field(gt=0)]


class _TopicModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TopicInput(_TopicModel):
    question_id: QuestionId
    text: str = Field(min_length=1, max_length=2048)

    @field_validator("text")
    @classmethod
    def nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must be nonblank")
        return value


def _unique_ids(items):
    if len({item.question_id for item in items}) != len(items):
        raise ValueError("Question IDs must be unique within a batch")
    return items


class TopicClassificationRequest(_TopicModel):
    items: list[TopicInput] = Field(min_length=1, max_length=32)

    _validate_ids = field_validator("items")(_unique_ids)


class TopicPrediction(_TopicModel):
    question_id: QuestionId
    labels: list[str]
    scores: dict[str, Probability]
    truncated: bool = False

    @field_validator("labels")
    @classmethod
    def canonical_labels(cls, value: list[str]) -> list[str]:
        return validate_labels(value, load_taxonomy())

    @field_validator("scores")
    @classmethod
    def complete_scores(cls, value: dict[str, float]) -> dict[str, float]:
        taxonomy = load_taxonomy()
        if set(value) != set(taxonomy.labels):
            raise ValueError("Scores must contain exactly all taxonomy labels")
        return {label: value[label] for label in taxonomy.labels}


class _ModelIdentity(_TopicModel):
    model_id: str = Field(min_length=1)
    taxonomy_version: str = Field(min_length=1)

    @field_validator("model_id", "taxonomy_version")
    @classmethod
    def nonblank_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Model and taxonomy identities must be nonblank")
        return value


class TopicModelMetadata(_ModelIdentity):
    """Check output order and exact taxonomy identity before model activation.

    This describes identity only; it does not claim training or readiness.
    Artifact weight/provenance verification belongs to the artifact loader.
    """

    taxonomy_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    labels: list[str]
    threshold: Probability = .5

    @model_validator(mode="after")
    def matching_taxonomy(self) -> Self:
        taxonomy = load_taxonomy()
        if (self.taxonomy_version != taxonomy.version
                or self.taxonomy_sha256 != taxonomy.sha256
                or self.labels != list(taxonomy.labels)):
            raise ValueError("Model metadata does not match the authoritative taxonomy")
        return self


class TopicClassificationResponse(_ModelIdentity):
    items: list[TopicPrediction] = Field(min_length=1, max_length=32)

    _validate_ids = field_validator("items")(_unique_ids)

    @field_validator("taxonomy_version")
    @classmethod
    def current_taxonomy_version(cls, value: str) -> str:
        if value != load_taxonomy().version:
            raise ValueError("Response taxonomy version does not match authoritative taxonomy")
        return value
