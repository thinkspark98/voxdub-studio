from datetime import datetime

from pydantic import BaseModel, ConfigDict


class TranslationSegmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    transcript_segment_id: str | None
    segment_index: int
    start_time: float
    end_time: float
    source_text: str
    translated_text: str
    source_language: str
    target_language: str
    created_at: datetime


from pydantic import Field, model_validator


class TranslationSegmentUpdate(BaseModel):
    translated_text: str = Field(min_length=1, max_length=10000)
    start_time: float = Field(ge=0)
    end_time: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_timing(self):
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be greater than start_time")
        if not self.translated_text.strip():
            raise ValueError("translated_text cannot be blank")
        return self
