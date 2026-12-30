from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class VoiceAssignmentCreate(BaseModel):
    speaker_id: str = Field(min_length=1, max_length=36)
    speaker_name: str = Field(min_length=1, max_length=100)

    provider: Literal["piper", "supertonic"]

    voice_id: str = Field(min_length=1, max_length=150)
    voice_name: str = Field(min_length=1, max_length=150)

    language: str = "hi-IN"
    speed: float = Field(default=0.90, ge=0.5, le=2.0)


class VoiceAssignmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    speaker_id: str
    speaker_name: str
    provider: str
    voice_id: str
    voice_name: str
    language: str
    is_active: bool
    speed: float
    created_at: datetime
