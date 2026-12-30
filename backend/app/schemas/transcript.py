from datetime import datetime

from pydantic import BaseModel, ConfigDict


class TranscriptSegmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    segment_index: int
    start_time: float
    end_time: float
    text: str
    speaker_id: str | None
    language: str
    created_at: datetime
