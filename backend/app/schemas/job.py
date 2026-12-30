from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.app.models.job import JobStatus, JobType


class JobCreate(BaseModel):
    job_type: JobType
    max_attempts: int = Field(default=3, ge=1, le=10)


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    owner_id: str
    project_id: str
    job_type: JobType
    status: JobStatus
    progress: int
    error_message: Optional[str]
    attempts: int
    max_attempts: int
    locked_by: Optional[str]
    locked_until: Optional[datetime]
    created_at: datetime
    updated_at: datetime
