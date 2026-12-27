"""Pydantic response models for dataset intelligence endpoints."""

from typing import TypeAlias
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

Statistic: TypeAlias = int | float | str | bool | None


class DatasetColumnProfile(BaseModel):
    """Quality and summary information for one dataset column."""

    name: str
    dtype: str
    non_null_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    missing_percentage: float = Field(ge=0, le=100)
    unique_count: int = Field(ge=0)
    statistics: dict[str, Statistic] = Field(default_factory=dict)


class DatasetProfile(BaseModel):
    """Summary of dataset shape, quality, and per-column characteristics."""

    row_count: int = Field(ge=0)
    column_count: int = Field(ge=1)
    duplicate_row_count: int = Field(ge=0)
    total_missing_cells: int = Field(ge=0)
    memory_usage_bytes: int = Field(ge=0)
    columns: list[DatasetColumnProfile]

    @model_validator(mode="after")
    def validate_column_count(self) -> "DatasetProfile":
        """Keep the reported shape consistent with the column details."""
        if self.column_count != len(self.columns):
            raise ValueError("column_count must match the columns list length")
        if self.total_missing_cells != sum(
            column.missing_count for column in self.columns
        ):
            raise ValueError("total_missing_cells must match the column totals")
        return self


class DatasetIngestionResponse(BaseModel):
    """Identifier and profile returned after a dataset version is stored."""

    dataset_id: UUID
    dataset_name: str
    version_id: UUID
    version_number: int = Field(ge=1)
    sha256: str
    profile: DatasetProfile
