from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


@dataclass
class LLMReply:
    text: str
    processing_time_ms: int
    total_tokens: int
    last_tokens: int


TripStatus = Literal["draft", "planned", "in_progress", "completed", "cancelled"]

LEGACY_TRIP_FIELD_DEFAULTS = {"currency": "RUB", "payment_terms": None, "payment_due_from": None}


class TripFields(BaseModel):
    """Only supplied facts are saved; a customer name is not verified requisites."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    origin: str | None = Field(default=None, min_length=1)
    destination: str | None = Field(default=None, min_length=1)
    customer_name: str | None = Field(default=None, min_length=1)
    cargo: str | None = Field(default=None, min_length=1, description="Наименование или описание груза")
    planned_loading_date: date | None = None
    planned_unloading_date: date | None = None
    actual_loading_date: date | None = None
    actual_unloading_date: date | None = None
    price: Decimal | None = Field(default=None, ge=0, max_digits=15, decimal_places=2)
    vat_terms: str | None = None
    contract: str | None = None
    status: TripStatus = "draft"
    comment: str | None = None

    @field_validator("price")
    @classmethod
    def fixed_price(cls, value: Decimal | None) -> Decimal | None:
        return value.quantize(Decimal("0.01")) if value is not None else None


class Trip(TripFields):
    trip_id: str
    document_package_number: int = Field(strict=True, gt=0, le=2**63 - 1)
    driver_username: str
    driver_user_id: int | None = None
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="before")
    @classmethod
    def read_legacy_trip(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {name: value for name, value in data.items() if name not in LEGACY_TRIP_FIELD_DEFAULTS}
        return data

    @model_validator(mode="after")
    def validate_dates_and_status(self) -> "Trip":
        for start, end in (
            (self.planned_loading_date, self.planned_unloading_date),
            (self.actual_loading_date, self.actual_unloading_date),
        ):
            if start and end and end < start:
                raise ValueError("Дата выгрузки не может быть раньше даты загрузки.")
        if self.status in {"planned", "in_progress", "completed"} and not all(
            (
                self.origin,
                self.destination,
                self.customer_name,
                self.planned_loading_date,
                self.price is not None,
            )
        ):
            raise ValueError("Для этого статуса нужны маршрут, заказчик, дата и стоимость.")
        if self.status == "completed" and self.actual_unloading_date is None:
            raise ValueError("Для завершения рейса нужна фактическая дата выгрузки.")
        return self
