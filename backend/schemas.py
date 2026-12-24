from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ProductID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class Product(BaseModel):
    product_id: str
    title: str


class Page(BaseModel):
    total: int
    offset: int
    items: list[Product]


class Recommendation(Product):
    score: float
    scores: dict[str, float]
    contributions: dict[str, float]
    explanations: list[str]


class Results(BaseModel):
    items: list[Recommendation]


class RequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Feedback(RequestBody):
    product_id: ProductID
    action: Literal["like", "dislike", "view", "rating"]
    rating: int | None = Field(default=None, ge=1, le=5)

    @model_validator(mode="after")
    def check_rating(self):
        if (self.action == "rating") != (self.rating is not None):
            raise ValueError("Only rating events require a rating")
        return self


class Recommend(RequestBody):
    k: int = Field(default=10, ge=1, le=10)


class Session(BaseModel):
    session_id: str


class Status(BaseModel):
    status: str
