from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .schemas import Feedback, Page, Product, ProductID, Recommend, Results, Session, Status
from .service import results

router = APIRouter()
K = Annotated[int, Query(ge=1, le=10)]
auth = HTTPBearer(auto_error=False)


def session(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(auth)]):
    if credentials is None or len(credentials.credentials) != 43:
        raise HTTPException(401, "Invalid session")
    return credentials.credentials


Token = Annotated[str, Depends(session)]


@router.get("/health")
def health() -> Status:
    return Status(status="ready")


@router.get("/products")
def products(request: Request, q: Annotated[str, Query(max_length=80)] = "",
             offset: Annotated[int, Query(ge=0, le=100000)] = 0,
             limit: Annotated[int, Query(ge=1, le=50)] = 20) -> Page:
    return request.app.state.catalogue.search(q.strip().casefold(), offset, limit)


@router.get("/products/{product_id}")
def product(request: Request, product_id: ProductID) -> Product:
    return request.app.state.catalogue.product(product_id)


@router.get("/popular")
def popular(request: Request, k: K = 10) -> Results:
    return results(request.app.state.catalogue.popular[:k])


@router.get("/similar/{product_id}")
def similar(request: Request, product_id: ProductID, k: K = 10) -> Results:
    return request.app.state.catalogue.similar(product_id, k)


@router.post("/sessions", status_code=201)
def create(request: Request) -> Session:
    return Session(session_id=request.app.state.store.create())


@router.post("/sessions/reset")
def reset(request: Request, token: Token) -> Status:
    request.app.state.store.reset(token)
    return Status(status="reset")


@router.post("/feedback")
def feedback(request: Request, token: Token, event: Feedback) -> Status:
    request.app.state.catalogue.product(event.product_id)
    request.app.state.store.record(token, event)
    return Status(status="saved")


@router.post("/recommendations")
def recommendations(request: Request, token: Token, body: Recommend) -> Results:
    state = request.app.state
    return state.catalogue.recommend(state.store.preferences(token), body.k)


@router.get("/metrics")
def metrics(request: Request) -> dict[str, dict[str, float]]:
    return request.app.state.timings.snapshot()
