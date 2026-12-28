"""The master predictor: any market, every horizon, in one call."""

from __future__ import annotations

import uuid
from dataclasses import asdict

from fastapi import APIRouter, Body, Depends, Query
from pydantic import Field
from sqlalchemy.orm import Session

from app.api.deps import CommonGuards, get_db, parse_as_of
from app.api.schemas.common import ApiModel
from app.forecasting.master.engine import earned
from app.forecasting.master.markets import PROFILES, Drift, Market, market_of
from app.forecasting.master.model import load_weights
from app.pit.availability import AsOf
from app.services.data_access import resolve_instrument
from app.services.full_analysis import refresh_for_forecast
from app.services.onboarding import ensure_instrument
from app.services.prediction_service import Prediction, predict

router = APIRouter(prefix="/predictions", tags=["predictions"], dependencies=CommonGuards)

DISCLAIMER = (
    "Odds from past price behaviour, not advice and not a promise. The range is the "
    "tested part. Direction is only given where it passed testing."
)


class HorizonOut(ApiModel):
    horizon: str
    bars: int = Field(description="Daily bars ahead; crypto counts weekends.")
    target_date: str
    low: float = Field(description="The price ends below this 1 time in 10.")
    high: float = Field(description="The price ends above this 1 time in 10.")
    middle: float
    chance_up: float
    direction: str = Field(description="up, down, or none when no call has been earned.")
    direction_reason: str
    range_tested: bool = Field(
        description="The range beat a plain volatility estimate before 2024 and in the exam."
    )
    range_held: float = Field(description="Share of 80% ranges that held in the exam.")
    typical_move: float = Field(description="One standard deviation, as a log return.")
    chance_above: float | None
    text: str
    evidence: dict
    sharpened_by: str = Field(
        description="What improved the range beyond the price: options market, results date."
    )
    forecast_id: uuid.UUID | None


class PredictionOut(ApiModel):
    instrument_id: uuid.UUID
    symbol: str
    name: str
    market: str
    currency: str
    price: float
    price_date: str
    summary: str
    horizons: list[HorizonOut]
    warnings: list[str]
    disclaimer: str = DISCLAIMER


def prediction_out(found: Prediction, extra: list[str] | None = None) -> PredictionOut:
    return PredictionOut(
        instrument_id=found.instrument.id,
        symbol=found.instrument.symbol,
        name=found.instrument.name,
        market=str(found.market),
        currency=found.currency,
        price=found.price,
        price_date=found.price_date,
        summary=found.summary,
        horizons=[HorizonOut(**asdict(h)) for h in found.horizons],
        warnings=[*(extra or []), *found.warnings],
    )


class PredictionRequest(ApiModel):
    symbol: str = Field(
        min_length=1,
        max_length=32,
        description="BTC, USDINR, VIX, BRENT, AAPL, RELIANCE.NSE ...",
    )
    market: Market | None = Field(
        default=None, description="Only needed when the symbol could mean two things."
    )
    above: float | None = Field(
        default=None, gt=0, description="Also give the chance of ending above this price."
    )


@router.post("", response_model=PredictionOut, summary="Predict any instrument")
def create(request: PredictionRequest = Body(), db: Session = Depends(get_db)) -> PredictionOut:
    """Load the instrument if it is new, bring its prices up to date, and predict.

    The forecasts are stored unchangeably and scored when they fall due.
    """
    found = ensure_instrument(db, request.symbol, request.market)
    # Keep the prices even if there turn out to be too few to predict from.
    db.commit()
    instrument = found.instrument
    market = market_of(instrument.instrument_type, instrument.symbol)
    notes = [
        *found.notes, *refresh_for_forecast(db, instrument, market, instrument.currency)
    ]
    result = predict(db, instrument, as_of=AsOf.now(), above=request.above, store=True)
    db.commit()
    return prediction_out(result, notes)


@router.get("/record", summary="What has been tested, and how it did")
def record() -> dict:
    """The track record per market and horizon, including what failed."""
    weights = load_weights()
    markets = {}
    for key, horizons in weights["markets"].items():
        profile = PROFILES[Market(key)]
        markets[key] = {
            "name": profile.display_name,
            "series": weights["series"].get(key, 0),
            "horizons": {
                label: {
                    "range_passed": earned(entry["evidence"], "skill"),
                    "direction_passed": profile.drift != Drift.NONE
                    and earned(entry["evidence"], "direction"),
                    **entry["evidence"],
                    "with_options_market": _upgrade(entry.get("fear", {}).get("evidence")),
                }
                for label, entry in horizons.items()
            },
        }
    return {
        "exam_start": weights["exam_start"],
        "data_through": weights["data_through"],
        "how_to_read": (
            "skill is the improvement over the platform's random-walk forecast; _t is how many "
            "standard errors that is from luck, and 2 is the pass mark. A skill counts only if "
            "it passed on the years before the exam and again on the exam. sharper is the same "
            "for an upgrade against the plain predictor; one that did not pass is not used."
        ),
        "markets": markets,
        "with_results_date": {
            label: _upgrade(kinds["announced"]) for label, kinds in weights["reports"].items()
        },
    }


def _upgrade(evidence: dict | None) -> dict | None:
    return evidence and {"passed": earned(evidence, "sharper"), **evidence}


@router.get("/{identifier}", response_model=PredictionOut, summary="Predict a stored instrument")
def read(
    identifier: str,
    above: float | None = Query(default=None, gt=0),
    as_of: AsOf = Depends(parse_as_of),
    db: Session = Depends(get_db),
) -> PredictionOut:
    """Predict from stored prices only: nothing is fetched and nothing is saved."""
    instrument = resolve_instrument(db, identifier, as_of=as_of)
    return prediction_out(predict(db, instrument, as_of=as_of, above=above))
