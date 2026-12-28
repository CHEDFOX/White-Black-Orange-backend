"""The EODHD key travels in a header, never in an address that could be logged."""

from __future__ import annotations

import datetime as dt

import httpx
import pytest

from app.core.errors import ProviderError
from app.providers.eodhd import EodhdProvider


def provider(answer) -> EodhdProvider:
    made = EodhdProvider(api_key="a-private-key")
    http = made._client
    http._client = httpx.Client(
        base_url=http.base_url, headers=http._client.headers, transport=httpx.MockTransport(answer)
    )
    return made


def test_the_key_is_in_the_header_and_not_in_the_address():
    asked = []

    def answer(request):
        asked.append(request)
        return httpx.Response(200, json=[])

    source = provider(answer)
    source.fetch_news("AAPL.US", dt.date(2026, 1, 1))
    assert source.health_check().healthy
    assert len(asked) == 2
    for request in asked:
        assert request.headers["Authorization"] == "Bearer a-private-key"
        assert "a-private-key" not in str(request.url)


def test_a_refused_key_is_said_plainly():
    source = provider(lambda _: httpx.Response(401, text="Unauthenticated"))
    with pytest.raises(ProviderError, match="did not accept the key") as error:
        source.fetch_news("AAPL.US", dt.date(2026, 1, 1))
    assert "a-private-key" not in str(error.value)
