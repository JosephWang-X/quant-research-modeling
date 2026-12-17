"""回归：Alpaca 新增交易所代码不导致资产列表校验失败。"""

import uuid

from alpaca.trading.enums import AssetExchange
from alpaca.trading.models import Asset

from freqtrade.exchange.alpacastocks import _ensure_asset_exchange_compat


def _asset_payload(exchange: str = "TXSE") -> dict:
    return {
        "id": str(uuid.uuid4()),
        "class": "us_equity",
        "exchange": exchange,
        "symbol": "TEST",
        "name": "Test Asset",
        "status": "active",
        "tradable": True,
        "marginable": True,
        "shortable": True,
        "easy_to_borrow": True,
        "fractionable": True,
    }


def test_unknown_exchange_code_is_accepted():
    _ensure_asset_exchange_compat()
    assert AssetExchange("TXSE").value == "TXSE"


def test_asset_model_accepts_unknown_exchange():
    _ensure_asset_exchange_compat()
    asset = Asset.model_validate(_asset_payload())
    assert asset.exchange.value == "TXSE"


def test_compat_patch_is_idempotent():
    _ensure_asset_exchange_compat()
    _ensure_asset_exchange_compat()
    assert AssetExchange("TXSE").value == "TXSE"


def test_get_markets_accepts_base_class_filters(monkeypatch):
    from freqtrade.exchange.alpacastocks import Alpacastocks

    inst = object.__new__(Alpacastocks)
    markets = {
        "AAA/USD": {"base": "AAA", "quote": "USD", "spot": True, "margin": False},
        "BBB/USD": {"base": "BBB", "quote": "USD", "spot": False, "margin": True},
    }
    monkeypatch.setattr(inst, "_load_markets", lambda **kwargs: dict(markets))

    assert set(Alpacastocks.get_markets(inst, base_currencies=["AAA"])) == {"AAA/USD"}
    assert set(Alpacastocks.get_markets(inst, quote_currencies=["USD"])) == {
        "AAA/USD",
        "BBB/USD",
    }
    assert set(Alpacastocks.get_markets(inst, spot_only=True)) == {"AAA/USD"}
    assert set(Alpacastocks.get_markets(inst, margin_only=True)) == {"BBB/USD"}


def test_market_type_helpers_and_ticker_delegate(monkeypatch):
    from freqtrade.exchange.alpacastocks import Alpacastocks

    inst = object.__new__(Alpacastocks)
    market = {"spot": True, "margin": False, "future": False}
    assert Alpacastocks.market_is_spot(inst, market) is True
    assert Alpacastocks.market_is_margin(inst, market) is False
    assert Alpacastocks.market_is_future(inst, market) is False

    monkeypatch.setattr(inst, "fetch_tickers", lambda symbols: {"AAA/USD": {"last": 1.0}})
    assert Alpacastocks.get_tickers(inst, ["AAA/USD"]) == {"AAA/USD": {"last": 1.0}}
