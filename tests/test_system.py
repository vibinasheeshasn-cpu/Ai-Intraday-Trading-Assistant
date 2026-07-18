from core.models import Action, PaperOrder
from market.providers import SyntheticProvider
from scanner.service import Scanner
from paper_trading.service import PaperBroker
from indicators.technical import features, volume_profile
from patterns.structure import detect
from risk_management.engine import validate
from core.config import Settings


def test_provider_returns_candles():
    assert len(SyntheticProvider().candles("NSE:TEST", "5m", 30)) == 30


def test_scan_contract():
    r = Scanner(provider=SyntheticProvider()).scan(10)
    assert len(r.recommendations) <= 5


def test_paper_broker_rejects_wait():
    b = PaperBroker()
    try:
        b.place(PaperOrder(symbol="NSE:X", side=Action.WAIT, quantity=1, entry_price=1))
        assert False
    except ValueError:
        assert True


def test_smc_and_profile_are_calculated():
    frame = features(SyntheticProvider().candles("NSE:TEST", "5m", 60))
    result = detect(frame)
    assert (
        "fair_value_gap" in result
        and volume_profile(frame)["poc"] > 0
        and frame.anchored_vwap.iloc[-1] > 0
    )


def test_risk_rejects_large_spread():
    result = validate(
        Action.BUY, 100, 99, 102, 0.9, 2, 0.01, Settings(), spread_bps=100
    )
    assert not result.approved and result.reason == "Large spread"


def test_paper_close_calculates_pnl():
    broker = PaperBroker()
    trade = broker.place(
        PaperOrder(symbol="NSE:X", side=Action.BUY, quantity=2, entry_price=100)
    )
    closed = broker.close(trade["id"], 105)
    assert closed["status"] == "CLOSED" and closed["realized_pnl"] == 10
