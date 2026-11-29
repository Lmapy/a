"""Execution layer: brokers (ccxt / paper), persistent state, notifications and the live trader."""
from .broker import Broker, BrokerPosition, OrderResult
from .live import ConfigMismatchError, LiveTrader
from .notify import Notifier
from .paper_broker import PaperBroker, ccxt_price_fn
from .state import StateStore, TradeLog

__all__ = [
    "Broker", "BrokerPosition", "OrderResult", "LiveTrader", "ConfigMismatchError", "Notifier",
    "PaperBroker", "ccxt_price_fn", "StateStore", "TradeLog", "CcxtBroker",
]


def __getattr__(name: str):  # lazy: importing ccxt is slow and not needed for paper tooling
    if name == "CcxtBroker":
        from .ccxt_broker import CcxtBroker

        return CcxtBroker
    raise AttributeError(name)
