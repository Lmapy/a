"""Notifications: log + optional webhook (Discord/Slack) + optional Telegram. Never raises."""
from __future__ import annotations

import os
import threading
import time
from collections import deque

from ..config import ExecutionConfig
from ..utils import get_logger

log = get_logger(__name__)

_LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40, "critical": 50}


class Notifier:
    def __init__(self, cfg: ExecutionConfig, dedupe_sec: float = 30.0, background: bool = False,
                 min_remote_level: str = "info") -> None:
        self.cfg = cfg
        self.dedupe_sec = dedupe_sec
        self.background = background
        self.min_remote = _LEVELS.get(min_remote_level, 20)
        self._last: dict[tuple[str, str], float] = {}
        self.history: deque = deque(maxlen=200)

    # ------------------------------------------------------------------
    def send(self, text: str, level: str = "info") -> bool:
        """Deliver ``text``; returns False if suppressed as a duplicate. Never raises."""
        try:
            level = level.lower()
            key = (level, text)
            now = time.monotonic()
            if now - self._last.get(key, -1e18) < self.dedupe_sec:
                return False
            self._last[key] = now
            if len(self._last) > 500:  # bound memory
                self._last = {k: v for k, v in self._last.items() if now - v < self.dedupe_sec}
            self.history.append((level, text))
            log.log(_LEVELS.get(level, 20), "NOTIFY %s", text)
            if _LEVELS.get(level, 20) >= self.min_remote:
                msg = text if level == "info" else f"[{level.upper()}] {text}"
                if self.background:
                    threading.Thread(target=self._deliver, args=(msg,), daemon=True).start()
                else:
                    self._deliver(msg)
            return True
        except Exception as e:  # noqa: BLE001
            try:
                log.warning("notifier failure: %s", e)
            except Exception:  # noqa: BLE001
                pass
            return False

    def _deliver(self, msg: str) -> None:
        try:
            import requests

            c = self.cfg
            if c.webhook_url:
                try:
                    requests.post(c.webhook_url, json={"content": msg, "text": msg}, timeout=10)
                except Exception as e:  # noqa: BLE001
                    log.warning("webhook failed: %s", type(e).__name__)
            token = os.environ.get(c.telegram_token_env)
            chat = os.environ.get(c.telegram_chat_id_env)
            if token and chat:
                try:
                    requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                                  data={"chat_id": chat, "text": msg}, timeout=10)
                except Exception as e:  # noqa: BLE001
                    log.warning("telegram failed: %s", type(e).__name__)  # URL contains the token
        except Exception:  # noqa: BLE001
            pass
