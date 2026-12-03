"""Logging structuré + traçage Pydantic Logfire.

- Console : logs lisibles.
- Fichier `logs/<service>.jsonl` : une ligne JSON par événement (horodatage, niveau,
  module, message, champs additionnels) → exploitable par grep / pandas / un SIEM.
- Logfire : si LOGFIRE_TOKEN est défini, toutes les spans (étapes du pipeline,
  appels LLM via Pydantic AI, requêtes HTTP, requêtes SQL) sont envoyées dans
  l'interface Logfire. Sans token, rien ne sort de la machine.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

import logfire

from .config import get_settings

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

_CONFIGURED = False
_STD_ATTRS = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonLinesFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update({k: v for k, v in record.__dict__.items() if k not in _STD_ATTRS})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_observability(service_name: str = "sportsee-rag") -> None:
    """À appeler une fois au démarrage de chaque point d'entrée (script, API, UI)."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    settings = get_settings()

    logfire.configure(
        service_name=service_name,
        environment=settings.environment,
        token=settings.logfire_token.get_secret_value() if settings.logfire_token else None,
        send_to_logfire="if-token-present",
        console=False,
    )
    logfire.instrument_pydantic_ai()
    logfire.instrument_httpx()
    logfire.instrument_sqlalchemy()

    settings.log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(settings.log_dir / f"{service_name}.jsonl", encoding="utf-8")
    file_handler.setFormatter(JsonLinesFormatter())
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    )

    root = logging.getLogger()
    root.setLevel(settings.log_level)
    root.handlers.clear()
    root.addHandler(console_handler)
    root.addHandler(file_handler)
    root.addHandler(logfire.LogfireLoggingHandler())
    for noisy in ("httpx", "httpcore", "faiss", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    logging.getLogger(__name__).info(
        "Observabilité initialisée",
        extra={"service": service_name, "logfire": settings.logfire_token is not None},
    )
