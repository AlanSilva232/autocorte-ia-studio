from __future__ import annotations

import signal
import sys
import time
from datetime import datetime

from src.scheduler import process_all_profiles


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def main() -> None:
    running = True

    def _handle_stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    _log("🤖 AutoCorte IA — Piloto Automático iniciado (monitorando todos os canais/nichos)...")
    while running:
        try:
            process_all_profiles(log=_log)
        except Exception as exc:
            _log(f"⚠️ Erro no ciclo do Piloto Automático: {exc}")
        for _ in range(30):
            if not running:
                break
            time.sleep(1)

    _log("🛑 Piloto Automático encerrado.")


if __name__ == "__main__":
    main()
