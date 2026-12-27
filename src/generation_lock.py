"""Uma geração de cortes por vez, entre threads e processos (painel, daemon e CLI)."""
from __future__ import annotations

import functools
import socket

GENERATION_LOCK_PORT = 8782


class GenerationBusy(RuntimeError):
    pass


def single_generation(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        # A porta funciona como trava; o SO a libera mesmo se o processo morrer.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", GENERATION_LOCK_PORT))
            except OSError as exc:
                raise GenerationBusy("Já existe uma geração em andamento. Aguarde terminar.") from exc
            return fn(*args, **kwargs)

    return wrapper
