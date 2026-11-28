"""Indicador visual de progresso e status para operações no terminal."""

from __future__ import annotations

import sys
import threading
import time


class StatusSpinner:
    """
    Gerenciador de contexto para exibição de indicador de progresso animado no terminal.
    
    Informa visualmente ao usuário que uma operação assíncrona ou demorada (como a consulta
    à API da IA do Google Gemini ou OpenAI) está em andamento, substituindo telas congeladas.
    """

    def __init__(self, message: str) -> None:
        """Inicializa o spinner com a mensagem contextual que será exibida no terminal."""
        self.message = message
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _spin(self) -> None:
        """Loop executado em thread secundária que rotaciona os caracteres do spinner no terminal."""
        frames = ["|", "/", "-", "\\"]
        idx = 0
        while not self._stop_event.is_set():
            char = frames[idx % len(frames)]
            sys.stdout.write(f"\r  [{char}] {self.message}")
            sys.stdout.flush()
            idx += 1
            time.sleep(0.12)
        # Limpa linha do spinner
        sys.stdout.write("\r" + " " * (len(self.message) + 12) + "\r")
        sys.stdout.flush()

    def __enter__(self) -> StatusSpinner:
        """Inicia a animação em background se for um terminal interativo (TTY)."""
        if sys.stdout.isatty():
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        else:
            sys.stdout.write(f"  [...] {self.message}\n")
            sys.stdout.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Interrompe a animação e imprime a confirmação de conclusão ([OK]) ou falha ([FALHA])."""
        if self._thread:
            self._stop_event.set()
            self._thread.join()
        if exc_type is None:
            sys.stdout.write(f"  [OK] {self.message} — concluído.\n")
        else:
            sys.stdout.write(f"  [FALHA] {self.message} — falhou.\n")
        sys.stdout.flush()
