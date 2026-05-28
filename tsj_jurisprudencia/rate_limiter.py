"""Rate limiter en memoria con ventana deslizante por IP."""
import time
from collections import defaultdict
from threading import Lock


class RateLimiter:
    """Ventana deslizante: máx N requests por IP en los últimos X segundos."""

    def __init__(self, max_requests: int = 5, window_seconds: int = 600):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: dict[str, list[float]] = defaultdict(list)
        self._lock = Lock()

    def check(self, ip: str) -> tuple[bool, int]:
        """Retorna (permitido, segundos_de_espera).

        Si permitido=True, registra el request automáticamente.
        Si permitido=False, segundos_de_espera indica cuánto falta para el próximo slot.
        """
        now = time.time()
        ventana_inicio = now - self.window_seconds

        with self._lock:
            # Limpiar timestamps fuera de la ventana
            self._timestamps[ip] = [
                t for t in self._timestamps[ip] if t > ventana_inicio
            ]

            count = len(self._timestamps[ip])
            if count >= self.max_requests:
                # Cuánto falta hasta que el más viejo expire
                wait = int(self._timestamps[ip][0] + self.window_seconds - now) + 1
                return False, wait

            self._timestamps[ip].append(now)
            return True, 0

    def requests_restantes(self, ip: str) -> int:
        now = time.time()
        ventana_inicio = now - self.window_seconds
        with self._lock:
            recientes = [t for t in self._timestamps[ip] if t > ventana_inicio]
            return max(0, self.max_requests - len(recientes))
