"""Thread-to-async notification with one replaceable result per viewer."""

import asyncio
import threading


class LatestResultStream:
    """Coalesce frames and wakeups without waiting for the HTTP client.

    Construct on the consumer's event loop; publish may run on the detector worker.
    Both stored messages and scheduled loop notifications are bounded to one.
    """

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._ready = asyncio.Event()
        self._lock = threading.Lock()
        self._message: dict | None = None
        self._notified = False
        self._closed = False

    def publish(self, message: dict) -> None:
        with self._lock:
            if self._closed:
                return
            self._message = message
            if self._notified:
                return
            self._notified = True
        self._wake()

    def _wake(self) -> None:
        try:
            self._loop.call_soon_threadsafe(self._ready.set)
        except RuntimeError:
            # A viewer's event loop can disappear during shutdown; inference continues.
            with self._lock:
                self._closed = True
                self._message = None

    async def receive(self) -> dict | None:
        await self._ready.wait()
        with self._lock:
            self._ready.clear()
            self._notified = False
            message, self._message = self._message, None
            return message

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._message = None
            notify = not self._notified
            self._notified = True
        if notify:
            self._wake()
