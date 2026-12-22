"""One worker for the graphics processor. Background work steps aside for what someone is waiting for."""

import queue
import threading

URGENT, BACKGROUND = 0, 1


class Worker:
    def __init__(self):
        self.waiting: queue.PriorityQueue = queue.PriorityQueue()
        self.stopped = False
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, work, number: int, priority: int) -> None:
        """Lowest priority first, then lowest number. Numbers must be unique, and work must not raise."""
        self.waiting.put((priority, number, work))

    def let_urgent_in(self) -> None:
        """Called by background work at a good moment to pause: runs anything urgent, then returns."""
        while True:
            try:
                item = self.waiting.get_nowait()
            except queue.Empty:
                return
            if item[0] != URGENT:
                self.waiting.put(item)
                return
            self._run(item)

    def stop(self) -> None:
        self.stopped = True

    def _run(self, item) -> None:
        if not self.stopped:
            item[2]()

    def _loop(self) -> None:
        while not self.stopped:
            self._run(self.waiting.get())
