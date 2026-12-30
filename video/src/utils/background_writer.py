# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Runs slow save_dir writes on a background thread, one task at a time in submission order."""

import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor


class BackgroundWriter:
    def __init__(self, name: str = "background-writer"):
        self._name = name
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self._failures: list[tuple[str, Exception]] = []

    def submit(self, description: str, fn: Callable[[], object], *, critical: bool = False) -> Future:
        """Failures are logged, not raised; raise_failures() raises the first critical task that has failed so far."""
        submitted = time.perf_counter()

        def run():
            started = time.perf_counter()
            try:
                fn()
            except Exception as error:
                logging.exception(f"{self._name}: {description} failed")
                if critical:
                    self._failures.append((description, error))
                return
            finished = time.perf_counter()
            logging.info(
                f"{self._name}: {description} took {finished - started:.1f}s (queued for {started - submitted:.1f}s)"
            )

        return self._executor.submit(run)

    def raise_failures(self):
        if self._failures:
            description, error = self._failures[0]
            raise RuntimeError(f"{self._name}: {description} failed") from error

    def close(self):
        start = time.perf_counter()
        self._executor.shutdown(wait=True)
        logging.info(f"{self._name}: finished pending tasks in {time.perf_counter() - start:.1f}s")
