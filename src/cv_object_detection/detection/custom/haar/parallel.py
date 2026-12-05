"""Persistent CPU workers, each owning a disjoint feature partition."""

import multiprocessing
import os
import traceback
from array import array
from time import perf_counter, process_time


def _worker(connection, features, samples, labels, offset):
    from .training import _feature_matrix, best_stump

    try:
        start = perf_counter()
        values = _feature_matrix(samples, features)
        orders = [array("I", sorted(range(len(labels)), key=lambda i, c=c: c[i])) for c in values]
        connection.send(("ready", os.getpid(), perf_counter() - start))
        while True:
            weights = connection.recv()
            if weights is None:
                return
            start = process_time()
            index, threshold, polarity, error = best_stump(values, labels, weights, orders)
            connection.send(
                (
                    "result",
                    (index + offset, threshold, polarity, error),
                    values[index],
                    process_time() - start,
                )
            )
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


class ParallelStumpSearch:
    """Partition features once, then send only changing sample weights each round."""

    def __init__(self, samples, features, labels, workers):
        self.connections = []
        self.processes = []
        self.statistics = {"worker_pids": [], "precompute_seconds": [], "search_cpu_seconds": 0.0}
        context = multiprocessing.get_context("spawn")
        count = min(workers, len(features))
        try:
            for k in range(count):
                lo, hi = k * len(features) // count, (k + 1) * len(features) // count
                parent, child = context.Pipe()
                process = context.Process(
                    target=_worker, args=(child, features[lo:hi], samples, labels, lo)
                )
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            for connection in self.connections:
                message = self._receive(connection)
                self.statistics["worker_pids"].append(message[1])
                self.statistics["precompute_seconds"].append(message[2])
        except BaseException:
            self.close()
            raise

    def _receive(self, connection):
        while not connection.poll(1):
            if any(not process.is_alive() for process in self.processes):
                raise RuntimeError("A feature-search worker exited unexpectedly")
        message = connection.recv()
        if message[0] == "error":
            raise RuntimeError(f"Feature-search worker failed:\n{message[1]}")
        return message

    def search(self, weights):
        for connection in self.connections:
            connection.send(weights)
        results = [self._receive(connection) for connection in self.connections]
        self.statistics["search_cpu_seconds"] += sum(r[3] for r in results)
        best = min(results, key=lambda r: (r[1][3], r[1][0], r[1][1], r[1][2]))
        return best[1], best[2]

    def close(self):
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()
        for connection in self.connections:
            connection.close()
