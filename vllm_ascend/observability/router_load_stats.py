# SPDX-License-Identifier: Apache-2.0
"""One immutable load row per EngineCore, delivered by native stats outputs."""

import fcntl
import os
import tempfile
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import msgspec
from vllm.logger import logger
from vllm.v1.metrics.loggers import AggregateStatLoggerBase
from vllm.v1.metrics.stats import SchedulerStats

from vllm_ascend.observability.router_load import collect_scheduler_load

# Bound KV block walks and request-detail serialization independently of decode TPS.
PUBLISH_INTERVAL_SECONDS = 0.25


@dataclass
class _RouterFields:
    ascend_router_load: dict | None = field(default=None, init=False)


def install_stats_field():
    # The decoder resolves the original dataclass referenced by EngineCoreOutputs.
    # Adding only an instance attribute loses it during typed msgpack decoding.
    field = fields(_RouterFields)[0]
    if field.name not in SchedulerStats.__dataclass_fields__:
        SchedulerStats.__annotations__[field.name] = field.type
        setattr(SchedulerStats, field.name, field.default)
        SchedulerStats.__dataclass_fields__[field.name] = field


def attach_load(scheduler, stats):
    """Called on the scheduler thread only. Never drain native stats twice."""
    try:
        now = time.monotonic()
        idle = not any(scheduler.get_request_counts())
        # A PD transfer can retain pages after the request leaves the queues.
        if idle:
            groups = scheduler.kv_cache_manager.coordinator.single_type_managers
            idle = not any(group.req_to_blocks for group in groups)
        last = getattr(scheduler, "_router_last_publish", None)
        if last is not None and last[0] == idle and (idle or now - last[1] < PUBLISH_INTERVAL_SECONDS):
            return False
        row = collect_scheduler_load(scheduler, scheduler.vllm_config)
        scheduler._router_last_publish = (idle, now)
        stats.ascend_router_load = row
        return True
    except Exception as exc:
        # A diagnostic failure must not propagate into model execution.
        logger.warning_once("Failed to publish Ascend router load: %s", str(exc))
        return False


def load_only_stats(scheduler):
    # Startup, aborts and multi-API launches with log_stats=False can have
    # no native metrics batch. Do not call make_stats() to drain counters.
    stats = SchedulerStats()
    if not attach_load(scheduler, stats):
        return None
    load = stats.ascend_router_load["router_load"]
    stats.num_running_reqs = load["running_reqs"]
    stats.num_skipped_waiting_reqs = len(scheduler.deferred_waiting)
    stats.num_waiting_reqs = load["waiting_reqs"] - stats.num_skipped_waiting_reqs
    stats.num_kv_fetch_reqs_by_stage = scheduler._kv_fetch_counts.copy()
    stats.kv_cache_usage = load["token_usage"]
    return stats


class RouterLoadStatLogger(AggregateStatLoggerBase):
    """Single frontend uses memory. Multiple frontends share the metrics directory."""

    def __init__(self, vllm_config, engine_indexes):
        self.ranks = tuple(sorted(engine_indexes))
        self.rows = {}
        path = os.getenv("PROMETHEUS_MULTIPROC_DIR")
        self.directory = Path(path) if path else None

    def log_engine_initialized(self):
        pass

    def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
        row = getattr(scheduler_stats, "ascend_router_load", None)
        if row is None:
            return
        try:
            rank = row["dp_rank"]
            if rank != engine_idx or rank not in self.ranks:
                logger.warning_once("Ignoring unexpected router load DP rank")
                return
            if self.directory is None:
                self.rows[rank] = row
            else:
                self._publish_shared(rank, row)
        except Exception as exc:
            logger.warning_once("Failed to record Ascend router load: %s", str(exc))

    def _path(self, rank):
        return self.directory / f"ascend-router-{rank}.msgpack"

    def _publish_shared(self, rank, row):
        # vLLM delivers a step's stats to just one frontend. Writers can receive
        # successive steps out of order. Serialize writers, never block readers.
        path = self._path(rank)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                old = msgspec.msgpack.decode(path.read_bytes())["router_load"]
                new = row["router_load"]
                if old["instance_id"] == new["instance_id"] and old["seq"] >= new["seq"]:
                    return
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                try:
                    tmp.write(msgspec.msgpack.encode(row))
                    tmp.flush()
                    os.replace(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)

    def read(self):
        if self.directory is None:
            return [self.rows[rank] for rank in self.ranks]
        return [msgspec.msgpack.decode(self._path(rank).read_bytes()) for rank in self.ranks]
