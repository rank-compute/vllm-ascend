# SPDX-License-Identifier: Apache-2.0
"""Publish through vLLM's stats channel, including before the first request."""

import inspect
import time
from functools import wraps

from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCoreProc

from vllm_ascend.observability.router_load_history import history_for
from vllm_ascend.observability.router_load_stats import (
    RouterLoadStatLogger,
    attach_load,
    install_stats_field,
    load_only_stats,
)


def _install_logger():
    # A wheel-wide stat_logger_plugins entry would enable logging even with
    # --disable-log-stats and VLLM_PLUGINS unset. Only opt in at serve startup.
    original = AsyncLLM.from_vllm_config.__func__
    if getattr(original, "_ascend_router_load", False):
        return
    signature = inspect.signature(original)

    @wraps(original)
    def from_config(cls, *args, **kwargs):
        bound = signature.bind(cls, *args, **kwargs)
        loggers = list(bound.arguments.get("stat_loggers") or ())
        if RouterLoadStatLogger not in loggers:
            loggers.append(RouterLoadStatLogger)
        bound.arguments["stat_loggers"] = loggers
        return original(*bound.args, **bound.kwargs)

    from_config._ascend_router_load = True
    AsyncLLM.from_vllm_config = classmethod(from_config)


def install_router_load():
    install_stats_field()
    _install_logger()
    install_history_hooks()
    original = EngineCoreProc._notify_idle_state_callbacks
    if getattr(original, "_ascend_router_load", False):
        return

    @wraps(original)
    def notify_idle(self):
        # Startup and last-request abort may have no model output. Send an
        # ordinary stats-only output on the transition, never an idle timer.
        scheduler = self.scheduler
        if not getattr(scheduler, "_router_last_publish", (False,))[0]:
            if (stats := load_only_stats(scheduler)) is not None:
                self.output_queue.put_nowait((0, EngineCoreOutputs(scheduler_stats=stats)))
        return original(self)

    notify_idle._ascend_router_load = True
    EngineCoreProc._notify_idle_state_callbacks = notify_idle


def install_history_hooks():
    from vllm.v1.core.sched.scheduler import Scheduler

    # Ascend may rebind Scheduler to BalanceScheduler after AsyncScheduler
    # has inherited the original class. Patch the owner for both lineages.
    stats_owner = next(cls for cls in Scheduler.__mro__ if "make_stats" in vars(cls))
    reset_owner = next(cls for cls in Scheduler.__mro__ if "reset_prefix_cache" in vars(cls))
    if not getattr(stats_owner.make_stats, "_ascend_router_load_history", False):
        original_stats = stats_owner.make_stats

        @wraps(original_stats)
        def make_stats(self, *args, **kwargs):
            stats = original_stats(self, *args, **kwargs)
            if stats is None:
                return load_only_stats(self)
            history_for(self).observe(stats.connector_prefix_cache_stats, time.monotonic())
            attach_load(self, stats)
            return stats

        make_stats._ascend_router_load_history = True
        stats_owner.make_stats = make_stats

    if not getattr(reset_owner.reset_prefix_cache, "_ascend_router_load_history", False):
        original_reset = reset_owner.reset_prefix_cache

        @wraps(original_reset)
        def reset_prefix_cache(self, *args, **kwargs):
            success = original_reset(self, *args, **kwargs)
            if success:
                history_for(self).clear(getattr(self, "connector_prefix_cache_stats", None))
            return success

        reset_prefix_cache._ascend_router_load_history = True
        reset_owner.reset_prefix_cache = reset_prefix_cache
