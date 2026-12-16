# SPDX-License-Identifier: Apache-2.0
"""Native engine stats transport and HTTP snapshot regression tests."""

import asyncio
import queue
from types import SimpleNamespace as NS
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from tests.ut.observability.test_router_load import frontend, make_engine, req
from vllm_ascend.observability.router_load_api import RouterLoadEndpoint
from vllm_ascend.observability.router_load_stats import RouterLoadStatLogger, attach_load
from vllm_ascend.patch.patch_router_load import install_router_load


def make_scheduler(rank=0):
    engine = make_engine(rank=rank)
    scheduler = engine.scheduler
    scheduler.vllm_config = engine.vllm_config
    scheduler.log_stats = True
    return scheduler


def test_native_wire_preserves_stats_and_nonzero_rank():
    install_router_load()
    scheduler = make_scheduler(rank=3)
    scheduler.waiting.append(req("test", 129))
    stats = SchedulerStats(num_waiting_reqs=1, kv_connector_stats={"keep": 7})
    assert attach_load(scheduler, stats)
    native = EngineCoreOutputs(engine_index=3, scheduler_stats=stats)
    decoded = MsgpackDecoder(EngineCoreOutputs).decode(MsgpackEncoder().encode(native))
    assert decoded.scheduler_stats.num_waiting_reqs == 1
    assert decoded.scheduler_stats.kv_connector_stats == {"keep": 7}
    store = RouterLoadStatLogger(None, [3])
    store.record(decoded.scheduler_stats, None, engine_idx=3)
    assert store.read()[0]["router_load"]["p_pending_uncached_tok"] == 129


def test_empty_before_first_request_and_abort_without_output():
    install_router_load()
    scheduler = make_scheduler()
    core = NS(scheduler=scheduler, output_queue=queue.Queue(), _idle_state_callbacks=[])
    for _ in range(3):
        EngineCoreProc._notify_idle_state_callbacks(core)
    assert core.output_queue.qsize() == 1
    _, out = core.output_queue.get_nowait()
    assert out.scheduler_stats.ascend_router_load["router_load"]["inflight_reqs"] == 0
    scheduler.waiting.append(req("pending"))
    assert attach_load(scheduler, SchedulerStats())
    scheduler.waiting.clear()
    EngineCoreProc._notify_idle_state_callbacks(core)
    assert core.output_queue.get_nowait()[1].scheduler_stats.ascend_router_load["requests"] == []


def test_throttles_scans_and_flushes_idle(monkeypatch):
    scheduler = make_scheduler()
    scheduler.running.append(req("decode"))
    monkeypatch.setattr("time.monotonic", lambda: 100)
    assert attach_load(scheduler, SchedulerStats())
    for _ in range(100):
        assert not attach_load(scheduler, SchedulerStats())
    monkeypatch.setattr("time.monotonic", lambda: 101)
    assert attach_load(scheduler, SchedulerStats())
    scheduler.running.clear()
    assert attach_load(scheduler, SchedulerStats())


def test_diagnostic_failure_isolated():
    scheduler = make_scheduler()
    scheduler.kv_cache_manager = None
    assert not attach_load(scheduler, SchedulerStats())


def test_multiple_frontends_and_reordered_delivery(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    a, b = [RouterLoadStatLogger(None, [3, 1]) for _ in range(2)]
    scheduler = make_scheduler(3)
    old = SchedulerStats()
    assert attach_load(scheduler, old)
    a.record(old, None, engine_idx=3)
    with pytest.raises(FileNotFoundError):
        b.read()
    next_stats = SchedulerStats()
    scheduler.waiting.append(req("waiting"))
    assert attach_load(scheduler, next_stats)
    b.record(next_stats, None, engine_idx=3)
    a.record(old, None, engine_idx=3)
    other = SchedulerStats()
    assert attach_load(make_scheduler(1), other)
    a.record(other, None, engine_idx=1)
    assert a.read() == b.read()
    assert [x["dp_rank"] for x in a.read()] == [1, 3]
    assert b.read()[1]["router_load"]["waiting_reqs"] == 1


def test_http_never_calls_busy_utility_channel():
    async def run():
        app = FastAPI()
        plugin = RouterLoadEndpoint()
        plugin.attach_router(app)
        engine = frontend(make_engine(rank=2), make_engine(rank=0))
        engine.engine_core.utility_results = {42: object()}
        engine.engine_core.call_utility_async = Mock(side_effect=AssertionError)
        await plugin.init_state(engine, app.state, None)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            responses = await asyncio.gather(*(client.get("/v1/loads?include=router_load") for _ in range(32)))
            assert all(r.status_code == 200 for r in responses)
            rows = responses[0].json()["loads"]
            assert [r["dp_rank"] for r in rows] == [0, 2]
            assert all(r.json()["loads"] == rows for r in responses)
            engine.engine_core.call_utility_async.assert_not_called()

    asyncio.run(run())


def test_stats_disabled_publishes_load_without_draining_metrics():
    from vllm.v1.core.sched.scheduler import Scheduler

    install_router_load()
    scheduler = make_scheduler()
    scheduler.log_stats = False
    scheduler.waiting.append(req("one"))
    stats = Scheduler.make_stats(scheduler)
    assert stats.num_waiting_reqs == 1
    assert stats.ascend_router_load["router_load"]["p_pending_uncached_tok"] == 65
    assert Scheduler.make_stats(scheduler) is None


def test_dp_index_survives_local_rank_reset():
    scheduler = make_scheduler()
    scheduler.vllm_config.parallel_config.data_parallel_index = 1
    stats = SchedulerStats()
    assert attach_load(scheduler, stats)
    assert stats.ascend_router_load["dp_rank"] == 1


def test_async_and_balance_scheduler_publish_with_same_base(monkeypatch):
    from vllm.v1.core.sched import scheduler as module
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    # Simulate an early import of AsyncScheduler before the Ascend platform
    # binds the Scheduler name to another subclass.
    class BalanceScheduler(module.Scheduler):
        pass

    monkeypatch.setattr(module, "Scheduler", BalanceScheduler)
    install_router_load()
    for cls in (AsyncScheduler, BalanceScheduler):
        scheduler = make_scheduler()
        scheduler.log_stats = False
        assert cls.make_stats(scheduler).ascend_router_load["dp_rank"] == 0


def test_idle_retained_transfer_pages_then_final_release():
    scheduler = make_scheduler()
    manager = scheduler.kv_cache_manager
    transferring = req("transfer", 32)
    manager.allocate_slots(transferring, 32)
    occupied = SchedulerStats()
    assert attach_load(scheduler, occupied)
    assert occupied.ascend_router_load["router_load"]["kv_used_tok"] == 32
    manager.free(transferring)
    released = SchedulerStats()
    assert attach_load(scheduler, released)
    assert released.ascend_router_load["router_load"]["kv_used_tok"] == 0


def test_v034_three_wait_queues_and_deferred_subset():
    from vllm.v1.metrics.stats import PrefixCacheStats
    from vllm.v1.request import RequestStatus

    from vllm_ascend.observability.router_load_stats import load_only_stats

    scheduler = make_scheduler()
    scheduler.waiting = [req("a", 15), req("b", 16), req("c", 17)]
    remote = req("remote", 64)
    remote.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    remote.num_computed_tokens = 48
    scheduler.kv_holding_waiting = [remote, req("d", 20)]
    scheduler.async_kv_waiting = [req("e", 25)]
    scheduler.deferred_waiting = {remote, scheduler.waiting[0]}
    scheduler._kv_fetch_counts = {"queued": 1}
    manager = scheduler.kv_cache_manager
    manager.log_stats = True
    manager.prefix_cache_stats = PrefixCacheStats()
    manager.prefix_cache_stats.record(128, 96, False)
    stats = load_only_stats(scheduler)
    assert (stats.num_waiting_reqs, stats.num_skipped_waiting_reqs) == (4, 2)
    assert stats.num_kv_fetch_reqs_by_stage == {"queued": 1}
    load = stats.ascend_router_load["router_load"]
    assert load["waiting_reqs"] == load["inflight_reqs"] == 6
    assert load["p_pending_uncached_tok"] == 15 + 16 + 17 + 20 + 25
    assert load["p_bootstrap_uncached_tok"] == 16
    assert (manager.prefix_cache_stats.queries, manager.prefix_cache_stats.hits) == (128, 96)
    assert stats.prefix_cache_stats.queries == 0


@pytest.mark.parametrize("allowed", [None, [], ["other"], ["other", "ascend_router_load"]])
def test_router_load_opt_in(monkeypatch, allowed):
    from vllm import envs, plugins

    from vllm_ascend import register_router_load
    from vllm_ascend.patch import patch_router_load

    install = Mock()
    monkeypatch.setattr(patch_router_load, "install_router_load", install)
    monkeypatch.setattr(envs, "VLLM_PLUGINS", allowed)
    loaders = (plugins.load_general_plugins, plugins.load_endpoint_plugins)
    register_router_load()
    assert install.call_count == int("ascend_router_load" in (allowed or ()))
    assert loaders == (plugins.load_general_plugins, plugins.load_endpoint_plugins)


def test_serve_logger_is_additive_and_installed_once(monkeypatch):
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_ascend.patch.patch_router_load import _install_logger

    @classmethod
    def capture(cls, config, stat_loggers=None, **kwargs):
        return stat_loggers, kwargs

    monkeypatch.setattr(AsyncLLM, "from_vllm_config", capture)
    _install_logger()
    first = AsyncLLM.from_vllm_config
    _install_logger()
    assert first == AsyncLLM.from_vllm_config
    supplied = [Mock()]
    result, kwargs = first(None, supplied, disable_log_stats=True)
    assert result == [*supplied, RouterLoadStatLogger]
    assert kwargs == {"disable_log_stats": True}
    assert first(None, stat_loggers=result)[0] == result
