# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU contracts: native vLLM Request/KVCacheManager, no NPU model required."""

import asyncio
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import httpx
import pytest
import torch
from fastapi import FastAPI
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, SlidingWindowSpec
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.observability.router_load import collect_scheduler_load
from vllm_ascend.observability.router_load_api import RouterLoadEndpoint
from vllm_ascend.observability.router_load_stats import RouterLoadStatLogger, install_stats_field


def collect_load(engine):
    return collect_scheduler_load(engine.scheduler, engine.vllm_config)


class _Scheduler(NS):
    get_request_counts = Scheduler.get_request_counts


def make_engine(role=None, rank=0, groups=1):
    init_none_hash(sha256)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.float16)
    config = KVCacheConfig(1024, [], [KVCacheGroupSpec([f"layer{i}"], spec) for i in range(groups)])
    manager = KVCacheManager(config, 4096, scheduler_block_size=16, hash_block_size=16, enable_kv_cache_events=True)
    return NS(
        scheduler=_Scheduler(
            kv_cache_manager=manager,
            waiting=[],
            kv_holding_waiting=[],
            async_kv_waiting=[],
            running=[],
            deferred_waiting=set(),
            _kv_fetch_counts={},
        ),
        vllm_config=NS(
            parallel_config=NS(data_parallel_rank=rank),
            kv_transfer_config=NS(kv_role=role) if role is not None else None,
        ),
    )


def req(name, tokens=65):
    return Request(
        name,
        list(range(tokens)),
        SamplingParams(max_tokens=32),
        None,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def test_idle_roles_sequence_and_rank():
    for role, expected in [(None, 2), ("kv_both", 2), ("kv_producer", 0), ("kv_consumer", 1)]:
        engine = make_engine(role, rank=7)
        a, b = collect_load(engine), collect_load(engine)
        assert a["dp_rank"] == 7
        assert a["router_load"]["role"] == expected
        assert a["router_load"]["page_size"] == 16
        assert b["router_load"]["seq"] > a["router_load"]["seq"]
        assert a["router_load"]["d_used_kv_tok"] == 0
        assert a["router_load"]["p_pending_uncached_tok"] == 0


def test_native_prefix_hit_free_cache_and_read_only_lookup():
    engine = make_engine()
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    warm = req("warm")
    assert manager.allocate_slots(warm, 64) is not None
    manager.cache_blocks(warm, 64)
    manager.free(warm)
    query = req("waiting")
    query.kv_cache_report_mode = "full"
    scheduler.waiting.append(query)
    events_before = list(manager.block_pool.kv_event_queue)
    free_before = manager.block_pool.get_num_free_blocks()
    blocks_before = {k: list(v) for k, v in manager.coordinator.single_type_managers[0].req_to_blocks.items()}
    load = collect_load(engine)["router_load"]
    assert load["p_pending_uncached_tok"] == 1  # native prefix hit = 64/65
    assert load["d_used_kv_tok"] == 0  # free-but-cached pages are NOT active KV
    assert load["d_pending_raw_tok"] == 65
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert list(manager.block_pool.kv_event_queue) == events_before
    assert dict(manager.coordinator.single_type_managers[0].req_to_blocks) == blocks_before
    assert query.num_computed_tokens == 0


def test_shared_pages_not_double_counted_across_requests_or_groups():
    engine = make_engine(groups=2)
    manager = engine.scheduler.kv_cache_manager
    warm = req("warm")
    manager.allocate_slots(warm, 64)
    manager.cache_blocks(warm, 64)
    query = req("shared")
    blocks, hit, _ = manager.get_computed_blocks(query)
    assert hit == 64
    manager.allocate_slots(query, 1, num_new_computed_tokens=hit, new_computed_blocks=blocks)
    for request in [warm, query]:
        request.num_computed_tokens = 65
        request.status = RequestStatus.RUNNING
    engine.scheduler.running = [warm, query]
    load = collect_load(engine)["router_load"]
    assert load["d_used_kv_tok"] == 80  # four shared pages + one new, NOT times two groups
    assert load["p_pending_uncached_tok"] == 0


def test_chunked_prefill_retraction_remote_preallocation_and_release():
    engine = make_engine("kv_consumer")
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    transfer = req("transfer", 64)
    manager.allocate_slots(transfer, 64)
    transfer.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.kv_holding_waiting = [transfer]
    retracted = req("retracted", 32)
    retracted.status = RequestStatus.PREEMPTED
    scheduler.waiting = [retracted]
    load = collect_load(engine)["router_load"]
    assert load["d_used_kv_tok"] == 64
    assert load["d_pending_raw_tok"] == 32  # transfer is already fully allocated
    assert load["transfer_reqs"] == load["retracted_reqs"] == 1
    assert load["p_pending_uncached_tok"] == load["p_bootstrap_uncached_tok"] == 0
    manager.free(transfer)
    scheduler.kv_holding_waiting.clear()
    assert collect_load(engine)["router_load"]["d_used_kv_tok"] == 0

    engine = make_engine()
    chunk = req("chunk", 100)
    engine.scheduler.kv_cache_manager.allocate_slots(chunk, 32)
    chunk.num_computed_tokens = 32
    engine.scheduler.running = [chunk]
    load = collect_load(engine)["router_load"]
    assert load["p_pending_uncached_tok"] == load["d_pending_raw_tok"] == 68
    assert load["d_used_kv_tok"] == 32


def test_producer_scope_and_skip_prefix_read():
    engine = make_engine("kv_producer")
    a = req("a", 40)
    engine.scheduler.waiting = [a]
    load = collect_load(engine)["router_load"]
    assert load["p_pending_uncached_tok"] == 40
    assert load["d_used_kv_tok"] == load["d_pending_raw_tok"] == 0
    engine.scheduler.kv_cache_manager.enable_caching = False
    engine.scheduler.kv_cache_manager.coordinator.find_longest_cache_hit = Mock(side_effect=AssertionError("lookup"))
    assert collect_load(engine)["router_load"]["p_pending_uncached_tok"] == 40


def test_null_holes_and_shared_pages_in_hybrid_groups():
    engine = make_engine("kv_consumer")
    block = lambda idx, null=False: NS(block_id=idx, is_null=null)
    engine.scheduler.kv_cache_manager.coordinator.single_type_managers = [
        NS(block_size=16, req_to_blocks={"a": [block(1), block(2)], "b": [block(1), block(3)]}),
        NS(block_size=32, req_to_blocks={"a": [block(0, True), block(4)]}),
    ]
    engine.scheduler.kv_holding_waiting = [req("a", 64)]
    load = collect_load(engine)["router_load"]
    assert load["page_size"] == 32
    assert load["d_used_kv_tok"] == 48  # max(3*16, 1*32); ignore null and duplicate page
    assert load["d_pending_raw_tok"] == 0  # SWA holes still cover logical positions


def frontend(*engines):
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.metrics.stats import SchedulerStats
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    install_stats_field()
    ranks = [engine.vllm_config.parallel_config.data_parallel_rank for engine in engines]
    store = RouterLoadStatLogger(None, ranks)
    decoder = MsgpackDecoder(EngineCoreOutputs)
    encoder = MsgpackEncoder()

    def publish():
        for engine in engines:
            stats = SchedulerStats()
            stats.ascend_router_load = row = collect_load(engine)
            output = EngineCoreOutputs(engine_index=row["dp_rank"], scheduler_stats=stats)
            result = decoder.decode(encoder.encode(output))
            store.record(result.scheduler_stats, None, engine_idx=result.engine_index)

    publish()
    return NS(engine_core=NS(ensure_alive=Mock()), logger_manager=NS(stat_loggers=[store]), publish=publish)


def test_http_contract_alias_sections_errors_and_dp_failure():
    async def run():
        app = FastAPI()
        plugin = RouterLoadEndpoint()
        plugin.attach_router(app)
        engine = frontend(make_engine())
        await plugin.init_state(engine, app.state, None)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for path in ["/v1/loads", "/v1/load"]:
                response = await client.get(path + "?include=core,disagg,router_load")
                assert response.status_code == 200
                load = response.json()["loads"][0]
                assert {"dp_rank", "num_running_reqs", "num_waiting_reqs", "disaggregation", "router_load"} <= set(load)
                assert load["router_load"]["schema_version"] == 2
            response = await client.get("/v1/loads?include=core")
            assert "router_load" not in response.json()["loads"][0]
            assert "num_running_reqs" in response.json()["loads"][0]
            assert (await client.get("/v1/loads?include=unknown")).status_code == 400
            engine.engine_core.ensure_alive.side_effect = RuntimeError("engine unavailable")
            response = await client.get("/v1/loads")
            assert response.status_code == 503 and "loads" not in response.json()

    asyncio.run(run())


@pytest.mark.parametrize("mtp", [False, True])
def test_native_hybrid_swa_and_mtp_prefix_boundaries(mtp):
    engine = make_engine()
    full = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.float16)
    swa = SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.float16, sliding_window=32)
    config = KVCacheConfig(
        1024, [], [KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["swa"], swa, is_eagle_group=mtp)]
    )
    manager = KVCacheManager(
        config, 4096, scheduler_block_size=16, hash_block_size=16, use_eagle=mtp, enable_kv_cache_events=True
    )
    engine.scheduler.kv_cache_manager = manager
    warm = req("warm", 129)
    manager.allocate_slots(warm, 128)
    manager.cache_blocks(warm, 128)
    manager.free(warm)
    query = req("query", 129)
    query.kv_cache_report_mode = "full"
    engine.scheduler.waiting = [query]
    before_events = list(manager.block_pool.kv_event_queue)
    load = collect_load(engine)["router_load"]
    assert list(manager.block_pool.kv_event_queue) == before_events
    native_hit = manager.get_computed_blocks(query)[1]
    assert native_hit > 0
    assert load["p_pending_uncached_tok"] == 129 - native_hit


@pytest.mark.parametrize("limit,expected_hit", [(None, 64), (0, 0), (23, 16)])
def test_prompt_scoring_respects_native_cache_bound(limit, expected_hit):
    from vllm_ascend.observability.router_load_history import history_for

    engine = make_engine("kv_producer")
    scheduler = engine.scheduler
    manager = scheduler.kv_cache_manager
    warm = req("warm", 65)
    manager.allocate_slots(warm, 64)
    manager.cache_blocks(warm, 64)
    manager.free(warm)
    query = req("query", 65)
    if limit is not None:
        query.sampling_params = SamplingParams(
            max_tokens=32, prompt_logprobs=1, prompt_logprob_start=limit, skip_reading_prefix_cache=False
        )
        query.prefix_cache_hit_limit = query.get_prefix_cache_hit_limit()
    scheduler.waiting.append(query)
    history_for(scheduler).normal.add(1, 64, 64, time.monotonic())
    row = collect_load(engine)
    assert row["requests"][0]["device_lookup_hit_tokens"] == expected_hit
    assert manager.get_computed_blocks(query)[1] == expected_hit
    assert row["router_load"]["p_pending_uncached_tok"] == 65 - expected_hit
    assert row["requests"][0]["external_lookup_unknown"] == (limit is None)
