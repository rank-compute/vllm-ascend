# SPDX-License-Identifier: Apache-2.0
"""Exercise installed vLLM plugins, typed engine output and both HTTP consumers.

Run in a fresh process with VLLM_PLUGINS=ascend_router_load. No model or NPU
is required. The scheduler fixture has real requests and a native KV manager.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from fastapi import FastAPI
from prometheus_client.parser import text_string_to_metric_families
from vllm.config import ObservabilityConfig
from vllm.entrypoints.serve.instrumentator.metrics import attach_router
from vllm.plugins import load_general_plugins
from vllm.plugins.endpoint_plugins.interface import attach_endpoint_plugins, init_endpoint_plugins_state
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.loggers import StatLoggerManager
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from tests.ut.observability.test_router_load import make_engine, req
from vllm_ascend.observability.router_load_stats import RouterLoadStatLogger


async def main():
    load_general_plugins()
    config = SimpleNamespace(
        model_config=SimpleNamespace(served_model_name="probe", max_model_len=4096, is_diffusion=False),
        observability_config=ObservabilityConfig(),
        kv_transfer_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        lora_config=None,
        watermark_config=None,
    )
    manager = StatLoggerManager(
        config, engine_idxs=[0, 1], custom_stat_loggers=[RouterLoadStatLogger], enable_default_loggers=False
    )
    app = FastAPI()
    attach_endpoint_plugins(app, ("generate",))
    attach_router(app)
    engine = SimpleNamespace(logger_manager=manager, engine_core=SimpleNamespace(ensure_alive=Mock()))
    await init_endpoint_plugins_state(engine, app.state, None)
    encoder, decoder = MsgpackEncoder(), MsgpackDecoder(EngineCoreOutputs)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for rank in (0, 1):
            # Returning a partial snapshot could send traffic to a missing rank.
            assert (await client.get("/v1/loads")).status_code == 503
            fixture = make_engine(rank=rank)
            s = fixture.scheduler
            s.vllm_config = fixture.vllm_config
            s.log_stats = s.kv_cache_manager.log_stats = True
            s.kv_metrics_collector = s.connector_prefix_cache_stats = None
            s.kv_cache_manager.prefix_cache_stats = PrefixCacheStats()
            s.kv_cache_manager.prefix_cache_stats.record(64, 32, False)
            s.async_kv_waiting.append(req(str(rank), 129 + rank))
            s.deferred_waiting.add(s.async_kv_waiting[0])
            output = EngineCoreOutputs(engine_index=rank, scheduler_stats=Scheduler.make_stats(s))
            decoded = decoder.decode(encoder.encode(output))
            manager.record(decoded.scheduler_stats, None, engine_idx=decoded.engine_index)

        rows = (await client.get("/v1/loads?include=router_load")).json()["loads"]
        assert [(r["dp_rank"], r["router_load"]["p_pending_uncached_tok"]) for r in rows] == [(0, 129), (1, 130)]
        assert (await client.get("/v1/load?include=router_load")).json()["loads"] == rows
        metrics = (await client.get("/metrics")).text
        values = {
            (s.name, s.labels.get("engine")): s.value
            for m in text_string_to_metric_families(metrics)
            for s in m.samples
        }
        for rank in ("0", "1"):
            assert values["vllm:num_requests_waiting", rank] == 1
            assert values["vllm:prefix_cache_queries_total", rank] == 64
            assert values["vllm:prefix_cache_hits_total", rank] == 32
    print("PASS: two DP ranks, both aliases, and native Prometheus counters")


if __name__ == "__main__":
    asyncio.run(main())
