# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Opt-in Ascend load endpoint serving cached scheduler snapshots."""

import time

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse
from vllm.logger import logger

from vllm_ascend.observability.router_load_stats import RouterLoadStatLogger

LOAD_SECTIONS = frozenset({"core", "disagg", "router_load", "requests"})


class RouterLoadEndpoint:
    name = "ascend_router_load"
    required_tasks = ("generate",)

    def attach_router(self, app: FastAPI):
        router = APIRouter()
        router.add_api_route("/v1/loads", self.loads, methods=["GET"])
        router.add_api_route("/v1/load", self.loads, methods=["GET"], include_in_schema=False)
        app.include_router(router)

    async def init_state(self, engine_client, state, args):
        state.ascend_router_engine = engine_client

    async def loads(self, request: Request, include: str = "core,disagg,router_load"):
        sections = {part.strip() for part in include.split(",") if part.strip()}
        if not sections or sections - LOAD_SECTIONS:
            return JSONResponse(
                {"error": "include must contain core, disagg, router_load and/or requests"}, status_code=400
            )
        engine = getattr(request.app.state, "ascend_router_engine", None)
        manager = getattr(engine, "logger_manager", None)
        try:
            reader = next(x for x in manager.stat_loggers if isinstance(x, RouterLoadStatLogger))
            engine.engine_core.ensure_alive()
            rows = reader.read()
            if not rows:
                raise RuntimeError("No router load snapshots")
        except Exception as exc:
            logger.debug("Router load snapshot failed: %s", exc)
            return JSONResponse({"error": "Router load snapshot is unavailable"}, status_code=503)
        loads = []
        for row in rows:
            load = row["router_load"]
            entry = {"dp_rank": row["dp_rank"]}
            if "router_load" in sections:
                entry["router_load"] = load
            if "requests" in sections:
                entry["requests"] = row["requests"]
            if "core" in sections:
                entry.update(
                    num_running_reqs=load["running_reqs"],
                    num_waiting_reqs=load["waiting_reqs"],
                    num_waiting_uncached_tokens=load["p_pending_uncached_tok"] + load["p_bootstrap_uncached_tok"],
                    num_used_tokens=load["kv_used_tok"],
                    num_total_tokens=load["kv_used_tok"] + load["d_pending_raw_tok"],
                    token_usage=load["token_usage"],
                )
            if "disagg" in sections:
                entry["disaggregation"] = {
                    "mode": ("prefill", "decode", "null")[load["role"]],
                    "prefill_bootstrap_queue_reqs": load["bootstrap_reqs"],
                    "decode_prealloc_queue_reqs": load["prealloc_reqs"],
                    "decode_transfer_queue_reqs": load["transfer_reqs"] if load["role"] != 0 else 0,
                    "decode_retracted_queue_reqs": load["retracted_reqs"] if load["role"] != 0 else 0,
                }
            loads.append(entry)
        oldest_us = min(row["router_load"]["seq"] for row in rows)
        snapshot = {
            "age_upper_bound_ms": max(0, (time.time_ns() // 1000 - oldest_us) / 1000),
            "max_age_ms": None,
            "refresh_inflight": False,
            "last_query_duration_ms": None,
        }
        return JSONResponse({"loads": loads, "snapshot": snapshot}, headers={"Cache-Control": "no-store"})
