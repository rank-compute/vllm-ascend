# Router load snapshots on vLLM 0.34

## Enable the plugin

Install the same Ascend build on the API server and all EngineCore processes.
Add `ascend_router_load` to the existing `VLLM_PLUGINS` allowlist before
starting vLLM. Keep all required platform, model and connector entries.
For example, a deployment using only the standard Ascend plugins can use

```bash
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,ascend_router_load
vllm serve "$MODEL" --port 8000
```

The default is off. With an unset allowlist the upstream loader calls general
plugins automatically, so the registration function checks for explicit opt-in.
Only generation servers expose these endpoints. Use the same authentication
headers as other v1 API calls. Native `/load` and `/metrics` remain available.

```bash
curl -fsS 'http://127.0.0.1:8000/v1/loads?include=router_load'
curl -fsS 'http://127.0.0.1:8000/v1/load?include=core,disagg,router_load'
```

Both paths use the same handler. The default sections are `core,disagg,router_load`.
Adding `requests` includes per-request prefill diagnostics with engine request
IDs and token counts. Keep access restricted to trusted clients. An invalid
section returns 400. An unavailable engine, logger or initial rank returns 503.
Successful responses set `Cache-Control: no-store`.

## Read the response

Each entry in `loads` contains one `dp_rank`. Internal DP reports all managed
ranks. External DP reports the local ranks, so poll each frontend. Do not
multiply by the tensor parallel size. Schema v2 retains the original Router
fields and adds an engine instance ID and prefill diagnostics.

| Field in `router_load` | Meaning |
| --- | --- |
| `role` | 0 for producer, 1 for consumer, 2 for unified or kv_both |
| `seq`, `instance_id` | Increasing sequence within one scheduler lifetime. Polling does not advance it. |
| `running_reqs`, `waiting_reqs` | Native counts across running and three waiting queues. Deferred requests are already counted. |
| `p_pending_uncached_tok` | Remaining waiting and chunked prefill tokens after progress, local hits and the estimate below |
| `p_bootstrap_uncached_tok` | Remaining compute for requests awaiting remote KV, excluding accounted transfer tokens |
| `d_used_kv_tok`, `kv_used_tok` | Largest active group footprint, deduplicating shared blocks and ignoring null SWA holes. The second field includes producers. |
| `d_pending_raw_tok` | Logical demand beyond reserved positions, including preempted requests |
| `token_usage`, `page_size` | Native physical pool usage and the least common multiple of logical group block sizes |

For a waiting request with unknown external hits, subtract the read-only local
prefix hit and estimate external reuse from the remaining tokens. Each DP rank
tracks a 300-second token-weighted connector hit rate, separately for first
admission and preemptions. No samples means no discount. An estimate preserves
the mandatory recompute suffix. Prompt scoring respects the native local
prefix bound and bypasses external estimates. Never discount recorded progress
twice. The prefill upper bounds and estimated discount are exposed under
`router_load.prefill`. The estimate cannot guarantee a successful transfer.

## Operation

The plugin observes the existing scheduler stats once. It installs the logger
through the Python server's `AsyncLLM.from_vllm_config(stat_loggers=...)` path.
An unconditional stat logger entry point would change the behavior of
`--disable-log-stats` when the allowlist is unset. With the plugin enabled,
vLLM can collect custom statistics even when default logging is disabled.
If the scheduler emits no native counters, connector history is unavailable.

Active snapshots are throttled to one per 250 ms, with immediate publication at
idle transitions. The HTTP path reads the last snapshot without issuing
EngineCore RPCs, GPU queries or remote KV lookups. Use `snapshot.age_upper_bound_ms`
to diagnose age. The handler does not reject a snapshot solely because it is old.
For multiple API processes, let vLLM create its local Prometheus multiprocess
directory or provide an empty directory unique to this launch. Each rank's
snapshot is published atomically there because each scheduler update reaches
only one frontend. The Router needs no shared volume.

Run the focused CPU tests against vLLM 0.34 with

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest --noconftest -q tests/ut/observability/test_router_load*.py
```

After reinstalling the package, check the installed entry points, typed stats
and HTTP responses in an isolated CPU process from the repository root.

```bash
PYTHONPATH="$PWD" TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=ascend_router_load \
  python tests/e2e/cpu/router_load_smoke.py
```
