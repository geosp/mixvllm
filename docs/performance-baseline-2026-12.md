# December 2026 two-Spark performance baseline

Measured December 15-16, 2026, on the same two DGX Spark nodes (GB10, 121 GiB usable unified
memory each, DGX OS 7.6, kernel 6.17.0-1032-nvidia, driver 595.99.02, CUDA 13.2 reported
by nvidia-smi). The model remained `nvidia/Qwen3.8-Flash-Next-NVFP4` (123.6 GiB of checkpoint
weights in the preflight). Goal: improve interactive personal coding without losing the
262144-token per-request context limit, vision capability or support for up to four scheduled
sequences.

## Reference configuration

| Setting | Original | Current |
|---|---|---|
| Cluster image | `vllm/vllm-openai:v0.32.0` | `vllm/vllm-openai:v0.35.0` (linux/arm64) |
| NCCL HCAs | `roceP2p1s0f0` | `roceP2p1s0f0,rocep1s0f0` |
| GID index | 0 | 3 (verified IPv4 RoCE v2 on both rails) |
| GPU memory utilization | 0.70 | 0.70 |
| Maximum sequences | 8 | 4 |
| Maximum batched tokens | 8192 | 16384 |
| Maximum model length | 262144 | 262144 |
| MTP draft tokens | 2 | 3 |
| Tensor / expert parallelism | TP=2, EP enabled | unchanged |
| All-to-all backend | allgather_reducescatter | unchanged |
| Default effort | low | low |

Keep the existing text/image path and tool/reasoning parsers: no text-only restriction was added.
The image, HCA list and GID change are in `docker/cluster.yml`; the model-specific tuning is
in `docker/config/model_registry.yml`. The local trial used commit
`9c4e707` (parent `82d3b98`) and a scratch cluster YAML. This PR reproduces those effective
settings; it is not the same Git commit. The v0.35.0 ARM64 image ID reported by the host was
`sha256:97851f0c9bd4d1601fd78f1d63d315ca538835b9853b8f6486219587caf24fa1`.

## Speed evaluation

Each row in the raw table represents one invocation of the repository's `speed` suite,
effort low, seed 1. Prose and code use the suite's 512-token forced generation and elapsed
request time, which includes first-token latency. The speed suite executes once per invocation
even when `--repeat 3` is passed. The original single-rail baseline has only one sample; subsequent
configurations have multiple samples. Values are as reported by the evaluation runner.
Mean values below are arithmetic means of the reported samples, not a confidence interval.

| Configuration | Samples | Prose (tok/s) | Code (tok/s) | Short (s) | Draft acceptance |
|---|---:|---:|---:|---:|---:|
| v0.32 single rail, GID 0, MTP2 | 1 | 35.70 | 50.90 | 2.910 | 59.00% |
| v0.32 dual rail, GID 3, MTP2 | 4 | 41.60 | 52.15 | 2.770 | 58.75% |
| v0.35 dual rail, MTP2 / 8 seq / 8192 batch | 4 | 44.00 | 54.20 | 2.735 | 60.75% |
| v0.35 dual rail, MTP3 / 4 seq / 16384 batch | 5 | 44.64 | 54.60 | 2.884 | 48.40% |

Relative to the initial single-rail sample, the current mean is +25.0% prose, +7.3% code and
~0.9% lower short-response time. Relative to the immediately preceding v0.35 configuration,
the current mean is +1.5% prose, +0.7% code, +5.4% short-response time, and -12.35 percentage
points draft acceptance. The HCA/GID changes were tested together; the MTP/sequence/batch
changes were also tested together. These observations cannot isolate any single parameter's effect.

### Individual speed samples

| Configuration | Sample | Prose tok/s | Code tok/s | Short s | Accept % |
|---|---:|---:|---:|---:|---:|
| v0.32 single | 1 | 35.7 | 50.9 | 2.91 | 59 |
| v0.32 dual | 1 | 35.1 | 53.7 | 3.01 | 59 |
| v0.32 dual | 2 | 44.1 | 53.0 | 2.63 | 60 |
| v0.32 dual | 3 | 43.4 | 51.3 | 2.58 | 58 |
| v0.32 dual | 4 | 43.8 | 50.6 | 2.86 | 58 |
| v0.35 dual | 1 | 40.8 | 54.3 | 2.30 | 61 |
| v0.35 dual | 2 | 45.1 | 54.4 | 2.59 | 62 |
| v0.35 dual | 3 | 44.6 | 53.9 | 2.98 | 60 |
| v0.35 dual | 4 | 45.5 | 54.2 | 3.07 | 60 |
| v0.35 optimized | 1 | 43.2 | 52.3 | 3.19 | 46 |
| v0.35 optimized | 2 | 43.2 | 49.8 | 2.99 | 44 |
| v0.35 optimized | 3 | 45.5 | 57.7 | 2.72 | 52 |
| v0.35 optimized | 4 | 49.0 | 54.9 | 2.96 | 52 |
| v0.35 optimized | 5 | 42.3 | 58.3 | 2.56 | 48 |

Retest from the control machine while no other session is generating:

```bash
for n in 1 2 3 4 5; do
  uv run spark-cluster eval run speed --tag "v035_personal_baseline_$n" --effort low --seed 1 || break
done
uv run spark-cluster eval report
```

## Observed interactive coding

Separate independent coding sessions used the server's ten-second log intervals (not identical
prompts, output lengths or cache state). Averages are interval averages, including intervals with
prompt processing/client transitions; the decode-only subset uses zero prompt throughput.
Do not treat these as controlled A/B tests.

| Observation | v0.35 dual, MTP2 | v0.35 optimized |
|---|---:|---:|
| Sample intervals | 83 | 82 |
| Mean generation (tok/s) | 46.6 | 51.6 |
| Mean decode-only (tok/s) | 50.7 | 52.3 |
| Peak 10-second generation (tok/s) | 64.9 | 79.0 |
| Max observed KV cache usage | 38.9% | 52.2% |
| Requests waiting in samples | 0 | 0 |

Mean interval throughput increased ~10.7%; decode-only mean ~3.2%; peak ~21.7%.
The 79 tok/s interval had mean acceptance length 3.93 (near the four-token maximum)
and 97.7% draft acceptance. Acceptance was much lower in other intervals. The optimized
coding samples had roughly 57.4% weighted draft acceptance; the third-position acceptance was
~43.7%. These observations support retaining the current profile for a single developer,
not a guarantee that MTP3 accelerates every prompt.

## Startup and TTFT

As reported by the readiness summaries (one observed start per configuration, head-start to
ready only; image pulls are not included). No corresponding total is available for the
December single-rail baseline.

| Configuration | Head load | Worker load | Warmup | Total | Test TTFT |
|---|---:|---:|---:|---:|---:|
| v0.32 dual | 14m00s | 6m57s | 6m14s | 20m50s | 0.21s |
| v0.35 dual | 3m10s | 2m23s | 8m21s | 12m15s | 0.48s |
| v0.35 optimized | 2m34s | 2m30s | 4m29s | 7m39s | 0.53s |

Observed total startup time decreased 63.3% from the v0.32 dual-rail run (13m11s saved).
There was a long head loading interval in that run, and kernel/compile cache state may
differ across restarts. Do not infer a cold-start gain of that size or attribute it entirely
to one change. The single-request TTFT sample was worse; repeated controlled streaming
TTFT/prefill measurements remain to be done. The detailed local startup history remains
gitignored in `docs/startups.csv`.

## Host infrastructure

- Both RoCE links measured ~98.02 Gb/s simultaneously in the raw 64 KiB RDMA write test
  (~196.04 Gb/s aggregate, not a GPU collective measurement). Both HCAs appear in NCCL's
  `NET/IB : Using` log on both nodes; OOB remains on the original mesh.
- NFS/RDMA remains on 192.168.100.x, with 16384 KiB read-ahead. The same 10 GB shard was
  read at 1.1 GB/s after a failed boot-time read-ahead service and 3.2 GB/s after restoring
  the service and rebooting in the head-first order. The 2.9x observation is a sequential
  read benchmark (client/server cache conditions may differ), not a generation-speed gain.
- Recovered approximately 164 GiB of stale hidden local Hugging Face model/cache data
  under the worker's NFS mount, taking worker available disk from 417 GiB to 580 GiB.
  The shared active models were preserved. Do not repeat cleanup without verifying the
  underlying local filesystem and the actual model files; this PR does not automate deletion.
- Persistent second-rail activation and the revised NFS read-ahead unit are documented in
  the [host setup guide](../multi_node_gpu_cluster_with_rdma/setup.md) and
  [Docker guide](../docker/README.md#host-setup). Host changes are manual prerequisites;
  merging the PR does not configure NetworkManager, cables or systemd.

## Memory and outstanding validation

At the current 0.70 memory budget, the engine logged 12.27 GiB of available KV memory on
the head and 9.95 GiB on the worker, 418875 KV cache tokens and 1.60x maximum estimated
concurrency at the full 262144-token request length. The earlier v0.32 dual-rail run
reported 648842 KV tokens, so capacity decreased across the changes. Four scheduled
sequences do not mean four simultaneous maximum-context requests fit in cache.

During the current coding session, `free -h` showed ~24 GiB and ~25 GiB available on head
and worker respectively; swap occupancy was ~6.6 GiB and ~3.6 GiB. A six-row vmstat
sample (first row is since boot) showed no swap-out and only brief small swap-ins on the
head in the subsequent intervals, zero I/O wait, and rounded memory PSI avg10/60/300
of 0.00 on both hosts. This is a short observation, not proof of no memory pressure ever.

Open validation items:
- Run the full coding, tool and vision evaluations on the new runtime; only speed and
  independent coding observations were collected here. Multimodal support is retained
  in configuration but has not been separately regression-tested on the new image.
- Exercise two to four concurrent agents with long contexts; observe queueing, KV capacity,
  swaps and memory PSI. No change to 0.75 or 0.80 memory utilization is included.
- Repeat single-rail/dual-rail and MTP2/MTP3 comparisons independently if causal attribution
  is needed; repeat cold and warm startups under comparable cache conditions.
- vLLM image selection is cluster-wide; other registry models were not revalidated on v0.35.
  Use a separate `-c` cluster YAML pinned to the prior version for compatibility checks.
- Image redistribution over the mesh is tracked in [#1](https://github.com/geosp/mixvllm/issues/1).
  FlashInfer cache persistence and automatic NFS recovery after worker-first reboot are
  separate deferred work, not part of this baseline.

## Rollout and rollback

This PR changes Git-tracked settings and docs only. Stop ongoing evaluations/coding sessions
before any actual restart. Verify both rails and the worker NFS mount/read-ahead as above.
Keep a known-good Git ref and the exact active YAML (including any scratch `-c` file), and
ensure a clean checkout on each node before switching versions. Do not overwrite local
experimental branches or use a force pull.

After review and merge, use the same reviewed commit on the controller and both nodes.
On the controller run:

```bash
uv run spark-cluster check
uv run spark-cluster sync --dry-run
uv run spark-cluster up --timeout 45
```

Check health, NCCL log on both nodes, and effective startup arguments. Monitor
`vmstat 1 6`, `free -h`, `/proc/pressure/memory` and KV usage during a coding session.

If rollback is needed, stop with the active cluster file; switch all three checkouts
to the same saved known-good ref and use the associated cluster YAML with `-c` if needed.
Run check, sync dry-run and up again. To restore the former v0.32 single-rail setup,
`82d3b98` contains the original registry and cluster settings; leave the second physical
rail configured but excluded from NCCL. For the local experiment, `experiment/v035-personal`
at `9c4e707` plus the tested v0.35 dual-rail scratch YAML remains a known-good rollback
option if preserved on all three machines. Do not restore the old unused-NIC shutdown script
for a dual-rail profile.
