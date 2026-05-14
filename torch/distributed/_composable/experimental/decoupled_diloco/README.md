# Decoupled DiLoCo on FSDP2 — Design Document (Research Prototype)

**Status:** Draft v0.1
**Scope:** Single-node prototype, PyTorch FSDP2 inner training, asynchronous
cross-learner sync via a central Syncer process.
**Non-goals (for v0.1):** Multi-node deployment, NCCL across learners,
production-grade persistence, MoE-specific handling, vision tasks.

---

## 1. Background

### 1.1 The paper: Decoupled DiLoCo

Decoupled DiLoCo (Douillard et al., arXiv:2604.21428) extends DiLoCo by
breaking the SPMD lock-step assumption of large-scale pre-training. The
algorithm partitions the cluster into:

- **M independent learners.** Each learner runs inner optimization (AdamW)
  on its own data shard for many steps, without blocking on peers.
- **One central syncer.** The syncer runs outer optimization (SGD +
  Nesterov momentum) on parameter *fragments*, advancing as soon as a
  configurable **quorum** of learners reports.

Key mechanisms relevant to this prototype:

1. **Model fragmentation.** Parameters are partitioned into P fragments
   via balanced bin-packing. Each fragment has its own outer sync period
   `H_p` and a staggered offset `t_p` so fragment syncs are spread across
   wall-clock time. A single sync is itself *overlapped* across `tau`
   steps of inner training.
2. **Quorum + adaptive grace window.** The syncer commits an aggregation
   once `K <= M` learners have reported. It then waits an additional
   `xi_grace = max(0, tau * xi_step - (xi_quorum + xi_sync))` window for
   stragglers, where `xi_step` is per-step time and `xi_sync` is sync
   time. This bounds wait time without stalling.
3. **Token-weighted aggregation.** Each learner contribution `m` for
   fragment `p` is weighted by
   `w_{m,p} = c_tokens * (c_tokens / c_steps)` — quantity times quality
   (tokens per step). Weights are renormalized over the committed
   participant set.
4. **Radial-Directional Averaging (RDA).** Outer pseudo-gradients per
   fragment are decomposed into magnitude (norm) and direction (unit
   vector). The two are averaged separately and recomposed. RDA is more
   robust to staleness than vanilla weighted mean.
5. **Event tapes (Appendix E.1).** Deterministic replay of nondeterministic
   async runs via logged vector clocks, token counters, and failure
   events. Out of scope for v0.1 except as a logging hook.

The fault model the paper targets: transient learner slowdown, hardware
failure, full learner loss. The blast radius is at most one learner.

### 1.2 How FSDP2 works (the inner-training layer)

FSDP2 (also called "composable FSDP", or `fully_shard`) is the
per-parameter, DTensor-based successor to FSDP1. Each FSDP2 instance
internally is *fully synchronous SPMD* — it is **not** the async layer.
In this design every learner is an internally-synchronous FSDP2 replica;
the asynchrony lives entirely between learners.

**Public API** (`torch/distributed/fsdp/_fully_shard/_fully_shard.py:64-296`):

```python
fully_shard(
    module,
    mesh: DeviceMesh | None,
    reshard_after_forward: bool | int | None,
    mp_policy: MixedPrecisionPolicy,
    offload_policy: OffloadPolicy,
    ignored_params: set[nn.Parameter] | None,
    ...
)
```

`fully_shard` is a decorator (`@contract(state_cls=FSDPState)`) that
mutates the wrapped module in-place and makes it an `FSDPModule`. The
wrapped module exposes:

- `unshard(async_op: bool=False) -> UnshardHandle | None` — explicitly
  all-gather params (e.g. to materialize them for an outer optimizer).
- `reshard()` — drop the unsharded copy and free memory.
- `reset_iter_state()` — clean up FSDP's internal iteration state if a
  forward/backward raised mid-flight (critical for fault recovery).

**Sharding model.** Each `nn.Parameter` is replaced by an
`FSDPParam` (`_fsdp_param.py:157-221`) that owns:

- `sharded_param: nn.Parameter` — a DTensor sharded on dim-0 across the
  shard mesh dimension. This is what's registered on the module 99% of
  the time, and what optimizers see.
- `_unsharded_param: nn.Parameter` — full-size param materialized
  on-demand by `unshard()` (or pre-forward); freed by `reshard()`.
- `_sharded_param_data: torch.Tensor` — the 1D flattened local shard.

Parameters are bucketed into `FSDPParamGroup`s
(`_fsdp_param_group.py:139-230`); each group is the unit of one
all-gather and one reduce-scatter.

**Lifecycle of a training step.**

1. **Pre-forward** (`_fsdp_state.py:275-307`): for each param group, call
   `unshard(async_op=True)` to launch the all-gather on the
   `all_gather_stream`, then `wait_for_unshard()` to sync.
2. **Forward**: computation runs against `_unsharded_param`.
3. **Post-forward** (`_fsdp_state.py:309-330`): call `reshard()`,
   freeing the unsharded buffer. Register the pre-backward autograd
   hook.
4. **Pre-backward** (autograd-driven): re-`unshard()` to materialize
   params for backward.
5. **Post-backward** (`_fsdp_param_group.py:570-720`): accumulate
   grads, reshard, then `foreach_reduce()` performs reduce-scatter (and
   optional all-reduce on the replica dim for HSDP).
6. **Outer optimizer.step()** runs against the *sharded* DTensor
   parameters — i.e., each rank only steps on its 1/world_size slice.

**Process groups.** FSDP2 always operates over a `DeviceMesh`. For 1D
mesh it does pure sharding; for 2D mesh it does HSDP (shard within a
replica group, all-reduce across replicas). The `shard_process_group`
and `replicate_process_group` are derived via `mesh.get_group(dim)`
(`_fsdp_common.py:75`).

**Crucial fact for this design:** FSDP2's collectives are scoped to its
own mesh. We can safely create a *separate* process group (over Gloo on
TCP) for cross-learner sync; it shares no state with the FSDP shard
group. This is exactly how we keep the async layer cleanly decoupled.

**Checkpointing.** `torch.distributed.checkpoint` (DCP) understands
DTensor state dicts produced by FSDP2 out of the box. We will reuse
DCP for per-learner checkpoint/recovery — no custom serialization.

### 1.3 Where DiLoCo fits

Decoupled DiLoCo is not implemented in the repository today (verified
via search — no `diloco`, no async outer-optimizer code that targets
FSDP2). The closest analogue is
`torch/distributed/optim/post_localSGD_optimizer.py`, which is
synchronous and DDP-only. Our work is greenfield.

---

## 2. Goals and Non-Goals

### Goals (v0.1)

- A working single-node prototype that runs **N learner processes + 1
  syncer process** on one machine, where each learner uses FSDP2 across
  its assigned GPUs.
- Correct token-weighted, RDA-based outer-step aggregation.
- Robust to **learner crashes, hangs, and stragglers** without
  deadlocking the syncer or other learners.
- Numerical sanity: with `K = M` and no failures, results approximate a
  synchronous DiLoCo baseline.
- Syncer scalable to **hundreds of learners** (the explicit user target).

### Non-goals (v0.1)

- Multi-node networking, RDMA, NCCL across learners (Gloo over TCP only).
- Production reliability of the syncer itself (single point of failure
  in v0.1; tracked in section 9).
- Full event-tape replay system (only a minimal event log is written).
- Optimal performance — correctness first, then a benchmark pass.

---

## 3. Architecture Overview

```
                       +-------------------+
                       |      Syncer       |   <-- single process
                       |  (CPU + 1 GPU*)   |
                       +---------+---------+
                                 |
              Gloo TCP store-based PG (one rank per process)
                                 |
        +------------+------------+------------+------------+
        |            |            |            |            |
   +----v----+  +----v----+  +----v----+  +----v----+  +----v----+
   |Learner 0|  |Learner 1|  |Learner 2|  | ...     |  |Learner N|
   |FSDP2 PG |  |FSDP2 PG |  |FSDP2 PG |  |         |  |         |
   |G0 G1    |  |G2 G3    |  |G4 G5    |  | ...     |  |...      |
   +---------+  +---------+  +---------+  +---------+  +---------+
```

- Each learner is a multi-GPU process running its own FSDP2 instance over
  a *learner-private* NCCL process group.
- A separate, single-rank-per-process **Gloo** process group called
  `LEARNER_SYNC_PG` connects every learner with the syncer. This PG only
  carries fragment deltas and control messages.
- *(\*) The syncer can run CPU-only; a small GPU helps when the outer
  optimizer (Nesterov on potentially large fragments) is compute-bound,
  but is optional.*

The syncer is the *only* peer every learner talks to over
`LEARNER_SYNC_PG`. Learners do not talk to each other.

---

## 4. File Layout

All new code lives under a clearly-experimental path so it cannot be
confused with stable APIs.

```
torch/distributed/_composable/experimental/decoupled_diloco/
  __init__.py
  config.py                 # DilocoConfig, FragmentConfig
  fragments.py              # Bin-packing fragment planner
  learner.py                # Learner main loop
  syncer.py                 # Syncer main loop + aggregation engine
  comm.py                   # Wire protocol, message types, send/recv
  rda.py                    # Radial-Directional Averaging math
  quorum.py                 # Quorum policy, grace window timing
  faults.py                 # Heartbeats, timeouts, learner lifecycle FSM
  event_log.py              # Minimal event log (proto event tape)
  registry.py               # Process registry / address resolution
  checkpoint.py             # DCP integration for learner + syncer
  launch.py                 # python -m torch.distributed._composable.
                            # experimental.decoupled_diloco.launch ...
  examples/
    train_nano_lm.py        # End-to-end small LM example
test/distributed/_composable/experimental/decoupled_diloco/
  test_fragments.py
  test_rda.py
  test_quorum.py
  test_comm.py
  test_faults.py
  test_e2e_single_node.py   # Multi-process integration test
```

The path `_composable/experimental/` follows existing PyTorch
conventions for prototype code (e.g. `_composable` already exists).
Nothing in `torch/distributed/fsdp/` is modified.

---

## 5. Component Designs

### 5.1 `config.py`

```python
@dataclass(frozen=True)
class FragmentConfig:
    sync_period_H: int          # outer sync interval, in inner steps
    stagger_offset_t: int       # first sync at step t (modulo H)
    overlap_tau: int            # sync deltas sent over tau steps
    param_names: tuple[str, ...]  # which parameters belong to this fragment

@dataclass(frozen=True)
class DilocoConfig:
    num_learners_M: int
    quorum_K: int               # K <= M; commit once K report
    max_grace_window_s: float   # hard cap; actual grace is min(slack, cap)
    outer_lr: float
    outer_momentum: float       # Nesterov coefficient
    use_rda: bool
    heartbeat_interval_s: float
    learner_timeout_s: float    # missed heartbeats -> learner declared dead
    fragments: tuple[FragmentConfig, ...]
    # Comms
    syncer_host: str
    syncer_port: int
    learner_sync_backend: str = "gloo"
    # Persistence
    checkpoint_dir: pathlib.Path
    event_log_dir: pathlib.Path
```

`DilocoConfig` is `frozen=True` so we can hash and log it; misconfig
invariants are validated in `__post_init__`.

### 5.2 `fragments.py` — fragment planning

Inputs: a model's named parameters and their numel; `P` (number of
fragments); base sync period `H` and `tau`.

Algorithm: classic greedy bin-packing by descending tensor numel —
assign each parameter to the currently lightest fragment. Then assign
`stagger_offset_t = floor(p * H / P)` for fragment p so syncs are
evenly phased.

Outputs: `tuple[FragmentConfig, ...]`.

Why this matters for FSDP2: fragments are *logical* partitions of
parameters; they do **not** need to align with FSDP2's
`FSDPParamGroup`s. The mapping is computed once at startup and stored
as `dict[fragment_id, list[(param_name, FSDPParam)]]`. At sync time the
learner iterates the fragment's params and gathers them.

### 5.3 `learner.py` — per-learner loop

```
init():
  init NCCL PG (learner-private, intra-learner ranks)
  init Gloo PG  (LEARNER_SYNC_PG: this learner's rank-0 + syncer)
  build model, fully_shard(model, mesh=intra_learner_mesh)
  inner_opt = AdamW(model.parameters())
  fragment_state = FragmentState(...)  # last-sent params, counters
  start heartbeat thread

main loop:
  while not done:
    batch = next(data_iter)
    loss = forward+backward(batch)
    inner_opt.step()
    update tokens_seen, steps_taken counters
    for p in fragments_due_this_step(step_idx):
      enqueue_fragment_delta(p)  # non-blocking
    drain_inbound_fragment_updates()  # apply syncer's broadcasts
```

**Fragment delta computation.** For a fragment `p` due at step `s`:

1. Acquire `_unsharded_param` view by calling `model.unshard(async_op=False)`
   *only for the subset of FSDPParamGroups whose parameters intersect
   the fragment.* (Optimization: most params won't be in this fragment
   at any given step; if the fragment is small we may need to walk
   FSDPParamGroup membership and unshard only what's needed. v0.1
   shortcut: `model.unshard()` the whole model briefly — correct, less
   efficient, fine for prototype.)
2. Compute `delta_{m,p} = theta_local - theta_last_synced` on each
   parameter in the fragment.
3. Flatten + concatenate fragment params into a single 1D buffer.
4. Send `FragmentDelta(learner_id, fragment_id, step, tokens, delta_bytes)`
   to syncer over `LEARNER_SYNC_PG` using `isend`.
5. Call `model.reshard()` to free unsharded memory.

Send is **non-blocking** (`isend`). The handle is parked in a per-fragment
pending-send queue and reaped on the next sync of that fragment.

**Receiving syncer broadcasts.** The learner keeps an `irecv` posted for
each fragment id. On completion: the buffer contains the *new global
parameters* for that fragment. The learner:

1. `model.unshard()` (subset),
2. copies the received tensor in-place into the unsharded params,
3. `model.reshard()` — FSDP2 re-shards from the updated unsharded copy.
4. Updates `theta_last_synced` to the received values.
5. Re-posts an `irecv` for the next round.

This is safe because FSDP2's `reshard()` re-derives the sharded
DTensor from the current unsharded tensor; we don't have to manipulate
DTensor placements ourselves. The intra-learner FSDP shard group is
*not* used for this — the new value is identical across intra-learner
ranks because only rank-0 of the learner talked to the syncer and then
the new value is broadcast over the intra-learner NCCL group before the
in-place copy.

**Counters.** `tokens_seen` is incremented per step using
`batch.num_tokens` (provided by the data loader). `steps_taken` is the
step counter at send time. These get carried as message metadata for
token-weighted averaging.

### 5.4 `syncer.py` — central syncer

#### 5.4.1 Top-level structure

The syncer is **single-process, asyncio-driven**, with a small pool of
worker threads for tensor math. Concurrency model:

- One asyncio event loop owns all comms (one task per
  `(learner, fragment)` posted recv, one task per outbound broadcast).
- A `concurrent.futures.ThreadPoolExecutor(max_workers=cpu_count)` runs
  CPU/GPU tensor ops (RDA, weighted sum, Nesterov step). These are
  released by GIL when calling into ATen.
- Aggregation state per fragment is owned by a single `FragmentAggregator`
  object protected by an `asyncio.Lock`.

We deliberately avoid a multi-process syncer for v0.1 because for
hundreds of learners the syncer is bound by network and tensor math,
not by Python orchestration. Profiling will guide future split.

#### 5.4.2 Why this is not a bottleneck at hundreds of learners

For each fragment sync at scale `M`:

- Inbound bandwidth: `M * |fragment|` bytes per sync window.
- Outbound bandwidth: `M * |fragment|` bytes (broadcast back).
- Compute: O(M * |fragment|) for weighted sum, O(|fragment|) for RDA
  recomposition and Nesterov step.

Mitigations baked in:

1. **Streaming aggregation.** As each `FragmentDelta` arrives, we
   *immediately* fold it into a running weighted sum:
   `accum += w_m * delta_m` (and a parallel `accum_norm += w_m * ||delta_m||`
   for RDA). We never hold all M deltas in memory simultaneously. Peak
   memory is O(|fragment|), not O(M * |fragment|).
2. **Per-fragment parallelism.** P fragments are aggregated
   independently; their `FragmentAggregator` locks are disjoint. With
   P ~ 8-16, multi-core utilization is automatic.
3. **Quorum-based early commit.** We do not wait for slow learners
   beyond `K + grace`, so wall-clock per-sync is bounded by the
   K-th-fastest learner, not the slowest.
4. **Pinned host buffers + async H2D.** Inbound bytes land in pinned
   memory; copy to a syncer-local GPU (if present) happens async on a
   CUDA stream. CPU-only fallback for hosts without a syncer GPU.
5. **Broadcast fan-out via send loop, not collective.** We use
   point-to-point `isend` to each learner rather than a Gloo collective
   `broadcast`, because (a) participation is dynamic — a recently-failed
   learner must be skipped without re-creating the PG, and (b) Gloo
   collectives on dynamic groups are awkward. Per-learner `isend`s are
   launched in parallel and we don't await any single send before
   starting the next.
6. **Compression-ready hook.** `comm.py` exposes a `Codec` interface
   (`encode_delta`, `decode_delta`). v0.1 uses identity (raw bytes);
   future work can plug fp16 or int8 quantization without touching the
   aggregation engine.

A rough mental budget: assume `|fragment| = 250 MB`, M = 200,
P = 8 fragments. Per sync per fragment: ingest 50 GB, egress 50 GB.
Over an `H = 30s` outer interval that's ~3.3 GB/s sustained both ways,
within a single 100 GbE NIC. We'll measure rather than promise, but
this is the regime we're designing for.

#### 5.4.3 `FragmentAggregator` — per-fragment state machine

```
states:
  IDLE -> COLLECTING -> COMMITTING -> BROADCASTING -> IDLE

on enter COLLECTING(round_r):
  reset running sum, weight sum, norm sum
  set quorum_timer = None
  expected_participants = {alive learners}

on receive FragmentDelta(learner_id=m, round=r, ...):
  if r != current_round: discard (stale or future)
  if learner_id in committed_set: discard (duplicate)
  w = tokens * (tokens / steps)
  accum_delta += w * delta
  accum_norm  += w * ||delta||
  weight_sum  += w
  direction_sum += w * (delta / ||delta||)     # for RDA
  committed_set.add(m)
  if |committed_set| == K and quorum_timer is None:
    quorum_timer = loop.call_later(grace_s, self._commit)

on timer fire (_commit):
  state = COMMITTING
  # RDA recomposition (5.5)
  outer_grad = recompose(accum_norm/weight_sum,
                         direction_sum/||direction_sum||)
  # or vanilla mean:
  # outer_grad = accum_delta / weight_sum
  apply Nesterov outer step to global_theta[fragment]
  log event(round, |committed_set|, missing=expected\committed_set)
  state = BROADCASTING

on enter BROADCASTING:
  for learner in alive_learners:
    schedule isend(global_theta[fragment])
  await all isends (with per-learner timeout, see faults)
  state = IDLE, round += 1, transition to COLLECTING
```

`grace_s` is computed by `quorum.py` from observed step time of
participating learners (running median) and the configured cap.

#### 5.4.4 Handling more deltas than quorum

After `K` deltas commit the round, late deltas from stragglers arrive
during `BROADCASTING` or after. Policy:

- If the late delta arrives during `BROADCASTING` for round `r`, we
  *log and drop it*. Folding it in after committing would invalidate
  the broadcast.
- If the learner returned after being marked dead, on its next message
  we send it a `Resync(global_theta, round=r)` so it catches up before
  it can participate in round `r+1`.

This makes the algorithm **at-most-once** per learner per round and
keeps the math well-defined.

### 5.5 `rda.py` — Radial-Directional Averaging

```python
def rda_aggregate(deltas: Iterator[Tensor], weights: Iterator[float]) -> Tensor:
    # Streaming form, never materializes all deltas.
    weight_sum = 0.0
    accum_norm = 0.0
    direction_sum = None
    for delta, w in zip(deltas, weights):
        n = delta.norm()
        weight_sum += w
        accum_norm += w * n
        unit = delta / n.clamp_min(1e-12)
        direction_sum = unit.mul_(w) if direction_sum is None \
                        else direction_sum.add_(unit, alpha=w)
    mean_norm = accum_norm / weight_sum
    mean_dir = direction_sum / direction_sum.norm().clamp_min(1e-12)
    return mean_dir.mul_(mean_norm)
```

Numerical guard: clamp norms before dividing; if a delta is exactly
zero (an unmoved learner), skip its direction contribution but still
fold its zero norm.

A vanilla weighted-mean path is available behind `use_rda=False` for
A/B testing.

### 5.6 `quorum.py` — quorum + grace window

Tracks per-learner step time EWMA on the syncer side (from message
timestamps). Per the paper:

```
xi_step ~= median EWMA across alive learners
xi_quorum = wall_clock_now - round_start
xi_sync_estimate = ema_sync_time
xi_slack = tau * xi_step - (xi_quorum + xi_sync_estimate)
grace_s = clamp(xi_slack, 0, max_grace_window_s)
```

`tau` is the configured overlap and `max_grace_window_s` is a safety
cap. If `xi_slack <= 0`, the syncer commits immediately on K.

### 5.7 `comm.py` — wire protocol

#### Process group

```
WORLD = [syncer, learner_0_rank0, learner_1_rank0, ..., learner_{M-1}_rank0]
```

The syncer is global rank 0. Each learner contributes exactly one
process to `LEARNER_SYNC_PG` (its intra-learner rank-0). Within a
learner, the rank-0 process forwards syncer broadcasts to its peers via
the intra-learner NCCL group using a plain `broadcast`.

#### Bootstrap

A `TCPStore` is started by the syncer at `syncer_host:syncer_port`.
Learners discover the syncer through this store and rendezvous to form
`LEARNER_SYNC_PG`. Learner identity (an integer in `[0, M)`) is taken
from the `LEARNER_ID` env var, set by `launch.py`.

#### Message types

All messages have a fixed-size header sent first, followed by a
variable-size tensor payload. Header is a packed struct (CPU tensor of
known dtype/length, sent via `dist.send`):

```
struct Header {
  uint32_t magic;          // 0xD11C0C0
  uint16_t version;        // protocol version
  uint16_t msg_type;       // enum below
  uint32_t learner_id;
  uint32_t fragment_id;    // or 0xFFFFFFFF for global messages
  uint64_t round;
  uint64_t tokens;
  uint64_t steps;
  uint64_t payload_numel;
  uint16_t payload_dtype;  // torch dtype enum
  uint8_t  flags;
  uint8_t  reserved;
}

enum msg_type {
  HELLO          = 1,  // learner -> syncer at bootstrap
  HEARTBEAT      = 2,  // learner -> syncer, periodic
  FRAGMENT_DELTA = 3,  // learner -> syncer
  FRAGMENT_BCAST = 4,  // syncer -> learner
  RESYNC         = 5,  // syncer -> learner (full fragment, after recovery)
  GOODBYE        = 6,  // learner -> syncer at clean shutdown
  KILL           = 7,  // syncer -> learner (graceful drain on hang detect)
}
```

Header validation: `magic` + `version` mismatch -> log + drop + alert.
This catches version-skew during rolling experiments.

#### Send/recv helpers

```python
async def send_msg(pg, dst, header: Header, payload: Tensor | None): ...
async def recv_msg(pg, src) -> tuple[Header, Tensor | None]: ...
```

Both wrap `dist.isend`/`dist.irecv` with `asyncio.wrap_future` and a
configurable timeout. Timeouts surface as `LearnerCommTimeout` for the
fault handler.

### 5.8 `faults.py` — fault tolerance

This is the section that must be airtight. We enumerate the failure
modes and the handling for each.

#### 5.8.1 Failure modes

| # | Failure | Detector | Response |
|---|---------|----------|----------|
| F1 | Learner process crashes | Heartbeat miss > `learner_timeout_s` | Mark dead, exclude from rounds, post `Resync` upon return |
| F2 | Learner hangs (deadlock/livelock) | Same as F1 (no heartbeats) | Send `KILL` over PG, abort PG calls, restart externally |
| F3 | Learner GPU OOM during forward/backward | Exception caught in learner loop | Call `model.reset_iter_state()`, request `Resync` from syncer, optionally reduce micro-batch |
| F4 | Network slow but alive (straggler) | Round commits without learner | Late delta dropped per 5.4.4; learner stays alive |
| F5 | Syncer crash | None (SPOF) | Tracked in 9; v0.1 logs and exits all learners |
| F6 | Corrupted message (bad header) | Magic / version check | Drop, log, count; if rate exceeds threshold, treat as dead |
| F7 | NCCL collective hang inside a learner | NCCL watchdog timeout | Learner aborts and self-terminates; F1 applies |
| F8 | Disk full / checkpoint write fail | Caught exception in checkpoint.py | Log, continue training, alert; do not crash the learner |
| F9 | Clock skew between hosts | N/A (we use monotonic clocks only) | All timing uses `time.monotonic`; wall-clock only for logs |

#### 5.8.2 Heartbeat protocol

- Each learner spawns a dedicated heartbeat thread that sends
  `HEARTBEAT` every `heartbeat_interval_s` (default 2s) carrying its
  current `(round, tokens, steps)`.
- Syncer keeps `last_heartbeat_monotonic[learner_id]`. A
  `learner_lifecycle_task` runs every `heartbeat_interval_s / 2`,
  checking `now - last >= learner_timeout_s` (default 30s) — if so, the
  learner transitions ALIVE -> SUSPECT, after one more interval ->
  DEAD.
- SUSPECT learners are still counted toward quorum *but* the syncer
  does not extend grace for them. DEAD learners are removed from
  `expected_participants`.

#### 5.8.3 Learner-side error handling

Every learner step is wrapped in:

```python
try:
    do_inner_step()
except torch.cuda.OutOfMemoryError:
    model.reset_iter_state()        # cleans FSDP iteration state
    torch.cuda.empty_cache()
    request_resync_all_fragments()
    # fall through; next step retries
except (LearnerCommTimeout, RuntimeError) as e:
    if is_nccl_error(e):
        # Intra-learner collective failed: this learner must die.
        log_fatal(...)
        sys.exit(13)               # specific exit code consumed by launch.py
    else:
        raise
```

`model.reset_iter_state()` is the FSDP2-provided API to recover after
a mid-iteration exception (`_fully_shard.py:375-401`); we must call it
or subsequent forwards will assert.

#### 5.8.4 Syncer-side timeout handling

Every cross-PG op is wrapped in a coroutine with `asyncio.wait_for`
using a per-call deadline computed from the protocol stage:

- `recv` of `FragmentDelta`: bounded by round grace deadline; on timeout
  the round commits with whatever arrived (>= K, else aborts the round
  — see below).
- `isend` of `FragmentBcast`: bounded by `2 * xi_step`; on timeout the
  target is marked SUSPECT.
- All such timeouts route through `faults.handle(learner_id, kind)` so
  policy is centralized.

#### 5.8.5 Quorum-not-reached path

If by `round_deadline` we have fewer than K deltas:

- Default policy: **skip the round** for this fragment. The fragment's
  global parameters do not change. Each learner's `theta_last_synced`
  for this fragment is left untouched; the next round will
  naturally aggregate larger deltas.
- Configurable alternative: lower `K` adaptively if too many rounds
  are skipped in a row. Disabled by default in v0.1 because it
  complicates convergence analysis.

#### 5.8.6 Resync (catch-up) path

When a returning learner sends `HELLO` after being marked DEAD:

1. Syncer holds outbound rounds for that learner.
2. Syncer sends `RESYNC` for each fragment containing the current
   `global_theta[p]` plus the canonical `round_id` it should now
   adopt as `theta_last_synced`.
3. Learner overwrites its local fragment params (using
   `unshard -> in-place copy -> reshard` as in 5.3).
4. Learner is marked ALIVE; next round it participates normally.

#### 5.8.7 Invariants

These hold at all times and are checked by assertions / tests:

- I1: For each fragment `p` and round `r`, the syncer's
  `committed_set[p, r]` contains each `learner_id` at most once.
- I2: A learner never advances its local `theta_last_synced[p]` to a
  round it did not see a `FRAGMENT_BCAST` (or `RESYNC`) for.
- I3: The syncer never broadcasts round `r+1` for fragment `p` before
  it has committed round `r` for `p`. (Per-fragment serialization;
  fragments are independent.)
- I4: After `model.reset_iter_state()`, no FSDP2 unsharded buffer
  references a torn intermediate.
- I5: The `LEARNER_SYNC_PG` is **never** used inside a learner's
  inner training step — only by the dedicated comm thread / asyncio
  loop. This avoids accidental interaction with NCCL's per-thread
  state.

### 5.9 `event_log.py`

Minimal append-only JSONL log per process. Records:

- Syncer: `round_commit{frag, round, K_observed, participants, weights,
  grace_used, sync_time}`, `learner_state_change`, `corrupt_msg`.
- Learner: `inner_step{step, loss, tokens}`, `fragment_sent`,
  `fragment_received`, `oom`, `resync`.

Sufficient for postmortem reproduction of quorum decisions; not yet a
full event tape (no vector clocks). Hook point for extending to E.1
later.

### 5.10 `checkpoint.py`

- **Per-learner checkpoint:** standard DCP save of `(model.state_dict(),
  inner_opt.state_dict(), data_iter_state, fragment_state)`.
  `state_dict()` over FSDP2 produces a DTensor-aware sharded state
  dict; DCP handles that natively.
- **Syncer checkpoint:** plain `torch.save` of
  `(global_theta[fragment], outer_opt_state, round_counters,
  alive_set)` to a single file on local disk. Atomic via rename.
- **Recovery from crash (v0.1):** if a learner process is restarted by
  `launch.py`, it loads the latest local DCP checkpoint and sends
  `HELLO` to the syncer; syncer Resyncs the fragments. If syncer dies,
  the whole job dies (see section 9).

### 5.11 `launch.py`

Drop-in launcher that:

1. Allocates GPUs from `CUDA_VISIBLE_DEVICES` into `M` learner groups
   of `gpus_per_learner` GPUs each.
2. Spawns the syncer process with its own affinity.
3. Spawns `M` learners via `torch.multiprocessing.spawn`, each with
   `LEARNER_ID`, `GPUS_FOR_LEARNER`, and the shared rendezvous URL.
4. Reaps children; on exit code 13 (learner self-exit) it can optionally
   restart the learner. Crash of syncer kills all learners.

---

## 6. End-to-end flow (one outer round, one fragment)

1. **Step 0.** Syncer starts, opens TCPStore, builds `LEARNER_SYNC_PG`
   once all M learners check in (or `T_bootstrap` elapses).
2. **Steps 1..H_p.** Each learner runs inner steps. At
   `step % H_p == t_p`, learner `m` computes
   `delta_{m,p} = theta_m - theta_m_last_synced` and `isend`s it.
3. **Quorum reached.** As deltas arrive, the syncer folds each into a
   running weighted sum / RDA accumulators. Once `K` deltas have
   arrived, it starts a grace timer of `grace_s`.
4. **Commit.** On timer fire (or all alive learners reported), syncer
   computes `outer_grad`, applies Nesterov step:
   `v = mu*v + outer_grad; theta_global -= lr * (mu*v + outer_grad)`.
5. **Broadcast.** Syncer parallel-`isend`s the new
   `theta_global[fragment]` to every alive learner.
6. **Adopt.** Each learner receives, momentarily unshards, copies in
   place over fragment params, reshards, updates
   `theta_last_synced[fragment]`. Inner training continues with the
   updated parameters.

---

## 7. Testing Strategy

### 7.1 Unit tests (single-process)

- `test_fragments.py` — packing balance, deterministic across seeds,
  stagger correctness.
- `test_rda.py` — for unit-norm deltas RDA reduces to mean direction
  with scaled norm; numerical stability under zero deltas; agreement
  with weighted-mean when all directions colinear.
- `test_quorum.py` — slack computation, grace timer firing under
  various injected step-time distributions.

### 7.2 Comm tests (2 processes)

- `test_comm.py` — header round-trip, version-skew rejection, payload
  dtype preservation, timeout semantics.

### 7.3 Fault tests (multi-process, fast)

- `test_faults.py` —
  - F1: kill learner 1, verify syncer commits with M-1 learners, then
    restart and verify Resync.
  - F4: inject `time.sleep` into one learner's send path; verify the
    round still commits at K and the late delta is dropped.
  - F6: send a bad-magic header; verify the receiver drops and logs.
  - F3: force a CUDA OOM on a learner; verify
    `model.reset_iter_state()` puts the learner back in a usable state.

### 7.4 Integration test (single-node, multi-GPU)

- `test_e2e_single_node.py` — `M=4, gpus_per_learner=1`, 100 inner
  steps with `H=10, tau=2, P=2 fragments`, tiny transformer. Asserts:
  - Training converges (loss decreases by X%).
  - With `K=M` and no failures, final params are within tolerance of
    a synchronous DiLoCo baseline computed offline.
  - With `K=3` and one learner killed at step 50, training continues
    and the killed learner can be brought back via Resync.

Built on `MultiProcessTestCase` from
`torch.testing._internal.common_distributed`, using `gloo` so it runs
in CI without GPUs (a CUDA-required variant runs in nightly).

### 7.5 Numerical parity test

A synchronous reference (`K=M`, `grace=0`, no failures, `H` small)
should match a hand-written DiLoCo loop to ~1e-5 in float32.

---

## 8. Performance and Scaling Notes (informational)

- The hot path on the syncer is `accum.add_(delta, alpha=w)` per
  fragment per learner. On CPU this is bandwidth-bound; on a single
  syncer-side GPU we can keep up with hundreds of inbound streams as
  long as each is decoded and copied async via pinned host buffers.
- We will instrument syncer-side per-stage time (recv, decode, fold,
  Nesterov, broadcast) and emit it to the event log. The first
  performance milestone is "can sustain M=100, fragment=100MB, H=30s
  outer interval on a single host with one syncer GPU."
- The intra-learner FSDP2 forward/backward is unaffected by the async
  layer: its collectives run on a separate NCCL PG and its streams are
  unchanged. We will verify with a profile that no syncer comm overlaps
  with an NCCL collective in a way that hurts intra-learner kernels
  (Gloo/CPU and NCCL/CUDA naturally don't share streams, but worth a
  check).

---

## 9. Known Limitations and Future Work

1. **Single-syncer SPOF.** v0.1 has one syncer process. If it dies the
   job dies. v0.2 should add a hot-standby syncer using log shipping of
   `global_theta` + round counters; failover requires re-rendezvous of
   `LEARNER_SYNC_PG`.
2. **Single-node only.** Once stable, port to multi-node by replacing
   the host-local TCPStore rendezvous with a distributed one and
   relaxing the launcher.
3. **No quantization / compression of fragment deltas.** Codec hook
   present in `comm.py`; fp16 / int8 / top-k sparsification are
   straightforward follow-ups.
4. **Per-parameter sync within a fragment is "unshard the world".**
   The v0.1 shortcut of unsharding the whole model briefly per fragment
   send is correct but wasteful. v0.2 should unshard only the
   `FSDPParamGroup`s that intersect the fragment.
5. **Event tape (paper Appendix E.1) is not implemented.** Only a
   minimal JSONL log is written. Full deterministic replay is a
   separate workstream.
6. **No HSDP within a learner yet.** Each learner uses pure FSDP2.
   Supporting HSDP-inside-a-learner-inside-DiLoCo is a 2D-mesh problem
   that's clean to add later.

---

## 10. Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| Gloo bandwidth insufficient at hundreds of learners | Measure early on the M=8/16/32 step; if a problem, add a UCX or NCCL-CPU backend behind the `Codec` boundary; the protocol does not change. |
| Async + FSDP2 stream interactions cause races | Strict invariant I5: never call FSDP2 ops from the comm thread. All fragment param touches happen on the main training thread between inner steps. |
| Quorum oscillation under bursty stragglers | Use EWMA (not instantaneous) step-time estimate for slack; cap grace; add a hysteresis on SUSPECT->DEAD transitions. |
| Numerical drift between learners over long horizons | Periodic full-model resync (configurable, e.g., every 1000 outer steps) sends the syncer's full `theta_global` to every learner. |
| FSDP2 internal state inconsistent after exception | Mandatory `model.reset_iter_state()` in every exception path; covered by F3 test. |

---

## 11. Open Questions for the User

1. **Tokens-per-step accounting.** The token-weight formula
   `tokens * (tokens / steps)` assumes the data loader knows how many
   tokens are in each batch. We will require the example data loader
   to expose `batch.num_tokens`. Is that acceptable, or do we want a
   fallback counting hook?
2. **Learner GPU layout.** The default plan is `gpus_per_learner` from
   the launcher arg, equally splitting visible GPUs across M learners.
   Is that the configuration you want for the example, or should
   `gpus_per_learner = 1` be the only supported v0.1 configuration?
3. **Outer optimizer.** The paper uses Nesterov SGD. We'll keep that
   as the default but expose `outer_optimizer_factory` so we can swap
   in others for experiments. Confirm Nesterov is the right default.
4. **Restart policy.** Should `launch.py` auto-restart crashed
   learners, or should we require operator intervention? Default plan:
   auto-restart up to `max_restarts_per_learner` (e.g. 3), then give
   up on that learner for the remainder of the run.

---

## 12. Milestones

- **M1: Skeleton + comm.** `comm.py`, `launch.py`, hello/heartbeat,
  no training yet. Two-process test green.
- **M2: Inner-only.** Each learner does FSDP2 training, ignores
  fragment messages; syncer is a no-op. Validates the FSDP2 wrapping
  works under our launcher.
- **M3: Sync round, K=M, no faults.** Token-weighted mean (no RDA),
  one fragment, fixed period. End-to-end loss decreases on toy LM.
- **M4: P > 1, staggered, RDA.** All fragmentation logic, RDA path,
  grace-window quorum. Numerical-parity test green.
- **M5: Fault paths.** Heartbeats, dead-detect, Resync, OOM recovery.
  Fault tests green.
- **M6: Cleanup + benchmark.** Profile syncer at M up to 32 on one
  host (simulated; real GPUs may be fewer), document throughput
  numbers, write README.
