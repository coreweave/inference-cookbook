# Recipe: miles RL with rollouts on a CoreWeave hot-load deployment

Train with [miles](https://github.com/radixark/miles) and serve rollouts from a CoreWeave
Dedicated Inference deployment. The deployment receives every weight update by checkpoint
hot-load. The trainer owns no inference engines:

1. miles writes a versioned weight directory after each sync.
2. The `cwtrain` post-write hook uploads it and triggers a hot-load.
3. The deployment swaps the weights in place on all replicas.
4. The next rollout batch samples the new weights through the deployment's OpenAI-compatible
   endpoint.

![One training step: the trainer writes weight_vNNNNNN, the cwtrain hook uploads it to Object Storage, creates a hot-load and polls until every replica is READY; the next rollout batch samples fresh weights from the OpenAI-compatible endpoint.](../../../docs/hotload-flow.drawio.svg)

The same loop with slime is in [`../slime/`](../slime/README.md).

## Running it

Each example runs this recipe end to end on Kubernetes, with what you need, the steps and the
cleanup:

- [`miles-grpo-qwen3-4b`](../../examples/miles-grpo-qwen3-4b/README.md): GRPO on Qwen3-4B with the
  DAPO-Math-17k prompts.

An example's `run.env` holds the settings that this README names. This recipe's `k8s/` directory
holds the trainer Job (`trainer-job.yaml`), the script that the Job runs (`run-trainer.sh`), and
`make-kit.sh`, which bundles the cwtrain wheel and the recipe's scripts into the kit ConfigMap.

## Configure the hook

Set these in the trainer workers' environment (rank 0 does the publishing):

```bash
export CWTRAIN_HOTLOAD_DEPLOYMENT_ID=<deployment uuid>
export CWTRAIN_HOTLOAD_RUN_ID=qwen3-4b-grpo-$(date -u +%Y%m%dT%H%M%SZ)   # unique per run
export CWTRAIN_HOTLOAD_FULL_EVERY=20                                    # the default; at most 64
export COREWEAVE_API_TOKEN=...
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...                   # AI Object Storage
export AWS_REGION=<bucket zone>                                         # e.g. US-EAST-04A
```

Optional settings:

- `CWTRAIN_HOTLOAD_WAIT=0`: do not block until the hot-load completes.
- `CWTRAIN_HOTLOAD_TIMEOUT`: seconds one hot-load may take (default 1800).
- `CWTRAIN_HOTLOAD_VERIFY=1`: re-check every replica after each hot-load.

The hook's module docstring lists all its settings (`cwtrain/integrations/slime.py`; miles uses
slime's hook contract). In the Kubernetes run, `run.env` sets these and the prompt-cache policy
(`HOTLOAD_WAIT`, `HOTLOAD_TIMEOUT`, `HOTLOAD_VERIFY`, `HOTLOAD_PROMPT_CACHE_POLICY`).

With `train.py` (the default), the loop is synchronous: each rollout round samples the weights
that the hook just hot-loaded. So, unless you set it, the launcher sets
`CWTRAIN_HOTLOAD_PROMPT_CACHE_POLICY=reset_all`. This asks the platform to drop the KV cache
computed under the previous weights, instead of reusing cached prompt prefixes after the swap.
`train_async.py` generates one step ahead and keeps the platform default, `preserve`.

Either way, each rollout's requests carry a cache salt of the run, the rollout and a token drawn
once per process (`nvext.cache_salt`). A run resumed from a checkpoint repeats rollout numbers
under the same run ID, and the token keeps it from reusing the earlier process's salts. So a
prompt cached under earlier weights never serves a later rollout, even with `preserve`, as long
as the hook waits for every replica (`HOTLOAD_WAIT=1`, the default). With
`HOTLOAD_WAIT=0`, the rollout function logs a warning: a replica that has not switched yet would
cache old KV under the new salt.

Snapshot identities are `<RUN_ID>-vNNNNNN`. The platform keys weight versions by identity, so
never reuse a run ID for different weights.

## miles flags

miles uses slime's post-write hook contract, with different names for the disk-delta flags. miles
also runs the weight sync when it owns no engines. So this topology has **no SGLang engines at
all**:

- The deployment is the rollout engine.
- The disk-delta publisher runs on the trainer.
- The hook hot-loads each version.

miles never pauses, reloads or resumes an engine. The hot-load API runs the swap on all replicas.

```bash
python train.py ... \
  --rollout-num-gpus 0 \
  --rollout-function-path coreweave_rollout.CoreWeaveRolloutFn \
  --update-weight-transfer-mode disk-delta \
  --update-weight-disk-dir /work/deltas \
  --update-weight-local-checkpoint-dir /work/local-ckpt \
  --update-weight-delta-encoding xor \
  --update-weight-delta-checksum adler32 \
  --custom-update-weight-post-write-path cwtrain.integrations.slime.hook
```

Delta mode publishes zstd XOR deltas with Adler-32 checksums. This is the only delta format the
hot-load API accepts. The hook rejects any other encoding or checksum before it uploads.
`disk-delta` does not work with `--colocate`.

[`coreweave_rollout.py`](coreweave_rollout.py) is the rollout function. It is a thin miles adapter
over `cwtrain.integrations.rollout`:

- It sends one `/v1/completions` request per GRPO group (`n` choices) to the deployment, through
  the deployment's gateway.
- The prompt goes out as the token ids that the trainer scores.
- Responses come back as the exact sampled token ids. Only when the endpoint does not report them
  does it re-tokenize the text.
- Rewards come from miles' own `--rm-type`.
- With routed experts, which takes one request per choice, each request gets its own random seed.
  Replicas that start together then can't sample a group's choices alike.
  `CWTRAIN_ROLLOUT_SEEDS=0` turns this off. A request with `n` choices runs them all on one
  engine and goes unseeded.
- When the endpoint's sampled-token log-probs align with the response tokens, including the token
  that ended the response, it attaches them as `rollout_log_probs`. With `--use-tis`, a group where
  they do not align is sampled again, up to twice, before the rollout fails. Without it, they stay
  unset, and the trainer recomputes log-probs either way.
- The function replaces miles' whole rollout loop, so the loop's own steps would go unused:
  - a per-sample generate function (`--custom-generate-function-path`, miles' hook for multi-turn
    and agent loops);
  - dynamic sampling (`--dynamic-sampling-filter-path`, `--over-sampling-batch-size`);
  - the `--rollout-sample-filter-path` and `--rollout-all-samples-process-path` hooks.

  `run_hotload.py` refuses these in `--extra-args` before it downloads anything. Set another way,
  such as in a `--custom-config-path` file, they stop miles at startup. It also refuses
  `--use-session-server`, because miles' session server needs SGLang engines. For multi-turn
  rollouts, use the [NeMo-RL recipe](../nemo-rl/README.md) with NeMo Gym, as the
  [web-search-agent case study](../../case-studies/web-search-agent/README.md) does.
- It does not evaluate. With `--eval-interval` set and no `--eval-function-path` of your own, the
  run stops at its first evaluation.

Configure it with `CWTRAIN_ROLLOUT_BASE_URL`, `CWTRAIN_ROLLOUT_MODEL` and, optionally,
`CWTRAIN_ROLLOUT_API_KEY_FILE`. The hook blocks until every replica serves the new version, so the
next rollout is on-policy without an engine handshake.

## Truncated importance sampling

The deployment and the trainer compute slightly different log-probs for the same tokens, so even
fresh rollouts are a little off-policy. The recipe passes `--use-tis` in both loops: miles weights
each token's loss by the trainer's probability over the deployment's, capped at 2 (`--tis-clip`).
On a Mixture-of-Experts model, combine it with routing replay (next section), which removes most of
the gap first. The [routing replay case study](../../case-studies/rollout-routing-replay/README.md)
measures the gap with and without replay.

- `USE_TIS=0` in `run.env` (the launcher's `--tis 0`) turns it off.
  A `run.env` written before this setting needs a `USE_TIS` line, because `render.sh` refuses a
  manifest that uses a variable the file doesn't set. `USE_TIS=1`, or an empty `USE_TIS=`,
  keeps TIS on.
- TIS reads `rollout_log_probs` from every sample. A group whose log-probs do not line up with
  its tokens is sampled again, up to twice, before the rollout fails. With the sampled token ids
  from the deployment, they always line up.
- Sample at temperature 1, the recipe's `--rollout-temperature`. The deployment reports log-probs
  before temperature and miles scores after it, so the rollout function refuses TIS at any other
  temperature.
- miles logs the weights as `tis`, the clipped share as `tis_clipfrac`, and the mean gap between
  the two log-probs as `train_rollout_logprob_abs_diff`.

## Routing replay for MoE models

On a Mixture-of-Experts model, the trainer's router can pick other experts for a token than the
deployment did. With `--use-rollout-routing-replay`, miles runs its MoE layers on the experts that
the deployment used, so it trains the forward pass that sampled the rollout. The rollout function
supplies them:

- Start the deployment with the `enable-return-routed-experts` engine option.
- Pass `--use-rollout-routing-replay` to miles. The rollout function then asks for each sequence's
  routes and stores them as `rollout_routed_experts`. The flag is the only switch: without it the
  rollout asks for no routes, and a `CWTRAIN_ROLLOUT_ROUTED_EXPERTS` that disagrees is ignored with
  a warning.
- A response carries one sequence's routes, so each group of `n` becomes `n` requests of one
  choice.
- A response without routes, or whose routes do not line up with its tokens or have another layer
  count or top-k than `--num-layers` and `--moe-router-topk`, fails the rollout. miles refuses to
  train a batch without routes in any case.

## Hooking into miles' per-model scripts

miles ships one launch script per model under `scripts/` (`run_qwen3_4b.py`,
`run_qwen3_30b_a3b.py`, ...). Each is a small typer CLI. It composes argument groups (checkpoint,
rollout, optimizer, GRPO, performance, parallelism) and passes them to
`miles.utils.external_utils.command_utils`. That module's `convert_checkpoint` and `execute_train`
do the Megatron conversion, start Ray and submit `train.py`. The architecture flags come from
`scripts/models/<type>.py`.

The scripts take `--extra-args`. But they own SGLang engines, so they also hardcode `--colocate`
and the `--sglang-*` flags, and `--extra-args` cannot remove a `store_true` flag. So the recipe
does not wrap a stock script. [`run_hotload.py`](run_hotload.py) is a script in the same style. It
uses the same helpers and model definitions, and replaces only the engine-side group:

| Stock `scripts/run_<model>.py` | `run_hotload.py` |
| --- | --- |
| `--colocate`, `--sglang-*`, `--rollout-num-gpus-per-engine` | `--rollout-num-gpus 0 --rollout-function-path coreweave_rollout.CoreWeaveRolloutFn` |
| NCCL weight sync into its own engines | `--update-weight-transfer-mode disk-delta ... --custom-update-weight-post-write-path cwtrain.integrations.slime.hook` |
| model, data, conversion via `command_utils` | same calls |
| `U.execute_train(train_args, ...)` | same call, plus the `CWTRAIN_*` / `COREWEAVE_*` / `AWS_*` / `CW_S3_*` environment forwarded to the Ray workers |

Any model with a `scripts/models/<type>.py` works by name (`--model-name Qwen3-8B --tp 2`).
`--extra-args` appends any other flags. To edit a stock script instead, change three things:

1. Remove `--colocate` and the `sglang_args` group.
2. Add the CoreWeave group above.
3. Forward the environment through `execute_train`'s `extra_env_vars`.

## Versions

| Component | Version |
| --- | --- |
| miles | [`v0.2.1`](https://github.com/radixark/miles/releases/tag/v0.2.1): the trainer image `radixark/miles:v0.2.1` (amd64 and arm64), pinned by digest in the example's `run.env.example`. `run-trainer.sh` runs the miles checkout inside that image. |

Releases after v0.1.1 keep the launcher helpers that `run_hotload.py` calls (`convert_checkpoint`,
`execute_train`, `hf_download_dataset`, `exec_command_cpu`) in `command_utils.legacy`, not in
`command_utils`. The script takes them from either module. When neither has them, it stops before
any download and names the pinned image. Accepting the flags alone does not qualify a newer runtime.

Miles 0.2.1 needs the included patches (skipping local router initialization when
`--rollout-num-gpus 0` and no local evaluation GPUs are requested, reporting failed tracking runs,
validating a fresh DI chain on native resume, flushing trainer worker tracking on dispose, and
casting GLM-5.3-Flash FP32 training projections to the serving checkpoint's dtype). The Kubernetes
launcher applies them automatically. For a direct launch, run
`python3 apply_patches.py --miles-dir /root/miles` first. Patch conflicts stop startup.

### Native checkpoint restart

Restore the complete native checkpoint, including its `rollout/` state, and pass
`--load /path/to/checkpoint` through `EXTRA_TRAIN_ARGS`. Keep the original HF base.
Use a new `CWTRAIN_HOTLOAD_RUN_ID`, `WAIT=1`, `VERIFY=1`, `MIRROR=1`, and
`PROMPT_CACHE_POLICY=reset_all` (all with the `CWTRAIN_HOTLOAD_` prefix).

Miles 0.2.1 allows native disk-delta resume for SGLang engines via `stream_id`, whereas
CoreWeave DI keys snapshots by `CWTRAIN_HOTLOAD_RUN_ID`. The resume patch validates this
recipe's fresh-chain requirements whenever resuming with the CoreWeave hook, rejecting
identities already present in DI history or object storage. Miles publishes a new
base and then a checksum-verified delta containing the restored trainer weights
before the next rollout; native optimizer, scheduler, RNG, and data progress remain
in the training checkpoint. If extending the run, pass
`--use-checkpoint-opt-param-scheduler` to retain the saved scheduler configuration.

### Miles 0.2 qualification

Validated on `v0.2.0` on 2026-11-14 with Qwen3-4B, two B200 trainer GPUs, and a separate one-H100
DI replica running `dynamo-vllm 0.32.0+crwv.5`: two optimizer updates, then restoration
on another node and two further updates. Native Adam, scheduler, RNG, and rollout
cursor state were saved and restored; scheduler samples and the data cursor advanced
from 16 to 32. Full and incremental hot-loads completed with replica identity checks.
Worker W&B flushes completed before teardown; a failure probe produced a failed run.
[Initial run](https://forge.coreweave.com/wandb/wandb/sig-rl/runs/6e9tqfx1),
[recovery](https://forge.coreweave.com/wandb/wandb/sig-rl/runs/080bmtef).

This short systems test used 256-token responses and entropy regularization; math
rewards were zero. It establishes integration and restart behavior, not learning
quality, automatic spot recovery, or browser-agent performance.

The default is [v0.2.1](https://github.com/radixark/miles/releases/tag/v0.2.1),
commit `cacb3cc0c2837ad42cfec4e327e8d39a51050b24`. Upstream `v0.2.1` includes canonical
GLM-5.3-Flash HF export names, rollout executor tracking flush on dispose, bounded worker
shutdown logging, and KDA TP gradient synchronization. The example pins the release image by
digest. Validate it in a separate run with `CONVERSION_DIR=/work/converted/miles-v0.2.1`
(direct launcher: `--conversion-dir`). The HF source stays in `--model-dir`; conversion output
and `--ref-load` use the new directory. The converter requires conversion stamp 6 (unchanged
from `v0.2.0`); never relabel or overwrite a running release's cache.

The custom rollout emits `rollout/raw_reward` for its scored batch. Miles 0.2 logs
retained training rewards as `rollout/raw_reward_filtered`; this recipe does no dynamic filtering.
CPU adapter tests do not establish trainer/rollout logprob agreement or useful learning.

GLM-5.3-Flash additionally needs the serving-dtype projection export patch (canonical HF
export names and KDA TP gradient synchronization are upstream in `v0.2.1`) and a separately
tested multi-turn adapter. The existing single-turn example is not a browser-agent qualification.

## Synchronous or one-step-ahead: `train.py` vs `train_async.py`

`--train-script train_async.py` (the recipe's `TRAIN_SCRIPT`) selects miles' asynchronous loop:

1. It generates rollout `i+1` while step `i` trains.
2. Before the weight update, it drains the in-flight generation, so no request spans two weight
   versions.
3. It calls the same `update_weights` path, so the hook hot-loads as in the synchronous loop.

The data is different: the policy that sampled each rollout is one update behind the policy being
trained. `--async-correction` picks the denominator of the PPO ratio:

| Value | Flag | Notes |
| --- | --- | --- |
| `keep_old_actor` (default) | `--keep-old-actor` | Recomputes it with the weights that generated the rollout. Costs one extra copy of the actor weights on the trainer. TIS then corrects only for the gap between the deployment's and the trainer's numerics. |
| `none` | | Recomputes it with the current weights. TIS then corrects for the stale step too. With `USE_TIS=0`, this is plain GRPO on one-step-stale samples. |

`ASYNC_CORRECTION=tis` from earlier versions of this recipe is now `USE_TIS=1` (the default) with
`ASYNC_CORRECTION=none`. The launcher refuses `tis` with that hint.

On a hot-load deployment, the gain is that generation overlaps the training step. The hot-load
itself still runs between steps. slime's upstream tree does not ship a `train_async.py`. Its
asynchronous mode is the fully-async rollout worker, which this cookbook does not cover.

## Concurrency

Two settings decide how many sequences are sampled at once:

- **The deployment's `autoscaling.concurrency`**, a per-replica limit. The platform passes it to
  vLLM as `--max-num-seqs`. So a replica decodes at most that many sequences at once, and later
  requests wait in a queue. vLLM never schedules more than its KV cache holds, so a higher value
  only moves the wait into the engine.
- **`ROLLOUT_CONCURRENCY`** in `run.env`: the number of GRPO group requests that the trainer keeps
  in flight. The Job passes it as `CWTRAIN_ROLLOUT_CONCURRENCY`. Each request asks for
  `--n-samples-per-prompt` completions. So the trainer has up to `ROLLOUT_CONCURRENCY` times that
  many sequences in flight.

When the trainer sends more sequences than replicas × `autoscaling.concurrency`, the extra
sequences wait for a free slot.

## Watching in W&B

W&B is off by default. To log a run, set `WANDB_PROJECT` in the example's `run.env`, and
`WANDB_ENTITY` when the project is not under your key's default entity. The Job reads the key from
the Secret that `WANDB_API_KEY_SECRET` names (default `wandb-api-key`), under `api_key`:

```bash
kubectl -n "$NAMESPACE" create secret generic "$WANDB_API_KEY_SECRET" --from-file=api_key=<(printf %s "$WANDB_API_KEY")
```

The pod starts without that Secret, but with `WANDB_PROJECT` set and no key, the launcher stops
before it stages anything. The launcher passes `--use-wandb`, `--wandb-project`, `--wandb-team`
and `--wandb-group "$RUN_ID"` with `--disable-wandb-random-suffix`, so the run's name is the prefix
of its snapshot identities. It refuses `--wandb-key` in `EXTRA_TRAIN_ARGS`: miles would put the
key on the Ray job's command line and in the run's config.

miles drops the metrics that the hot-load hook returns, so the hook logs them into miles's
run itself, as `hotload/*`. They share the `rollout/step` axis with miles's rollout metrics:
step `v` is weight version `v`. `train.py` samples version `v` in rollout `v`; `train_async.py` samples it one rollout later. The rollout function adds `coreweave/*` on the same
axis. W&B keeps the axis bindings of the run's driver only, so with `WANDB_PROJECT` set the launcher
starts the train script through [`coreweave_train.py`](coreweave_train.py). It binds `hotload/*`,
`coreweave/*` and `timeline/*` to `rollout/step` once miles opens the run.

| Question | Panels |
| --- | --- |
| Is the policy learning? | `rollout/raw_reward`, `train/loss`, `train/grad_norm` |
| Where does each step's time go? | The `timeline/*` spans of each phase; `perf/train_wait_time`, `perf/train_time`, `perf/update_weights_time` |
| Do the responses fit the token budget? | `rollout/response_len/mean`, `rollout/truncated_ratio` |
| How far apart are the deployment's and the trainer's log-probs? | `train/train_rollout_logprob_abs_diff`, `train/tis_clipfrac` |
| Is the deployment the bottleneck? | `coreweave/generation_seconds`, `coreweave/response_tokens_per_second`, `coreweave/request_seconds_p95`, `coreweave/request_retries` |
| How long does each hot-load take? | `hotload/upload_seconds`, `hotload/hot_load_seconds`, `hotload/replica_seconds_first`, `hotload/replica_seconds_rest_max`; `perf/update_weights_time` is the whole weight update, hot-load included |
| What does a delta cost? | `hotload/incremental` (1 for a delta, 0 for a full snapshot), `hotload/bytes_changed`, `hotload/snapshot_bytes` |
| Does the prompt cache outlive a hot-load? | `rollout/prefix_cache_hit_rate` |

`hotload/replica_seconds_first` is the replica that installs the snapshot from object storage, and
`hotload/replica_seconds_rest_max` the slowest of the others, which copy it from a peer. They
appear when the platform reports the replicas' timestamps. `coreweave/request_seconds_*` time each
request from sending it to the whole response, including its wait in the deployment's queue (see
[Concurrency](#concurrency)).

Each step also records when its phases ran, as `timeline/<phase>/start` and `/end` (Unix seconds)
with `timeline/step`. The rollout function records `rollout` and `reward`. Two trainer hooks, which
the launcher adds with `--use-wandb`, record `logprobs` and one `update` span per train step, which
ends when the step releases its gradients, also for a step skipped on a NaN or infinite gradient.
Writing the delta falls between the last `update` and the weight sync. The hook records `mirror`,
`upload`, `hotload`, and each replica's install from the platform's timestamps
(`hotload_first_replica`, `hotload_peers`). Step `i` is the hot-load of version `i`, rollout `i`
and the training on rollout `i`. With `train_async.py`, rollout `i + 1`
runs while step `i` trains, and the timeline shows the overlap. The hooks are
`--custom-megatron-before-log-prob-hook-path` and `--custom-megatron-before-train-step-hook-path`. A
hook of your own in `EXTRA_TRAIN_ARGS` comes later and replaces cwtrain's; the timeline then has no
`logprobs` or `update` lane. miles refuses both hooks with `--skip-actor-forward-only`, so with that
flag in `EXTRA_TRAIN_ARGS` the launcher leaves them out, with the same result.

The run's config has a `cwtrain` section: the cwtrain version, `RUN_ID`, the deployment (model,
engine, instance type, replicas, `autoscaling.concurrency`), and the hot-load and rollout settings.
It holds no endpoint and no key.

The launcher tags each run with its framework and algorithm (`miles,grpo`) and gives it the job type
`train`, so that a project's runs can be told apart, unless `WANDB_TAGS` or `WANDB_JOB_TYPE` is
already set in the trainer's environment.

## Sequence of one training step (delta mode)

| Step | Who | What |
| --- | --- | --- |
| baseline | miles rank 0 | Captures `--hf-checkpoint` bytes as the delta baseline and calls the hook with the delta root |
| baseline | hook | Publishes `--hf-checkpoint` as full snapshot `<run>-v000000`, unless a completed hot-load with that identity already exists; creates the weight mirror |
| sync N | miles ranks | Diff against the previous sync, write `weight_v00000N/` (shards + index with `base_version`) |
| sync N | hook (rank 0) | Apply the delta to the mirror and check every changed tensor's Adler-32; upload to `<prefix>/<run>-v00000N/`, create an incremental hot-load chained onto the last published version (a skipped empty sync publishes nothing), and wait until the hot-load completes (every replica READY on `<run>-v00000N`) |
| sync N, N % FULL_EVERY == 0 | hook (rank 0) | Same, but publish a **full** snapshot rebuilt from the mirror (with per-tensor checksums) so the chain restarts |
| sync N | miles | Barrier, then continues with the next rollout batch |

The hook blocks rank 0 before the barrier, so training pauses until the deployment serves the new
version. Set `CWTRAIN_HOTLOAD_WAIT=0` to give up that guarantee for more throughput.

## Full snapshots every N versions, and what is verified

A delta chain must not grow without limit, for three reasons:

- A replica that starts with no peer to copy the weights from replays the whole chain from object
  storage. It can replay at most 63 deltas.
- The API rejects a chain longer than 128 deltas.
- One bad delta corrupts every version after it.

So, by default, the hook publishes a full checkpoint every 20th version
(`CWTRAIN_HOTLOAD_FULL_EVERY`, the recipe's `FULL_EVERY`, at most 64):

- At the baseline call, the hook copies `--hf-checkpoint` to `<delta dir>-hotload/mirror/` and
  computes the checksum of every tensor. This **mirror** is a byte-exact copy of what the
  deployment serves. The trainer itself has no such copy, because miles writes only XOR deltas.
- Every sync applies the new `weight_vNNNNNN` delta to the mirror in place. For each tensor, the
  hook decompresses the zstd data, XORs it onto the tensor's bytes, and compares the Adler-32 of
  the result with the checksum in the shard header. It writes a tensor only when the checksums
  match. A mismatch raises an error before anything is uploaded, and stops the run.
- Every `FULL_EVERY`-th version, the hook writes the mirror out as a full HF checkpoint and
  publishes it as a **full** snapshot under the same identity scheme. The shards carry each
  tensor's checksum in `__metadata__`, and the index says `checksum_format: adler32`. The next
  delta chains onto this snapshot.
- Every version also gets a manifest of all tensor checksums, at
  `<delta dir>-hotload/manifests/<identity>.json` and
  `s3://<bucket>/<prefix>/_manifests/<identity>.json`.

What checks the weights that end up in the engine:

| Where | Check |
| --- | --- |
| Trainer, mirror | Adler-32 of every changed tensor after applying the delta equals the trainer's checksum. Proves the uploaded delta reconstructs the trainer's exact bytes. |
| Engine, install from object storage | The engine applies the delta the same way and verifies the same per-tensor Adler-32; for a full snapshot with `checksum_format` it verifies every tensor. Mismatch = failed hot-load, never a silent load. |
| Engine, install from a peer | Replicas that receive the version from another replica over NIXL check each tensor's name, size and dtype against the source. They do not recompute checksums. |
| API, the hot-load itself | The platform marks a replica READY only after reading the engine's own weight version back, and completes the hot-load only when every replica is READY. `CWTRAIN_HOTLOAD_VERIFY=1` re-reads the replicas of the completed hot-load anyway (all must be READY on the new identity, or `HotLoadVerificationError` stops the run); it is off by default. |

Cost:

- **Disk.** The mirror is a second copy of the checkpoint on the trainer's local disk. Each chain
  cut stages a third copy before the upload. Plan for about twice the model's size in free disk.
- **Launch time.** The hook builds the mirror (copy and checksums) at every launch.
- **Sync time.** Every sync reads and rewrites the changed tensors, in parallel across tensors.
  Every N-th version adds a full upload and a full hot-load.

On large models, the copies and a full hot-load each take minutes. With `CWTRAIN_HOTLOAD_WAIT=1`,
training waits for every hot-load. `CWTRAIN_HOTLOAD_MIRROR=0` turns off the mirror. It requires
`FULL_EVERY=0`, which never cuts the chain.

## Resuming a run

On restart, miles captures its baseline again, so it calls the hook with the delta root again. The
hook looks for a completed `<run>-v000000` and skips the upload when it finds one. Version numbers
also restart at 1: miles clears the delta directory, and the deltas are again relative to
`--hf-checkpoint`. So a resumed run must publish under a *new* run ID. With the same run ID, the
hook would try to reuse identities that already exist with different bytes. Always start a
resumed run with a new `CWTRAIN_HOTLOAD_RUN_ID`.

## Pitfalls

- **`snapshot access check failed` at the start of the trainer Job means that the trainer may not
  use the hot-load prefix.** It needs `s3:ListBucket`, `s3:GetObject`, `s3:PutObject` and
  `s3:AbortMultipartUpload` there, from `AllowTrainer` and from its own org access policy. Check
  that `AllowTrainer` names the trainer's principal (`TRAINER_PRINCIPAL_ARN`), and that
  `HOTLOAD_PREFIX` is the deployment's `hotLoad.pathPrefix`. With Workload Identity Federation,
  also check that the cluster's issuer is registered and that the Job runs as
  `TRAINER_SERVICE_ACCOUNT`. `cwtrain hotload check --deployment <id>` runs the same check with the
  credentials of your shell.
- **The uploaded index names identities, not counters.** miles writes `000001` / `000000` as the
  index's `metadata.version` and `metadata.base_version`. The platform takes the delta's identity
  and its predecessor from the hot-load request, not from these fields. `upload_snapshot` still
  rewrites them to the snapshot identities during the upload, so the index in the bucket agrees
  with the request. It uploads the shards and their per-tensor checksums unchanged.
- **A sync that changes nothing publishes nothing.** miles still writes `weight_vNNNNNN/`, with an
  index and no shards. The hook logs it and reports `hotload/skipped_empty`. The skipped version is
  byte-identical to the last one, so the hook chains the next delta onto the last version that the
  deployment received.
- **A replica that a failed replay left on `unknown` recovers on the next hot-load.** After a
  rejected delta, a replica can report weight version `unknown`. It stays paused until a later
  hot-load succeeds. Fix the cause, then create the hot-load again (see
  [Failure handling](#failure-handling)). `cwtrain hotload status <id>` shows each replica's state
  and error. If hot-loads still stall with `chain root unresolved`, the platform cannot tell which
  version a replica serves. The deployment's pods run on CoreWeave's side, so send CoreWeave
  support the deployment id and the hot-load id.
- **A missing bucket policy is the most common reason that weights fail to load.** The model
  download at deployment start and every hot-load read the bucket as the inference service account.

## Failure handling

- A snapshot that fails validation (missing files, unsupported checksum) raises an error before
  the upload.
- A hot-load that ends `FAILED` raises `HotLoadFailedError` with per-replica reasons. Nothing
  retries automatically: the run stops so that it does not continue off-policy. The snapshot is
  already in the bucket. When you have fixed the cause, create its hot-load again. For a delta (the
  default), reuse the failed hot-load's predecessor: after a sync that changed nothing, it is not
  the previous version (see [Pitfalls](#pitfalls)). `cwtrain hotload status <hot-load id>` prints
  it as `previous_snapshot_identity`; the error names the hot-load id, and
  `cwtrain hotload list --deployment <id>` lists them. Then run
  `cwtrain hotload trigger --deployment <id> --identity <run>-vNNNNNN --previous-identity <predecessor>`.
  For a full snapshot, leave out `--previous-identity`.
- Delta chains have limits. The API rejects a chain longer than 128 deltas (`resolved snapshot
  chain is too long`). A replica that starts with no peer to copy from can replay only 63. The
  default `FULL_EVERY=20` stays below both limits. If you set it to 0, set it back so that the hook
  restarts the chain with a full snapshot on schedule.
- With `CWTRAIN_HOTLOAD_VERIFY=1`, a `HotLoadVerificationError` means that the API marked the
  hot-load COMPLETED, but a replica in its list does not report the new identity. Check
  `cwtrain hotload status <id>`. A replica stuck on `unknown` recovers on the next successful
  hot-load (see [Pitfalls](#pitfalls)).
- A `MirrorError` means that a delta the trainer wrote does not reconstruct to the trainer's
  checksums. Causes include disk corruption, or a delta written against a different base. Nothing
  was uploaded, and the deployment still serves the previous version.

## Verifying by hand

```bash
cwtrain hotload list --deployment <uuid>                 # newest first, with state
cwtrain hotload status <hot-load uuid>                   # replicas and their current identity
cwtrain hotload inspect /work/deltas/weight_v000003      # what the hook would publish
```

With the mirror on, `<delta dir>-hotload/manifests/<identity>.json` lists the Adler-32 of every
tensor for that version. The bucket has a copy under `<prefix>/_manifests/`. These are the
checksums of the engine's copy of that version. The engine checks them when it installs a version
from object storage. On every hot-load, the platform checks that each replica reports the new
version.
