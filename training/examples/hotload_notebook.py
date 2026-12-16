# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: inference-cookbook

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.25",
#     "cwtrain==1.0.5",
#     "torch==2.11.0",
#     "transformers==5.20.1",
#     "safetensors>=0.5",
#     "huggingface-hub>=1.0",
#     "numpy>=1.24",
#     "zstandard>=0.21",
#     "altair>=5",
#     "pandas>=2",
#     "wandb>=0.19,<1",
# ]
# ///

"""GPU training worker; Dedicated Inference stays on the laptop.

Run hotload_laptop.py on the laptop and use the same bucket, zone and fresh run ID here.
Molab uses CAIOS/S3 credentials and a W&B key for rollout access and inline visualizations.
Verified snapshots and control acknowledgments travel through the run's S3 prefix.
See hotload-notebook.md for the two-process walkthrough.

    uvx marimo edit --sandbox training/examples/hotload_notebook.py
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Reinforcement Learning with Nemotron and the Hot-Load API on CoreWeave Forge",
)


@app.cell(hide_code=True)
def _():
    import asyncio
    import json
    import os
    import random
    import re
    import shutil
    import tempfile
    import time
    import uuid
    from pathlib import Path
    from types import SimpleNamespace

    import marimo as mo

    return (
        Path,
        SimpleNamespace,
        asyncio,
        json,
        mo,
        os,
        random,
        re,
        shutil,
        tempfile,
        time,
        uuid,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Reinforcement Learning with Nemotron and the Hot-Load API on CoreWeave Forge

    **Train in Molab and hot-load each weight update into Dedicated Inference so the next
    rollouts use the latest policy.**

    You may already know the RL loop: sample answers, score them, and update the policy.
    This tutorial adds one new idea: the trainer and the service that samples answers can
    run on different GPUs. A **hot-load** lets that service use updated weights without
    creating a new deployment for every training step.

    We will update **Nemotron 3.5 Lightning 30B-A3B** in BF16. This mixture-of-experts model
    routes each token through a subset of its weights. The full model still needs about 59 GiB.
    We use four arithmetic questions so you can inspect the rewards without a search API.

    **Challenge** · If a 63 GB model produces a 128 MB update, which takes longer, training,
    exporting the delta, or installing it? Make a prediction and check the stage chart.

    **Your route through the tutorial**

    1. Explore weights and serving versions with two experiments. No credentials or GPU required.
    2. Set up Molab, Dedicated Inference, and CAIOS for your run.
    3. Load the model, sample answers, train, and inspect the loss and reward charts.
    4. Follow one delta from the trainer to the serving replicas. Then clean up.

    Open code with the pencil icon in Molab. Read each visible Python cell, change the line
    marked **Try it**, and use that cell's Run control. Use the forms to enter settings and
    secrets. The Python cells below control when you load weights, upload files, and train.
    On a fresh copy, the cloud action cells start disabled so you can read and experiment first.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The three building blocks

    **Dedicated Inference** is a model-serving deployment with GPUs assigned to it.
    You send prompts to its gateway and receive completions. A **gateway** is the front door:
    it checks authentication and routes requests to the deployment. A **replica** is one
    running copy of the model. This tutorial uses one replica to keep the system small.

    **cwtrain** is the Python library that connects training to Dedicated Inference.
    It helps sample exact tokens and their log-probabilities, prepare weight snapshots,
    upload them, and call the hot-load API.

    **The hot-load API** tells an existing deployment to load a weight snapshot already
    stored in object storage. Uploading a snapshot does **not** change the serving model.
    You must trigger the load, wait for it, and check which version the replicas serve.

    In this tutorial, the trainer runs in **Molab**. A small control program runs on your
    **laptop** and makes the management API calls. That program can also run on a devbox.
    The CoreWeave platform key stays with that program.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## Where does each part run?"),
            mo.mermaid("""
        flowchart TB
            M["Molab - RTX Pro 6000<br/>Sample, score, train<br/>Native training charts"]
            L["Laptop - CPU<br/>Create and delete deployment<br/>Trigger, wait, verify"]
            S[("CAIOS / S3<br/>Weights and step messages")]
            F["CoreWeave Forge - one H100<br/>Gateway and one replica"]
            M <-->|Rollouts: W and B key| F
            M -->|Upload weights| S
            S -->|Read weights| F
            L -->|CoreWeave API key| F
            L <-->|Step messages| S
        """),
            mo.md("""
        **One iteration:** sample from version A → train → upload delta B → hot-load B →
        verify B on every replica → sample the next batch.

        CAIOS means **CoreWeave AI Object Storage**. It provides an S3-compatible API.
        Here it stores both model files and small JSON messages between the two programs.
        W&B records training metrics; the charts inside this notebook are native plots.
        """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it · Rebuild new weights from a delta

    A **snapshot** is a versioned set of weight files. The first snapshot contains full weights.
    Later snapshots can hold a **delta**: the byte changes relative to the previous snapshot.

    We use XOR to encode changes and Zstandard to compress them. We keep the original
    BF16 checkpoint and each verified delta. To rebuild the latest serving weights,
    apply the deltas in order, one tensor at a time.

    Run this tiny example first. It uses ordinary bytes so you can see the XOR operation.
    **Before running:** what will happen if you change the base used to rebuild the weights?
    Set `demo_wrong_base = demo_base` and run the cell again. Compare both results.
    """)
    return


@app.cell
def _():
    # Try it: change a byte, then run this cell. This does not touch the real model.
    demo_base = bytes([10, 20, 30, 40])
    demo_updated = bytes([10, 21, 30, 42])
    demo_delta = bytes(old ^ new for old, new in zip(demo_base, demo_updated, strict=True))
    demo_rebuilt = bytes(old ^ change for old, change in zip(demo_base, demo_delta, strict=True))
    assert demo_rebuilt == demo_updated
    print("Base:   ", list(demo_base))
    print("Delta:  ", list(demo_delta))
    print("Rebuilt:", list(demo_rebuilt))
    # Try a wrong base. The same delta no longer rebuilds the intended weights.
    demo_wrong_base = bytes([11, 20, 30, 40])
    print(
        "Wrong base matches:",
        bytes(a ^ b for a, b in zip(demo_wrong_base, demo_delta, strict=True)) == demo_updated,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it · When is it safe to sample again?

    GRPO compares answers from the policy that produced the batch. If the next batch comes
    from old serving weights, it no longer reflects the latest policy.

    A hot-load request can be accepted before all replicas finish loading. The control program
    therefore waits and verifies every replica before it allows the next batch.
    Run the cell below. Then change `replica_versions` so both replicas serve `B`, and run it again.
    These are simulated versions; no API requests are sent.
    """)
    return


@app.cell
def _():
    # Try it: one replica is still loading. Should the next rollout batch start?
    requested_version = "B"
    replica_versions = ["B", "A"]
    safe_to_sample = all(version == requested_version for version in replica_versions)
    print("Replica versions:", replica_versions)
    print(
        "Next action:",
        "Sample from B" if safe_to_sample else "Wait; a replica still serves A",
    )
    return


@app.cell(hide_code=True)
def _(mo, os):
    import torch

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    _gpu = (
        torch.cuda.get_device_properties(0).name
        if DEVICE == "cuda"
        else "none (select RTX Pro 6000 for training)"
    )
    mo.md(f"GPU: **{_gpu}** · CPU cores: {os.cpu_count()}")
    return DEVICE, torch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Set up your Dedicated Inference run

    Use one **RTX Pro 6000 Blackwell** in Molab with at least 65 GiB of free scratch space,
    one **80 GB H100** on Dedicated Inference, and a CAIOS bucket both programs can access.
    Allow time for a 63 GB download and upload. Provision before a live workshop. In our test
    the serving replica took about five minutes to start and two more to load the base.

    | Credential | Put it where? | What is it for? |
    | --- | --- | --- |
    | CoreWeave platform key | Laptop only | Create/delete resources and control hot-loads |
    | S3 access and secret keys | Molab and laptop | Read/write weights and step messages |
    | W&B API key | Molab | Authenticate gateway rollouts and optionally log metrics |

    A **bucket** holds objects. A **prefix** is the run's folder-like path inside that bucket.
    The bucket zone is its storage location; it can differ from the inference deployment region.
    S3 keys need GetObject, PutObject, and prefix-scoped ListBucket access, plus upload permissions.
    Set **S3 prefix root** to a path the Dedicated Inference service can read, such as
    `cookbook/cwtrain-molab` if the bucket policy grants access under `cookbook/`.


    Enable a GPU from Molab's Compute menu. In the Secrets panel, set `AWS_ACCESS_KEY_ID` and
    `AWS_SECRET_ACCESS_KEY`; add `AWS_SESSION_TOKEN` if the credentials include one. Existing
    AWS credential providers are also supported. Credential values are never written into messages.

    Enter a **fresh run ID** such as `forge-demo-001`. Start with a lowercase letter or digit,
    then use lowercase letters, digits, or hyphens. The notebook uses this ID in the laptop
    command below. Use a new ID after a model or kernel restart because the optimizer state
    is lost. Temporary credentials must remain valid for the entire run.
    """)
    return


@app.cell(hide_code=True)
def _(mo, os):
    _env = os.environ.get
    settings = (
        mo.md("""
    {bucket} {zone}

    {prefix_root}

    {run_id}

    {steps}

    {access}

    {secret}

    {session_token}
    """)
        .batch(
            bucket=mo.ui.text(value=_env("CWTRAIN_BUCKET", ""), label="CAIOS bucket"),
            zone=mo.ui.text(value=_env("AWS_REGION", "us-east-02a"), label="Bucket zone"),
            prefix_root=mo.ui.text(value="cookbook/cwtrain-molab", label="S3 prefix root"),
            run_id=mo.ui.text(
                value=_env("CWTRAIN_RUN_ID", ""),
                label="Fresh run ID (same as laptop --run-id)",
            ),
            steps=mo.ui.number(
                start=1,
                stop=10,
                step=1,
                value=1,
                label="Training steps (choose before starting the laptop)",
            ),
            access=mo.ui.text(
                value=_env("AWS_ACCESS_KEY_ID", ""),
                kind="password",
                label="S3 access key ID",
            ),
            secret=mo.ui.text(
                value=_env("AWS_SECRET_ACCESS_KEY", ""),
                kind="password",
                label="S3 secret access key",
            ),
            session_token=mo.ui.text(
                value=_env("AWS_SESSION_TOKEN", ""),
                kind="password",
                label="S3 session token (if issued)",
            ),
        )
        .form(submit_button_label="Use these settings", bordered=True)
    )
    settings  # noqa: B018 - marimo cell output
    return (settings,)


@app.cell(hide_code=True)
def _(Path, json, mo, re, settings, tempfile):
    mo.stop(settings.value is None, mo.md("_Submit settings to continue._"))
    cfg = dict(settings.value)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", cfg["run_id"]):
        raise ValueError("Set a fresh run ID: 1–63 lowercase letters, digits or hyphens.")
    if not cfg["steps"] or cfg["steps"] != int(cfg["steps"]) or not 1 <= cfg["steps"] <= 10:
        raise ValueError("Choose a whole number of training steps from 1 to 10.")
    if not cfg["bucket"] or not cfg["zone"]:
        raise ValueError("Bucket and zone are required.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", cfg["prefix_root"]):
        raise ValueError("Use a slash-separated prefix such as cookbook/cwtrain-molab")
    if bool(cfg["access"]) != bool(cfg["secret"]):
        raise ValueError(
            "Supply both S3 access and secret keys, or leave both blank "
            "for the AWS credential chain."
        )
    import boto3
    from botocore.config import Config

    _keys = {}
    if cfg["access"]:
        _keys = dict(aws_access_key_id=cfg["access"], aws_secret_access_key=cfg["secret"])
        if cfg["session_token"]:
            _keys["aws_session_token"] = cfg["session_token"]
    s3 = boto3.Session(**_keys).client(
        "s3",
        endpoint_url="https://cwobject.com",
        region_name=cfg["zone"].upper(),
        config=Config(
            s3={"addressing_style": "virtual"},
            connect_timeout=15,
            read_timeout=120,
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    )
    PREFIX = f"{cfg['prefix_root']}/{cfg['run_id']}"
    WORK = Path(tempfile.mkdtemp(prefix="nemotron-", dir="/tmp"))
    trainer_cache = {}

    def read_message(relative):
        try:
            response = s3.get_object(Bucket=cfg["bucket"], Key=f"{PREFIX}/{relative}")
        except Exception as exc:
            if getattr(exc, "response", {}).get("Error", {}).get("Code") in (
                "NoSuchKey",
                "404",
            ):
                return None
            raise
        with response["Body"] as body:
            return json.load(body)

    def put_message(relative, session, **fields):
        message = {"schema": 1, "run_id": cfg["run_id"], "session": session, **fields}
        s3.put_object(
            Bucket=cfg["bucket"],
            Key=f"{PREFIX}/{relative}",
            Body=json.dumps(message, allow_nan=False).encode(),
            ContentType="application/json",
        )

    def check_message(message, session, step=None):
        if (message.get("schema"), message.get("run_id"), message.get("session")) != (
            1,
            cfg["run_id"],
            session,
        ):
            raise ValueError("S3 message belongs to a different run/session or protocol version.")
        if step is not None and message.get("step") != step:
            raise ValueError("S3 message has an unexpected training step.")

    mo.md(f"Run prefix: `s3://{cfg['bucket']}/{PREFIX}/`")
    return (
        PREFIX,
        WORK,
        cfg,
        check_message,
        put_message,
        read_message,
        s3,
        trainer_cache,
    )


@app.cell(hide_code=True)
def _(os):
    import logging
    import math

    MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"

    LOG = logging.getLogger("hotload-notebook")

    WANDB_METRICS = {
        "reward": "train/reward",
        "loss": "train/loss",
        "grad_norm": "train/grad_norm",
        "logprob_gap": "train/logprob_gap",
        "trained": "train/updated",
        "tensors_changed": "delta/tensors_changed",
        "tensors_total": "delta/tensors_total",
        "changed_mb": "delta/changed_mib",
        "wire_mb": "delta/wire_mib",
        "verified": "delta/tensors_verified",
        "sample_s": "timing/sample_s",
        "train_s": "timing/train_s",
        "correct": "train/correct",
        "mixed_groups": "train/mixed_groups",
        "peak_gib": "train/peak_allocated_gib",
        "response_tokens": "train/response_tokens",
        "experts_changed": "delta/experts_changed",
        "probe_s": "timing/probe_s",
        "delta_s": "timing/encode_s",
        "verify_s": "timing/verify_s",
        "upload_s": "timing/upload_s",
        "hotload_s": "timing/hotload_s",
        "step_s": "timing/step_s",
    }

    class NotebookTracker:
        """Notebook telemetry. Logging failures cannot interrupt the served-version barrier."""

        def __init__(self, sdk, run):
            (self.sdk, self.run) = (sdk, run)
            self.rows = []
            self.finished = False
            run.define_metric("step")
            for prefix in ("train", "delta", "timing", "hotload"):
                run.define_metric(f"{prefix}/*", step_metric="step")

        def log_step(self, step, identity, metrics, *, empty):
            if self.finished:
                return
            try:
                row = {"step": step, "hotload/skipped": int(empty)}
                for source, target in WANDB_METRICS.items():
                    value = metrics.get(source)
                    if isinstance(value, (int, float)) and math.isfinite(value):
                        row[target] = int(value) if isinstance(value, bool) else value
                (changed, wire) = (
                    row.get("delta/changed_mib", 0),
                    row.get("delta/wire_mib", 0),
                )
                if wire > 0:
                    row["delta/compression_ratio"] = changed / wire
                self.rows.append(row)
                payload = dict(row)
                xs = [r["step"] for r in self.rows]
                if all("delta/changed_mib" in r and "delta/wire_mib" in r for r in self.rows):
                    payload["charts/delta_size"] = self.sdk.plot.line_series(
                        xs=xs,
                        ys=[
                            [r[key] for r in self.rows]
                            for key in ("delta/changed_mib", "delta/wire_mib")
                        ],
                        keys=["Changed bf16 tensors (MiB)", "Compressed delta (MiB)"],
                        title="Delta size before and after compression",
                        xname="Training step",
                    )
                phases = [
                    key
                    for key in (
                        "sample",
                        "train",
                        "encode",
                        "verify",
                        "upload",
                        "hotload",
                    )
                    if all(f"timing/{key}_s" in r for r in self.rows)
                ]
                if phases:
                    payload["charts/stage_seconds"] = self.sdk.plot.line_series(
                        xs=xs,
                        ys=[[r[f"timing/{key}_s"] for r in self.rows] for key in phases],
                        keys=phases,
                        title="Seconds per stage",
                        xname="Training step",
                    )
                self.run.log(payload, step=step, commit=True)
                self.run.summary.update({"completed_steps": step, "last_served_identity": identity})
            except Exception:
                LOG.warning("W&B step logging failed; training continues")

        def finish(self, exit_code):
            if self.finished:
                return
            self.finished = True
            try:
                if self.rows:
                    columns = [
                        "step",
                        *WANDB_METRICS.values(),
                        "delta/compression_ratio",
                        "hotload/skipped",
                    ]
                    table = self.sdk.Table(
                        columns=columns,
                        data=[[row.get(key) for key in columns] for row in self.rows],
                    )
                    self.run.log({"tables/verified_steps": table})
            except Exception:
                LOG.warning("W&B metrics table could not be saved")
            finally:
                try:
                    self.run.finish(exit_code=exit_code)
                except Exception:
                    LOG.warning("W&B run finalization failed")

    def start_notebook_tracking(options, work_dir, name):
        import wandb

        key = options["api_key"].strip() or os.environ.get("WANDB_API_KEY", "")
        if options["mode"] == "online" and not key:
            raise ValueError("Set WANDB_API_KEY in Molab Secrets or the masked W&B settings field.")
        if key:
            os.environ["WANDB_API_KEY"] = key
        if wandb.run is not None:
            wandb.run.finish()
        wb_run = wandb.init(
            project=options["project"],
            entity=options["entity"] or None,
            name=name,
            mode=options["mode"],
            dir=str(work_dir),
            job_type="molab-grpo",
            save_code=False,
            settings=wandb.Settings(disable_git=True, disable_code=True, console="off"),
            config={
                "model": MODEL,
                "revision": REVISION,
                "relative_step_size": 1e-5,
                "training_host": "molab",
                "management_host": "laptop",
            },
        )
        try:
            return NotebookTracker(wandb, wb_run)
        except BaseException:
            wb_run.finish(exit_code=1)
            raise

    return MODEL, REVISION, start_notebook_tracking


@app.cell(hide_code=True)
def _(mo, os):
    wandb_settings = (
        mo.md("""
    ## W&B logging

    Set `WANDB_API_KEY` in **Molab Secrets** or enter it below. W&B logging runs on this GPU
    notebook. Native charts below show training loss, reward, and gradient norm.
    The laptop returns hot-load timing and served-version status through CAIOS.
    This key also authenticates rollout sampling through the gateway. Start W&B before
    training, or set the key in Secrets when logging is disabled. Restarting W&B starts a new run.

    {enabled} {mode}

    {project} {entity}

    {api_key}
    """)
        .batch(
            enabled=mo.ui.checkbox(value=True, label="Enable W&B"),
            mode=mo.ui.dropdown(["online", "offline"], value="online", label="W&B mode"),
            project=mo.ui.text(
                value=os.environ.get("WANDB_PROJECT", "cwtrain-molab"),
                label="W&B project",
            ),
            entity=mo.ui.text(
                value=os.environ.get("WANDB_ENTITY", ""), label="W&B entity (optional)"
            ),
            api_key=mo.ui.text(
                value=os.environ.get("WANDB_API_KEY", ""),
                kind="password",
                label="W&B API key",
            ),
        )
        .form(submit_button_label="Start or restart W&B run", bordered=True)
    )
    wandb_settings  # noqa: B018 - marimo cell output
    return (wandb_settings,)


@app.cell(hide_code=True)
def _(WORK, cfg, start_notebook_tracking, wandb_settings):
    wandb_tracker = None
    if wandb_settings.value is not None and wandb_settings.value["enabled"]:
        wandb_tracker = start_notebook_tracking(wandb_settings.value, WORK, cfg["run_id"])
    return (wandb_tracker,)


@app.cell(hide_code=True)
def _(mo, wandb_tracker):
    if wandb_tracker is None:
        _wb_display = mo.md("W&B logging is optional. Native training charts work without it.")
    elif wandb_tracker.run.url:
        _wb_display = mo.md(f"W&B logging is active. [Open run]({wandb_tracker.run.url}).")
    else:
        _wb_display = mo.md("W&B offline recording is active. Sync the saved run later.")
    _wb_display  # noqa: B018 - marimo cell output
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Fit a large model on one training GPU

    BF16 uses two bytes per weight. A second full set of gradients would exceed the GPU's
    memory. We use activation checkpointing and update each parameter during the backward
    pass, then release its gradient. The optimizer tracks row and column statistics for large
    matrices, following Adafactor. All main-model weights are trainable. We skip the separate
    speculative decoding heads, just as the NeMo-RL recipe does.

    **Try it** · Set `run_id_to_load` below. Check the GPU memory after loading.
    Find `FactoredUpdate.update` in the helper cell to see where each gradient is released.
    Rerunning the load cell with the same settings reuses the existing model.
    """)
    return


@app.cell(hide_code=True)
def _(json, re, torch):
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers.models.nemotron_h import modeling_nemotron_h as nem

    def weight_key(name):
        """Map one checkpoint tensor to a model parameter and optional expert slice."""
        name = name.replace("backbone.", "model.", 1)
        match = re.fullmatch(r"(.+\.experts)\.(\d+)\.(up_proj|down_proj)\.weight", name)
        if match:
            return match[1] + "." + match[3].split("_")[0], int(match[2])
        return name, None

    class Experts(torch.nn.Module):
        def __init__(self, up, down, activation):
            super().__init__()
            self.up = torch.nn.Parameter(up)
            self.down = torch.nn.Parameter(down)
            self.act = activation

        def forward(self, x, indices, weights):
            order = indices.flatten().argsort(stable=True)
            rows = torch.div(order, indices.shape[1], rounding_mode="floor")
            counts = torch.zeros(len(self.up), device=x.device, dtype=torch.int32)
            counts.scatter_add_(
                0, indices.flatten().long(), torch.ones_like(order, dtype=torch.int32)
            )
            offsets = counts.cumsum(0, dtype=torch.int32)
            hidden = F.grouped_mm(x.index_select(0, rows), self.up.transpose(1, 2), offs=offsets)
            out = F.grouped_mm(self.act(hidden), self.down.transpose(1, 2), offs=offsets)
            weighted = out * weights.flatten().index_select(0, order).unsqueeze(1)
            return (
                torch.zeros_like(x, dtype=weighted.dtype).index_add_(0, rows, weighted).to(x.dtype)
            )

    def prepare_base(folder):
        """Drop only the separate speculative heads. Keep main-model shards byte identical."""
        from cwtrain.hotload.mirror import tensor_locations

        index_path = folder / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        keep = {k: v for k, v in index["weight_map"].items() if not k.startswith("mtp.")}
        locations = tensor_locations(folder)
        if set(keep) != set(locations) or any(
            locations[k].path.name != shard for k, shard in keep.items()
        ):
            raise ValueError("The downloaded shards do not match the main-model tensor index.")
        config_path = folder / "config.json"
        config = json.loads(config_path.read_text())
        if config.get("architectures") != ["NemotronHForCausalLM"] or config.get(
            "quantization_config"
        ):
            raise ValueError("Expected the pinned unquantized Nemotron-H checkpoint.")
        config.pop("mtp_layers_block_type", None)
        config["num_nextn_predict_layers"] = 0
        config_path.write_text(json.dumps(config))
        index_path.write_text(
            json.dumps(
                dict(
                    metadata={"total_size": sum(loc.nbytes for loc in locations.values())},
                    weight_map=keep,
                )
            )
        )
        return len(keep)

    @torch.no_grad()
    def load_model(folder):
        # Build on meta, then copy one tensor at a time. Experts can span multiple shards.
        config = nem.NemotronHConfig.from_dict(json.loads((folder / "config.json").read_text()))
        config._attn_implementation = "sdpa"
        config._experts_implementation = "eager"
        with torch.device("meta"):
            model = nem.NemotronHForCausalLM(config)
        needed = set(model.state_dict())
        matrices = {}
        for path in sorted(folder.glob("*.safetensors")):
            with safe_open(path, framework="pt") as shard:
                for name in shard.keys():
                    key, expert = weight_key(name)
                    tensor = shard.get_tensor(name)
                    if expert is not None:
                        if key not in matrices:
                            needed.remove(key + "_proj")
                            matrices[key] = (
                                torch.empty(
                                    (128, *tensor.shape),
                                    dtype=tensor.dtype,
                                    device="cuda",
                                ),
                                set(),
                            )
                        weights, seen = matrices[key]
                        weights[expert].copy_(tensor)
                        seen.add(expert)
                    else:
                        needed.remove(key)
                        parent, attr = key.rsplit(".", 1)
                        module = model.get_submodule(parent)
                        value = tensor.cuda()
                        if isinstance(getattr(module, attr), torch.nn.Parameter):
                            value = torch.nn.Parameter(value)
                        setattr(module, attr, value)
            print("Loaded", path.name, flush=True)
        if needed or any(seen != set(range(128)) for _, seen in matrices.values()):
            raise ValueError("Incomplete Nemotron checkpoint or expert layout.")
        for dest in sorted({k.rsplit(".", 1)[0] for k in matrices}):
            model.set_submodule(
                dest,
                Experts(
                    matrices[dest + ".up"][0],
                    matrices[dest + ".down"][0],
                    model.get_submodule(dest).act_fn,
                ),
            )
        model.train()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        return model

    return load_model, prepare_base, weight_key


@app.cell(hide_code=True)
def _(torch):
    class FactoredUpdate:
        """Adafactor-style second moments. One backward pass per batch, no gradient accumulation."""

        def __init__(self, model):
            self.moments = {}
            self.step = 0
            self.norms = {}
            self.handles = [
                p.register_post_accumulate_grad_hook(self.update)
                for p in model.parameters()
                if p.requires_grad
            ]

        def begin(self):
            self.step += 1
            self.norms.clear()

        @torch.no_grad()
        def update(self, p):
            if id(p) in self.norms:
                raise RuntimeError("A parameter received a second gradient in this step.")
            g = p.grad.float()
            p.grad = None
            self.norms[id(p)] = torch.linalg.vector_norm(g)
            # The first update uses the batch moments directly. Later steps blend them.
            if g.ndim >= 2:
                row = torch.linalg.vector_norm(g, dim=-1, keepdim=True).square_().div_(g.shape[-1])
                col = torch.linalg.vector_norm(g, dim=-2, keepdim=True).square_().div_(g.shape[-2])
                current = (row.clamp_min_(1e-30), col.clamp_min_(1e-30))
            else:
                current = (g.square().clamp_min_(1e-30),)
            if p not in self.moments:
                self.moments[p] = current
            else:
                for previous, batch in zip(self.moments[p], current, strict=True):
                    previous.lerp_(batch, self.step**-0.8)
            if g.ndim >= 2:
                row, col = self.moments[p]
                g.mul_((row / row.mean(-2, keepdim=True)).rsqrt_()).mul_(col.rsqrt())
            else:
                g.mul_(self.moments[p][0].rsqrt())
            scale = g.numel() ** 0.5
            lr = (torch.linalg.vector_norm(p, dtype=torch.float32) / scale).clamp_min_(1e-3) * 1e-5
            update = lr / (torch.linalg.vector_norm(g) / scale).clamp_min_(1.0)
            p.copy_(g.mul_(-update).add_(p))

        def finish(self):
            if len(self.norms) != len(self.handles):
                raise RuntimeError("Some trainable weights received no gradient.")
            norm = torch.linalg.vector_norm(torch.stack(list(self.norms.values())))
            if not torch.isfinite(norm):
                raise ValueError("Non-finite gradient. Discard this run.")
            return norm.item()

    return (FactoredUpdate,)


@app.cell
def _(
    DEVICE,
    FactoredUpdate,
    MODEL,
    REVISION,
    SimpleNamespace,
    WORK,
    cfg,
    load_model,
    mo,
    prepare_base,
    shutil,
    time,
    torch,
    trainer_cache,
    uuid,
):
    # Try it: enter the same run ID you submitted in the settings form.
    run_id_to_load = ""
    mo.stop(
        run_id_to_load != cfg["run_id"],
        mo.md("Set `run_id_to_load` to your run ID to load the model."),
    )
    from cwtrain.hotload import inspect_snapshot, upload_snapshot
    from huggingface_hub import snapshot_download
    from transformers import PreTrainedTokenizerFast

    if "run" not in trainer_cache:
        if (
            DEVICE != "cuda"
            or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_device_properties(0).major < 10
        ):
            raise RuntimeError(
                "Select an RTX Pro 6000 Blackwell in Molab for BF16 grouped matrix operations."
            )
        if torch.cuda.mem_get_info()[0] < 68 * 2**30:
            raise RuntimeError(
                "Free GPU memory before loading the 59 GiB model. Restart with a fresh run ID."
            )
        _t = time.monotonic()
        _base = WORK / "base"
        _base.mkdir(exist_ok=True)
        _existing = sum(p.stat().st_size for p in _base.glob("*.safetensors"))
        if shutil.disk_usage(_base).free + _existing < 65 * 2**30:
            raise RuntimeError(
                "Free at least 65 GiB of scratch space for the checkpoint and deltas."
            )
        print(
            "Downloading 13 BF16 shards. The separate speculative head is excluded.",
            flush=True,
        )
        snapshot_download(
            MODEL,
            revision=REVISION,
            local_dir=_base,
            allow_patterns=["*.json", "*.safetensors", "*.jinja"],
            ignore_patterns=["model-00014-*.safetensors"],
            max_workers=3,
            token=False,
        )
        _count = prepare_base(_base)
        _tok = PreTrainedTokenizerFast(
            tokenizer_file=str(_base / "tokenizer.json"),
            chat_template=(_base / "chat_template.jinja").read_text(),
        )
        _model = load_model(_base)
        trainer_cache["run"] = SimpleNamespace(
            session=uuid.uuid4().hex,
            name=cfg["run_id"],
            work=WORK,
            base=_base,
            tok=_tok,
            model=_model,
            opt=FactoredUpdate(_model),
            tensor_count=_count,
            step=0,
            pending=None,
            history={},
            failed=False,
            bootstrapped=False,
            deltas=[],
            last_identity=f"{cfg['run_id']}-v000000",
        )
        print("Loaded", MODEL, "in", round(time.monotonic() - _t, 1), "seconds.")
    run = trainer_cache["run"]
    mo.md(
        f"Trainer ready with **{run.tensor_count:,} checkpoint tensors** "
        f"and **{torch.cuda.memory_allocated() / 2**30:.2f} GiB** allocated."
    )
    return inspect_snapshot, run, upload_snapshot


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Give the serving service its starting weights

    One upload serves as both the deployment model and the first full snapshot, called
    the **chain root**. Every later delta refers to an exact predecessor.
    The chain is valid only when the trainer and service agree on that starting version.

    Submit your run settings above to generate a command for your bucket, zone, and run ID.
    Copy the command below and run it from this repository on the **laptop**.
    Run `source ~/.profile` separately first if your CoreWeave key is set there.
    The command uses `cwic` for temporary S3 credentials. Change to `--storage-auth aws`
    if you already configured S3 credentials.
    If the default serving GPU is outside your quota, set `--region` and `--instance-type`
    to an available combination. Use `--capacity-class` to select on-demand or reserved capacity.

    The command waits for `ready.json`, creates a gateway and deployment, and installs the root.
    Resource creation and later hot-load calls stay on the laptop. Molab only sends rollout
    requests to the gateway and exchanges files and messages through S3.


    The tested configuration uses reserved capacity in US-WEST-04A. Use `--capacity-class on-demand`
    if needed. We limit context to 1,024 tokens and active sequences to four so the H100 has
    space to reload weights.

    Set `publish_weights = True` and run the upload cell. It writes `ready.json` after the
    index and every shard have arrived. If an upload fails, run the same cell again.
    """)
    return


@app.cell(hide_code=True)
def _(cfg, mo):
    import shlex

    _command = shlex.join(
        [
            "uv",
            "run",
            "training/examples/hotload_laptop.py",
            "--bucket",
            cfg["bucket"],
            "--zone",
            cfg["zone"].upper(),
            "--prefix-root",
            cfg["prefix_root"],
            "--run-id",
            cfg["run_id"],
            "--steps",
            str(int(cfg["steps"])),
            "--capacity-class",
            "reserved",
            "--storage-auth",
            "cwic",
        ]
    )
    mo.ui.code_editor(value=_command, language="shell", disabled=True, label="Laptop command")
    return


@app.cell
def _(
    MODEL,
    PREFIX,
    REVISION,
    cfg,
    inspect_snapshot,
    mo,
    put_message,
    read_message,
    run,
    s3,
    upload_snapshot,
):
    # Try it: read the upload order, then change False to True.
    publish_weights = False
    mo.stop(
        not publish_weights,
        mo.md("Set `publish_weights = True` to upload the weights."),
    )
    mo.stop(run.bootstrapped, mo.md("The starting weights are already in S3."))
    _existing = read_message("ready.json")
    if _existing is not None and _existing.get("session") != run.session:
        raise ValueError(
            "This run ID already has a trainer. Use a fresh run ID after any model/kernel restart."
        )
    upload_snapshot(
        inspect_snapshot(run.base),
        bucket=cfg["bucket"],
        workers=3,
        on_file=lambda path, size: print("Staged", path.name, flush=True),
        path_prefix=f"{PREFIX}/hotload",
        identity=run.last_identity,
        s3=s3,
    )
    put_message(
        "ready.json",
        run.session,
        model=MODEL,
        revision=REVISION,
        root_identity=run.last_identity,
    )
    run.bootstrapped = True
    mo.md("**Ready for the laptop driver.** The shared base snapshot is uploaded.")
    return


@app.cell(hide_code=True)
def _(DEVICE, asyncio, random, reward, run, torch):
    import math as _math

    async def sample_remote(tasks, *, base_url, model, token, probe=False):
        from cwtrain.integrations.rollout import CompletionSampler, RolloutConfig

        sampler = CompletionSampler(
            RolloutConfig(
                base_url=base_url,
                model=model,
                api_key=token,
                concurrency=16,
                require_logprobs=True,
                timeout=120,
                max_attempts=2,
            )
        )
        count, limit = (1, 16) if probe else (4, 128)
        try:
            groups = await asyncio.gather(
                *(
                    sampler.sample(
                        task["prompt_ids"],
                        count,
                        max_tokens=limit,
                        temperature=0.0 if probe else 1.0,
                    )
                    for task in tasks
                )
            )
        finally:
            await sampler.aclose()
        result = []
        for group in groups:
            if len(group) != count:
                raise ValueError("Unexpected number of completions.")
            row = []
            for completion in group:
                ids, probs = completion.token_ids, completion.token_logprobs
                if (
                    not ids
                    or len(ids) > limit
                    or not probs
                    or len(ids) != len(probs)
                    or not all(map(_math.isfinite, probs))
                ):
                    raise ValueError("Each generated token needs a finite log-probability.")
                row.append(dict(ids=list(ids), logprobs=list(probs), text=completion.text))
            result.append(row)
        return result

    def make_prompts(step):
        rng = random.Random(step)
        numbers = (
            [(124, 17, 212), (537, 39, 317), (629, 87, 459), (937, 65, 733)]
            if step == 1
            else [
                (rng.randint(101, 999), rng.randint(13, 99), rng.randint(100, 999))
                for _ in range(4)
            ]
        )
        tasks = []
        for a, b, c in numbers:
            question = (
                f"What is {a} * {b} + {c}? Show your arithmetic briefly, "
                "then write the final integer in \\boxed{}."
            )
            text = run.tok.apply_chat_template(
                [dict(role="user", content=question)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = run.tok.encode(text, add_special_tokens=False)
            tasks.append(dict(question=question, answer=a * b + c, prompt_ids=ids))
        return tasks

    def train_step(batch):
        """One group-relative update from the exact tokens returned by DI."""
        samples = []
        correct = mixed = 0
        for task, group in zip(batch["tasks"], batch["groups"], strict=True):
            scores = [reward(c["text"], task["answer"], len(c["ids"])) for c in group]
            hits = sum(s > 0.5 for s in scores)
            correct += hits
            mixed += int(0 < hits < len(group))
            mean = sum(scores) / len(scores)
            samples.extend(
                (task["prompt_ids"], c, s, s - mean) for c, s in zip(group, scores, strict=True)
            )
        tokens = sum(len(c["ids"]) for _, c, _, _ in samples)
        metrics = dict(
            reward=sum(s for _, _, s, _ in samples) / len(samples),
            correct=correct,
            mixed_groups=mixed,
            response_tokens=tokens,
        )
        if all(abs(a) < 1e-6 for *_, a in samples):
            return dict(**metrics, loss=0.0, logprob_gap=None, trained=False)
        seqs = [p + c["ids"] for p, c, _, _ in samples]
        width = max(map(len, seqs))
        ids = torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=DEVICE)
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        run.opt.begin()
        logits = run.model(
            input_ids=ids[:, :-1].contiguous(), use_cache=False, logits_to_keep=0
        ).logits
        nll = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1).float(), ids[:, 1:].reshape(-1), reduction="none"
        ).reshape(len(samples), -1)
        loss, gap = 0.0, 0.0
        for i, (p, c, _, advantage) in enumerate(samples):
            # Exclude the prompt and right padding. One denominator for the whole batch.
            span = nll[i, len(p) - 1 : len(p) - 1 + len(c["ids"])]
            loss = loss + advantage * span.sum()
            gap = gap + (span.detach() + torch.tensor(c["logprobs"], device=DEVICE)).abs().sum()
        loss = loss / tokens
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss.")
        loss.backward()
        grad_norm = run.opt.finish()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
            metrics["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        return dict(
            **metrics,
            loss=loss.item(),
            grad_norm=grad_norm,
            logprob_gap=gap.item() / tokens,
            trained=True,
        )

    return make_prompts, sample_remote, train_step


@app.cell(hide_code=True)
def _(SimpleNamespace, json, run, time, torch, weight_key):
    from contextlib import ExitStack

    import numpy as np
    import zstandard
    from cwtrain.hotload.delta import write_safetensors
    from cwtrain.hotload.mirror import adler32_hex
    from safetensors import safe_open as _safe_open

    def export_delta(version, report=None):
        """Keep the base immutable. Replay prior XORs one tensor at a time for later steps."""
        start = time.monotonic()
        out = run.work / f"v{version:06d}"
        out.mkdir()
        params = run.model.state_dict()
        blobs, checks = {}, {}
        enc, dec = zstandard.ZstdCompressor(level=1), zstandard.ZstdDecompressor()
        changed_bytes = experts = 0
        verify_s = 0.0
        with ExitStack() as stack:
            chain = []
            for path in run.deltas:
                shard = stack.enter_context(_safe_open(path, framework="np"))
                chain.append((shard, shard.metadata()))
            files = sorted(run.base.glob("*.safetensors"))
            for file_no, path in enumerate(files, 1):
                with _safe_open(path, framework="pt") as base:
                    for name in base.keys():
                        key, expert = weight_key(name)
                        new = params[key] if expert is None else params[key][expert]
                        old = base.get_tensor(name)
                        if old.shape != new.shape or old.dtype != new.dtype:
                            raise ValueError(f"Tensor layout changed for {name}")
                        before = old.reshape(-1).view(torch.uint8).numpy()
                        for shard, checksum in chain:
                            if name in checksum:
                                mask = dec.decompress(shard.get_tensor(name))
                                before = np.bitwise_xor(before, np.frombuffer(mask, np.uint8))
                                if adler32_hex(before) != checksum[name]:
                                    raise ValueError(f"Prior delta mismatch for {name}")
                        after = new.contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
                        diff = np.bitwise_xor(before, after)
                        if not diff.any():
                            continue
                        blobs[name] = enc.compress(diff)
                        t = time.monotonic()
                        rebuilt = np.bitwise_xor(
                            before, np.frombuffer(dec.decompress(blobs[name]), np.uint8)
                        )
                        if not np.array_equal(rebuilt, after):
                            raise ValueError(f"Delta mismatch for {name}")
                        checks[name] = adler32_hex(after)
                        verify_s += time.monotonic() - t
                        changed_bytes += after.nbytes
                        experts += int(expert is not None)
                        del before, after, diff, rebuilt
                if report:
                    report(
                        f"Checked {file_no}/{len(files)} shards · {len(blobs):,} changed tensors"
                    )
        wire = 0
        if blobs:
            filename = "delta.safetensors"
            write_safetensors(out / filename, blobs, checks)
            index = dict(
                metadata=dict(
                    version=f"{run.name}-v{version:06d}",
                    base_version=run.last_identity,
                    delta_encoding="xor",
                    compression_format="zstd",
                    checksum_format="adler32",
                ),
                weight_map={name: filename for name in blobs},
            )
            index_path = out / "model.safetensors.index.json"
            index_path.write_text(json.dumps(index))
            wire = (out / filename).stat().st_size + index_path.stat().st_size
        return (
            out,
            SimpleNamespace(is_empty=not blobs),
            dict(
                tensors_changed=len(blobs),
                tensors_total=run.tensor_count,
                experts_changed=experts,
                changed_mb=changed_bytes / 2**20,
                wire_mb=wire / 2**20,
                verified=len(checks),
                delta_s=time.monotonic() - start - verify_s,
                verify_s=verify_s,
            ),
        )

    return (export_delta,)


@app.cell(hide_code=True)
def _(mo):
    import altair as alt

    def training_panel(history, target, stage, pending=None):
        """Show the current batch immediately. Only the laptop can confirm a serving version."""
        rows = [
            dict(step=s, loss=m["loss"], reward=m["reward"], status="Verified")
            for s, m in sorted(history.items())
        ]
        verified = len(rows)
        if pending is not None:
            rows.append(
                dict(
                    step=verified + 1,
                    loss=pending["loss"],
                    reward=pending["reward"],
                    status="Pending",
                )
            )
        header = mo.md(f"**{verified} of {max(verified, target)} steps verified** · {stage}")
        if not rows:
            return mo.vstack(
                [header, mo.md("Loss and reward will appear after the first training batch.")]
            )
        charts = []
        for metric, title in [("loss", "Training loss"), ("reward", "Mean reward")]:
            base = alt.Chart(alt.Data(values=rows)).encode(
                x=alt.X("step:O", title="Training step", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{metric}:Q", title=None, scale=alt.Scale(zero=False)),
                tooltip=[
                    "step:O",
                    alt.Tooltip(f"{metric}:Q", title=title, format=".6f"),
                    "status:N",
                ],
            )
            points = base.mark_circle(size=100, opacity=1).encode(
                color=alt.condition(
                    alt.datum.status == "Pending", alt.value("#e28b16"), alt.value("#2673be")
                )
            )
            charts.append(
                (base.mark_line(color="#2673be") + points).properties(
                    title=f"{title}  {rows[-1][metric]:.5f}", width=245, height=140
                )
            )
        return mo.vstack([header, mo.hstack(charts, wrap=True, justify="start", gap=2)])

    return alt, training_panel


@app.cell(hide_code=True)
def _(
    PREFIX,
    cfg,
    check_message,
    export_delta,
    inspect_snapshot,
    make_prompts,
    os,
    put_message,
    read_message,
    run,
    s3,
    sample_remote,
    time,
    train_step,
    upload_snapshot,
):
    def wait_message(relative, step, timeout=1800):
        deadline = time.monotonic() + timeout
        while True:
            message = read_message(relative)
            if message is not None:
                check_message(message, run.session, step)
                return message
            error = read_message("control/error.json")
            if error is not None:
                check_message(error, run.session)
                raise RuntimeError("Laptop driver failed. Check its terminal before retrying.")
            done = read_message("control/done.json")
            if done is not None:
                check_message(done, run.session)
                if done["step"] <= run.step:
                    return None
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Waiting for laptop S3 message timed out; "
                    "retry while this kernel is still alive."
                )
            time.sleep(2)

    async def process_request(progress):
        if run.failed:
            raise RuntimeError(
                "A previous training/export failed. Restart the model with a fresh run ID."
            )
        if run.pending is None:
            step = run.step + 1
            progress(f"Waiting for the laptop to request step {step}")
            request = wait_message(f"requests/{step:06d}.json", step)
            if request is None:
                return None
            if request.get("previous_identity") != run.last_identity:
                raise ValueError("Request refers to a different served snapshot.")
            from urllib.parse import urlsplit

            endpoint = request.get("rollout_base_url", "")
            parsed = urlsplit(endpoint)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or not parsed.hostname.endswith(".gw.cwinference.com")
                or parsed.port not in (None, 443)
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
                or parsed.path.rstrip("/") != "/v1"
                or request.get("model") != run.name
            ):
                raise ValueError("Invalid rollout endpoint or model in laptop request.")
            token = os.environ.get("WANDB_API_KEY", "").strip()
            if not token:
                raise ValueError("Set WANDB_API_KEY in Molab for gateway rollout access.")
            tasks = make_prompts(step)
            before = None
            if request.get("probe"):
                progress("Checking a fixed prompt before the update")
                before = (
                    await sample_remote(
                        tasks[:1],
                        base_url=endpoint,
                        model=run.name,
                        token=token,
                        probe=True,
                    )
                )[0][0]
            progress(f"Sampling 16 answers from `{run.last_identity}`")
            started = time.monotonic()
            groups = await sample_remote(tasks, base_url=endpoint, model=run.name, token=token)
            batch = dict(tasks=tasks, groups=groups, sample_s=time.monotonic() - started)
            if (
                len(batch.get("tasks", [])) != 4
                or any(len(g) != 4 for g in batch.get("groups", []))
                or len(batch.get("groups", [])) != 4
            ):
                raise ValueError("Expected 4 prompts with 4 completions each.")
            for task, group in zip(batch["tasks"], batch["groups"], strict=True):
                if not task["prompt_ids"] or len(task["prompt_ids"]) + 128 > 1024:
                    raise ValueError("Invalid prompt length.")
                for completion in group:
                    if (
                        not completion["ids"]
                        or len(completion["ids"]) > 128
                        or len(completion["logprobs"]) != len(completion["ids"])
                    ):
                        raise ValueError("Completion tokens and log-probs must align.")
            try:
                progress("Training on the sampled token IDs")
                started = time.monotonic()
                metrics = train_step(batch)
                metrics.update(train_s=time.monotonic() - started, sample_s=batch["sample_s"])
                progress("Comparing weights and encoding the delta", metrics)
                delta, stats, delta_metrics = export_delta(
                    step, lambda stage: progress(stage, metrics)
                )
                metrics.update(delta_metrics)
            except Exception as exc:
                run.failed = True
                put_message(
                    "control/trainer-error.json",
                    run.session,
                    step=step,
                    error=type(exc).__name__,
                )
                raise
            run.step = step
            # Retain this transaction before any upload. A transient S3 failure must not retrain.
            run.pending = dict(
                step=step,
                delta=delta,
                empty=stats.is_empty,
                metrics=metrics,
                identity=run.last_identity if stats.is_empty else f"{run.name}-v{step:06d}",
                previous_identity=run.last_identity,
                upload_s=0.0,
                probe=(tasks[:1], endpoint, before) if before is not None else None,
            )
        pending = run.pending
        if not pending["empty"]:
            progress(
                f"Uploading {pending['metrics']['wire_mb']:.1f} MiB to CAIOS", pending["metrics"]
            )
            info = inspect_snapshot(
                pending["delta"], previous_identity=pending["previous_identity"]
            )
            upload_started = time.monotonic()
            try:
                upload_snapshot(
                    info,
                    bucket=cfg["bucket"],
                    path_prefix=f"{PREFIX}/hotload",
                    identity=pending["identity"],
                    s3=s3,
                )
            finally:
                pending["upload_s"] += time.monotonic() - upload_started
        pending["metrics"]["upload_s"] = pending["upload_s"]
        put_message(
            f"results/{pending['step']:06d}.json",
            run.session,
            **{
                k: pending[k] for k in ("step", "empty", "metrics", "identity", "previous_identity")
            },
        )
        progress("Waiting for the laptop to verify the serving version", pending["metrics"])
        ack = wait_message(f"acks/{pending['step']:06d}.json", pending["step"])
        if ack is None or ack.get("identity") != pending["identity"]:
            raise ValueError("Laptop did not acknowledge the expected served identity.")
        if pending["probe"] is not None:
            progress("Checking the fixed prompt after the update", pending["metrics"])
            tasks, endpoint, before = pending["probe"]
            token = os.environ.get("WANDB_API_KEY", "").strip()
            started = time.monotonic()
            after = (
                await sample_remote(
                    tasks, base_url=endpoint, model=run.name, token=token, probe=True
                )
            )[0][0]
            pending["metrics"].update(
                probe_s=time.monotonic() - started,
                probe_tokens=len(after["ids"]),
                same_tokens=before["ids"] == after["ids"],
                first_logprob_before=before["logprobs"][0],
                first_logprob_after=after["logprobs"][0],
            )
            put_message(
                "control/probe.json",
                run.session,
                step=pending["step"],
                identity=pending["identity"],
            )
        if not pending["empty"]:
            run.deltas.append(pending["delta"] / "delta.safetensors")
        run.last_identity = pending["identity"]
        metrics = pending["metrics"]
        for key in ("hotload_s", "step_s"):
            value = ack.get("metrics", {}).get(key)
            if isinstance(value, (int, float)) and 0 <= value < 86400:
                metrics[key] = value
        run.pending = None
        return metrics

    return (process_request,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Try it · Inspect a real rollout prompt

    The prompt includes token IDs, not just text. Exact token IDs and per-token log-probabilities
    let the trainer compare its policy with the policy that sampled the answers.
    After loading the model, set `prompt_seed = 1` and run the cell. Try seed 2 to get a
    different prompt. This cell builds prompts using the model's tokenizer.
    """)
    return


@app.cell
def _(make_prompts, mo):
    # Try it: set 1 after loading the model. Then try 2 for a different problem.
    prompt_seed = 0
    mo.stop(prompt_seed == 0, mo.md("Load the model, then set `prompt_seed = 1`."))
    example_task = make_prompts(prompt_seed)[0]
    mo.md(
        f"**Prompt:** {example_task['question']}\n\n"
        f"**Target:** {example_task['answer']} · "
        f"**Prompt tokens:** {len(example_task['prompt_ids'])}"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Try it · Score a sample answer

    This is the reward function used by the training loop. It reads the last number inside
    `\boxed{}` and compares it with the expected answer. Predict the score, then run the
    cell. Try changing the number or removing the box. This exercise sends no requests.
    """)
    return


@app.cell
def _(re):
    def reward(text, answer, token_count):
        found = re.findall(r"\\boxed\{\s*([0-9,]+)\s*\}", text)
        correct = bool(found) and found[-1].replace(",", "") == str(answer)
        return float(correct) + 0.05 * bool(found) - 0.001 * token_count

    # Try it: change the box, then increase the response length.
    sample_answer = r"The result is \boxed{42}."
    print("Reward", reward(sample_answer, answer=42, token_count=12))
    return (reward,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What does the laptop do after an upload?

    Read this small part of the laptop program. It runs there because these are management
    API calls that need the CoreWeave platform key. It does not run in this notebook.

    ```python
    # Laptop: identity names the uploaded snapshot; previous_identity names its base.
    hot_load = loader.trigger(identity, previous_identity=previous_identity)
    loader.wait(hot_load.id)
    loader.verify_served(hot_load.id, identity)
    # Only now: send the acknowledgment that allows Molab to advance.
    ```

    `loader` is a cwtrain `HotLoader` connected to the deployment. Trigger asks for the load;
    wait checks request progress; verify checks the replicas' actual serving identities.
    The real program also resets the prompt cache for a changed model. Open
    `hotload_laptop.py` to follow resource creation, the step loop, and cleanup.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Read one iteration, then run it

    1. Ask four questions. Collect four answers per question, capped at 128 tokens each.
    2. Give one point for a correct answer, add 0.05 for a boxed number and subtract 0.001
       per generated token.
    3. Subtract each group's mean reward. Weight the response token losses by these advantages
       and divide their sum by the total response token count. Use the original token IDs.
    4. Compare each tensor with the last served weights, compress its XOR and verify the result.
    5. Upload the delta and wait for the laptop to verify the serving version.
       On the final step, repeat a fixed prompt before and after the update. Identical text
       can still have different token probabilities.

    If all rewards within every group are equal, all advantages are zero and the optimizer
    update is skipped. An empty delta needs no hot-load. A zero loss alone does not prove
    that training succeeded: check reward and the `trained` field in the metric table too.

    **Predict first:** should each step upload the full model again? Should it sample again
    as soon as the upload ends? Use the two opening experiments to explain your answers.

    Read the cell below. `process_request()` waits for a request from the laptop, runs one
    training step, and returns its metrics after the laptop checks the new serving version.
    Before the first rollout, the notebook can sit at zero while the laptop creates the
    deployment and verifies the starting weights. Check the laptop terminal for setup errors.

    ### Training progress

    **Try it.** Set `target_step = 1` and run the cell. Watch the charts below it.
    An orange point shows the latest batch while the weights are checked and uploaded.
    It turns blue when the step is complete and the laptop has verified the serving version.
    Compare it with the laptop log. Then increase the target one step at a time or run all
    remaining steps together.
    The target is the total number of steps to finish. Match the final target to the laptop's
    `--steps` argument. To retry an interrupted upload, run the cell with the same target.
    """)
    return


@app.cell
async def _(mo, os, process_request, run, training_panel, wandb_tracker):
    # Try it: set 1 first. For a longer run, increase this up to the configured step count.
    target_step = 0
    mo.stop(target_step == 0, mo.md("Set `target_step = 1` to run the first training step."))
    if type(target_step) is not int or not 1 <= target_step <= 10:
        raise ValueError("Set target_step to a whole number from 1 to 10.")
    mo.stop(
        not run.bootstrapped,
        mo.callout("Upload the base model and chain root first.", kind="warn"),
    )
    mo.stop(
        not os.environ.get("WANDB_API_KEY", "").strip(),
        mo.callout("Set WANDB_API_KEY in Molab for gateway access.", kind="warn"),
    )

    def _progress(stage, pending=None):
        # Send output from this cell. Other cells can wait until the whole loop returns.
        try:
            mo.output.replace(training_panel(run.history, target_step, stage, pending))
        except Exception as _error:
            print(f"{stage} · Chart unavailable ({type(_error).__name__})", flush=True)
            if pending is not None:
                print(
                    f"Loss {pending['loss']:.5f} · Mean reward {pending['reward']:.5f}", flush=True
                )

    if len(run.history) >= target_step:
        _progress(f"Serving `{run.last_identity}`")
    for _ in range(len(run.history), target_step):
        _metrics = await process_request(_progress)
        if _metrics is None:
            _progress("The laptop has finished this run")
            break
        run.history[run.step] = _metrics
        _progress(f"Serving `{run.last_identity}`")
        if wandb_tracker is not None:
            wandb_tracker.log_step(
                run.step,
                run.last_identity,
                _metrics,
                empty=_metrics["tensors_changed"] == 0,
            )
    verified_history = run.history.copy()
    return (verified_history,)


@app.cell(hide_code=True)
def _(alt, mo, verified_history):
    import pandas as pd

    mo.stop(not verified_history)
    _history = pd.DataFrame([{"step": s, **m} for s, m in sorted(verified_history.items())])
    _charts = []
    for _metric, _title in [
        ("grad_norm", "Gradient norm"),
        ("logprob_gap", "Trainer versus engine log-probability gap"),
    ]:
        if _metric in _history and _history[_metric].notna().any():
            _charts.append(
                alt.Chart(_history[["step", _metric]])
                .mark_line(point=True)
                .encode(
                    x=alt.X("step:O", title="Training step"),
                    y=alt.Y(f"{_metric}:Q", title=_title, scale=alt.Scale(zero=False)),
                    tooltip=["step:O", alt.Tooltip(f"{_metric}:Q", title=_title)],
                )
                .properties(title=_title, width=560, height=180)
            )
    _phases = ["sample_s", "train_s", "delta_s", "verify_s", "upload_s", "hotload_s"]
    _details = [
        alt.Chart(
            _history.melt("step", ["changed_mb", "wire_mb"], var_name="size", value_name="MiB")
        )
        .mark_bar()
        .encode(x="step:O", xOffset="size:N", y="MiB:Q", color="size:N")
        .properties(title="Verified delta size", width=560, height=180),
        alt.Chart(
            _history.melt(
                "step",
                [p for p in _phases if p in _history],
                var_name="stage",
                value_name="seconds",
            )
        )
        .mark_bar()
        .encode(x="step:O", y="seconds:Q", color="stage:N")
        .properties(title="Seconds per stage", width=560, height=180),
    ]
    mo.accordion(
        {
            **({"Gradient and log-probability diagnostics": mo.vstack(_charts)} if _charts else {}),
            "Weight sync and timing details": mo.vstack(_details),
            "Step metrics": mo.ui.table(_history.round(5), selection=None),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo, verified_history):
    _observed = verified_history
    mo.stop(not _observed)
    _last_step = max(_observed)
    _last = _observed[_last_step]
    mo.md(f"""
    ### Pause and explain step {_last_step}

    Your measured loss is **{_last["loss"]:.4f}** and mean reward is **{_last["reward"]:.3f}**.
    The optimizer update was **{"applied" if _last.get("trained") else "skipped"}**.

    - Open **Step metrics** in Training progress. Did the model update when you expected it to?
    - Compare the changed-weight size with the uploaded delta size. Is compression useful here?
    - Compare the served identity in the laptop log with this step.
    - Did training or exporting take longer? Add the encode and verify times to get export time.
    - On the last step, compare the two first-token log probabilities in **Step metrics**.
      A changed probability shows the model scored the prompt differently. It cannot establish
      a gain in accuracy.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Finish the experiment

    You have now connected a familiar RL trainer to a separate inference service.
    Before leaving, explain the loop in your own words: **upload → trigger → wait → verify**.
    Which step would be missing if you only copied files to S3?

    If you started W&B logging, set `finish_wandb = True` and run the cell below to save the
    metric table and finish the run. Reset the flag before opening another W&B run.
    When you are done, stop the Molab GPU in the Compute menu.


    The laptop driver deletes the deployment and any gateway it created when it exits, including
    on failure. Molab never creates or deletes Dedicated Inference resources. If the laptop process
    was killed, run its `--cleanup` command using the saved local state. Uploaded run data remains
    in CAIOS for inspection. Remove the run prefix when you no longer need those files.
    """)
    return


@app.cell
def _(mo, wandb_tracker):
    finish_wandb = False
    mo.stop(not finish_wandb or wandb_tracker is None)
    wandb_tracker.finish(0)
    mo.md("W&B run finished.")
    return


if __name__ == "__main__":
    app.run()
