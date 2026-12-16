# Can Nemotron finish in three turns?

[![Open in Molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/coreweave/inference-cookbook/blob/bbc4c7b93f9f353fb529a7f051295fa3025ac982/workshops/agent-harness/nemotron_harness.py)

Click **Open in Molab**, then **Fork** to save an editable copy in your workspace.

A 30-minute AI engineering workshop. Run [Nemotron 3.5 Lightning on Forge Serverless](https://forge.coreweave.com/wandb/inference/coreweave/cw_nvidia_Nemotron-3.5-Lightning-30B-A3B)
and change the harness around it. The fictional pages, grader and charts run on CPU.
No Dedicated Inference deployment, model download or search API is needed.

## Before class

1. Open your copy and keep GPU set to **None**. If the preview is unavailable,
   download [nemotron_harness.py](nemotron_harness.py) and use **Import notebook** in [Molab](https://molab.marimo.io/).
2. For live inference, each student needs a [Forge key](https://forge.coreweave.com/authorize)
   and inference quota. Set `WANDB_API_KEY` privately in the runtime or use the
   masked field below the live code cell. Press Enter before clicking **Run agent**. Never put a key in
   notebook code, outputs or a shared file. Clear the field and shut down the kernel before handing over a session.
3. Run all cells. Only **Run agent** sends metered requests, up to three per click.
   Start with Nightjar and **Clean 640** with the reminder on. Check the action,
   usage and exact messages. Changing the controls clears the old live result.
4. If a key is missing, the service times out or quota runs out, select
   **Replay · Forge**. It requires no credentials. **Replay · original GPU** has
   the earlier NVFP4 runs. Both work offline after package installation.
   A failed API request earns no grade and never silently becomes a replay.

For a local editor with Python 3.12 and [uv](https://docs.astral.sh/uv/), run
from this directory. Cache the dependencies before class.

```sh
uvx --python 3.12 marimo@0.26.1 edit --sandbox nemotron_harness.py
```

## Teaching plan

| Minutes | Experiment | Ask the room |
| --- | --- | --- |
| 0–4 | Trace the diagram. Each OPEN and SUBMIT spends one turn. | How many pages can the agent receive and still submit? Two. |
| 4–9 | With the reminder on, run Nightjar at Full 640, then Full 1024. | Why is B missing? The next prompt needs about 817 tokens. Rejected prompts are excluded from billed usage. |
| 9–14 | Compare First 640 and Clean 640. In Clean, change `keep_block` to `return True`, run the cell and click **Run agent**. Restore `return tag == "article"`. | Both short bulletins cost 82 tokens. Where did the correction go? Keeping all blocks brings the cutoff back. |
| 14–17 | Disable the reminder with Clean. Then try Moonfern at First 640 with the reminder on. Edit `reminder_text`, rerun the cell and ask Forge again. | Did the final turn buy evidence or a submission? A cue is no guarantee. Compare both recordings. |
| 17–21 | Switch on the weak reward. Change `submitted` to `city_ok` in `reward`. | Why does First with the reminder get five points for zero correct cities? What would a correct guess with a bad citation earn? |
| 21–27 | On Nightjar, enable the section 3 filter, drop the end marker, restore it, then move the venues to a footer. Try `return tag != "navigation"` in section 1. | The simulated total falls from 849 to 599 including a 32-token reserve. Can a smaller message still be invalid? |
| 27–30 | Propose a paired study of one Environment v2 idea on a long search. | Hold questions, pages, decoding, model and grader fixed. Track both cutoffs, submissions, accuracy and tool calls. |

## What the Forge sweep measured

On December 16, 2026 we ran one episode per event and setting from a local CPU
client against `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B`. Temperature was
zero, thinking was requested off and actions were capped at 32 tokens.
The 48 episodes used 132 chat calls, 40,336 input tokens and 603 output tokens.
Median episode time was 0.835 seconds with three concurrent workers. Classroom latency may vary.

| Page and limit | Reminder | Received host entry | Submitted | Correct with evidence |
| --- | --- | ---: | ---: | ---: |
| Full 640 | Off / on, each | 0/6 | 0/6 | 0/6 |
| Full 1024 | Off | 6/6 | 0/6 | 0/6 |
| Full 1024 | On | 6/6 | 6/6 | 6/6 |
| First 640 | Off | 0/6 | 0/6 | 0/6 |
| First 640 | On | 0/6 | 5/6 | 0/6 |
| Clean 640 | Off | 6/6 | 0/6 | 0/6 |
| Clean 640 | On | 6/6 | 6/6 | 6/6 |

Moonfern requested C despite the reminder on First 640. The original GPU run
submitted Leeds. Both scored zero. Riverglass submitted Lyon on Forge and Paris
on the GPU. Compare the failures without attributing the difference to precision.
The same six page layouts cannot establish [BrowseComp](https://openai.com/index/browsecomp/)
gains or reproduce the [post-training study](https://coreweave.com/blog/post-training-at-the-frontier).

The charts and JSON download use the saved Forge sweep. Live results are separate.
Each `usage` pair holds Forge input and output tokens for one call. The harness
estimates whether the next message fits using precomputed page sizes, a 15-token
wrapper and a 12-token default cue. For unfamiliar text it counts UTF-8 bytes
conservatively. The context caps are classroom rules. Forge receives unchanged
assistant strings. Section 3 separately simulates exact token history using the
original GPU protocol, with full A and only B filtered.

## Verify locally without inference

```sh
uvx --python 3.12 marimo@0.26.1 check --strict nemotron_harness.py
uv run --python 3.12 --with marimo==0.26.1 --with altair==6.4.0 python -m unittest discover -v
```
