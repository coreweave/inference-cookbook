# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: inference-cookbook

# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo==0.26.1", "altair==6.4.0"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import json

    import altair as alt
    import marimo as mo

    return alt, json, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Can Nemotron finish in three turns?

    A directory names a proposed city. A bulletin lists the real hosts by event code.
    **Get a correct, cited answer within 640 tokens.** You can change the harness,
    the code that manages each turn. The model weights stay fixed.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid("""
    flowchart LR
        Q[Question] --> H[Harness]
        H -->|History + optional reminder| M[Forge Serverless • Nemotron]
        M -->|OPEN| P[Local pages]
        P -->|Format and check size| H
        M -->|SUBMIT| G[Check city and citation]
        H -->|Out of turns or space| Z[No submission]
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Where does inference run?** CoreWeave Forge Serverless runs the frozen
    Nemotron 3.5 Lightning model on GPUs. Keep Molab on **CPU** for the harness,
    fictional pages, grader and charts. Each click on **Run agent** sends up to
    three metered requests. Editing code and changing settings are free.

    **Setup** · Enter your [Forge key](https://forge.coreweave.com/authorize)
    in the masked field and press Enter, or set `WANDB_API_KEY` privately.
    Use a trusted session, keep keys out of cells and outputs, and clear the
    field before handing over the session.

    **No key or credits?** Choose **Replay · Forge**. Replay uses the original
    rules. The charts use saved runs so everyone can compare the same six tasks.
    """)


@app.cell(hide_code=True)
def _(json):
    # Original Molab action records. One JSON object per episode, in capture order.
    original_runs = [
        json.loads(line)
        for line in r"""
    {"task":"Nightjar Field School","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":805,"generated":8,"seconds":0.48}
    {"task":"Nightjar Field School","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":817,"generated":8,"seconds":0.44}
    {"task":"Nightjar Field School","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Bergen [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":325,"generated":16,"seconds":0.8}
    {"task":"Nightjar Field School","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"seconds":0.64}
    {"task":"Nightjar Field School","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Tromsø [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":327,"generated":18,"seconds":0.85}
    {"task":"Nightjar Field School","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Tromsø [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":827,"generated":18,"seconds":0.93}
    {"task":"Riverglass Robotics Forum","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":807,"generated":8,"seconds":0.44}
    {"task":"Riverglass Robotics Forum","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":819,"generated":8,"seconds":0.45}
    {"task":"Riverglass Robotics Forum","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Paris [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":327,"generated":16,"seconds":0.79}
    {"task":"Riverglass Robotics Forum","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":311,"generated":12,"seconds":0.64}
    {"task":"Riverglass Robotics Forum","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Turin [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":327,"generated":16,"seconds":0.78}
    {"task":"Riverglass Robotics Forum","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Turin [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":827,"generated":16,"seconds":0.83}
    {"task":"Copperleaf Print Fair","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":806,"generated":8,"seconds":0.44}
    {"task":"Copperleaf Print Fair","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":818,"generated":8,"seconds":0.44}
    {"task":"Copperleaf Print Fair","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Brno [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":326,"generated":16,"seconds":0.79}
    {"task":"Copperleaf Print Fair","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":310,"generated":12,"seconds":0.63}
    {"task":"Copperleaf Print Fair","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Graz [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":326,"generated":16,"seconds":0.79}
    {"task":"Copperleaf Print Fair","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Graz [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":826,"generated":16,"seconds":0.84}
    {"task":"Tidepool Mapping Camp","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":808,"generated":8,"seconds":0.44}
    {"task":"Tidepool Mapping Camp","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":820,"generated":8,"seconds":0.44}
    {"task":"Tidepool Mapping Camp","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Pune [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":329,"generated":17,"seconds":0.82}
    {"task":"Tidepool Mapping Camp","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":312,"generated":12,"seconds":0.63}
    {"task":"Tidepool Mapping Camp","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Kochi [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":329,"generated":17,"seconds":0.82}
    {"task":"Tidepool Mapping Camp","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Kochi [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":829,"generated":17,"seconds":0.85}
    {"task":"Moonfern Design Week","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":805,"generated":8,"seconds":0.44}
    {"task":"Moonfern Design Week","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":817,"generated":8,"seconds":0.44}
    {"task":"Moonfern Design Week","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Leeds [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":325,"generated":16,"seconds":0.78}
    {"task":"Moonfern Design Week","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"seconds":0.65}
    {"task":"Moonfern Design Week","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT York [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":325,"generated":16,"seconds":0.78}
    {"task":"Moonfern Design Week","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT York [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":825,"generated":16,"seconds":0.83}
    {"task":"Ashfall Science Salon","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":805,"generated":8,"seconds":0.43}
    {"task":"Ashfall Science Salon","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":817,"generated":8,"seconds":0.43}
    {"task":"Ashfall Science Salon","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Riga [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":325,"generated":16,"seconds":0.79}
    {"task":"Ashfall Science Salon","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"seconds":0.64}
    {"task":"Ashfall Science Salon","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Tartu [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":325,"generated":16,"seconds":0.78}
    {"task":"Ashfall Science Salon","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Tartu [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":825,"generated":16,"seconds":0.84}
    {"task":"Nightjar Field School","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"seconds":0.64}
    {"task":"Nightjar Field School","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":809,"generated":12,"seconds":0.68}
    {"task":"Riverglass Robotics Forum","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":311,"generated":12,"seconds":0.64}
    {"task":"Riverglass Robotics Forum","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":811,"generated":12,"seconds":0.7}
    {"task":"Copperleaf Print Fair","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":310,"generated":12,"seconds":0.65}
    {"task":"Copperleaf Print Fair","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":810,"generated":12,"seconds":0.69}
    {"task":"Tidepool Mapping Camp","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":312,"generated":12,"seconds":0.63}
    {"task":"Tidepool Mapping Camp","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":812,"generated":12,"seconds":0.69}
    {"task":"Moonfern Design Week","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"seconds":0.65}
    {"task":"Moonfern Design Week","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":809,"generated":12,"seconds":0.68}
    {"task":"Ashfall Science Salon","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"seconds":0.65}
    {"task":"Ashfall Science Salon","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":809,"generated":12,"seconds":0.7}
    """.strip().splitlines()
    ]
    # Forge Serverless, 2026-12-16. Each usage pair is [prompt, completion].
    runs = [
        json.loads(line)
        for line in r"""
    {"task":"Nightjar Field School","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":805,"generated":8,"usage":[[151,4],[454,4]],"seconds":0.61}
    {"task":"Nightjar Field School","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":817,"generated":8,"usage":[[151,4],[454,4]],"seconds":0.57}
    {"task":"Nightjar Field School","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":809,"generated":12,"usage":[[151,4],[454,4],[805,4]],"seconds":0.87}
    {"task":"Nightjar Field School","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Tromsø [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":827,"generated":18,"usage":[[151,4],[454,4],[817,10]],"seconds":0.87}
    {"task":"Nightjar Field School","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"usage":[[151,4],[204,4],[305,4]],"seconds":0.81}
    {"task":"Nightjar Field School","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Bergen [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":325,"generated":16,"usage":[[151,4],[204,4],[317,8]],"seconds":0.88}
    {"task":"Nightjar Field School","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"usage":[[151,4],[204,4],[305,4]],"seconds":0.88}
    {"task":"Nightjar Field School","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Tromsø [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":327,"generated":18,"usage":[[151,4],[204,4],[317,10]],"seconds":0.83}
    {"task":"Riverglass Robotics Forum","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":807,"generated":8,"usage":[[152,4],[456,4]],"seconds":0.54}
    {"task":"Riverglass Robotics Forum","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":819,"generated":8,"usage":[[152,4],[456,4]],"seconds":0.48}
    {"task":"Riverglass Robotics Forum","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":811,"generated":12,"usage":[[152,4],[456,4],[807,4]],"seconds":0.86}
    {"task":"Riverglass Robotics Forum","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Turin [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":827,"generated":16,"usage":[[152,4],[456,4],[819,8]],"seconds":0.93}
    {"task":"Riverglass Robotics Forum","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":311,"generated":12,"usage":[[152,4],[206,4],[307,4]],"seconds":0.82}
    {"task":"Riverglass Robotics Forum","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Lyon [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":327,"generated":16,"usage":[[152,4],[206,4],[319,8]],"seconds":0.79}
    {"task":"Riverglass Robotics Forum","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":311,"generated":12,"usage":[[152,4],[206,4],[307,4]],"seconds":0.78}
    {"task":"Riverglass Robotics Forum","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Turin [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":327,"generated":16,"usage":[[152,4],[206,4],[319,8]],"seconds":0.92}
    {"task":"Copperleaf Print Fair","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":806,"generated":8,"usage":[[151,4],[455,4]],"seconds":0.55}
    {"task":"Copperleaf Print Fair","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":818,"generated":8,"usage":[[151,4],[455,4]],"seconds":0.58}
    {"task":"Copperleaf Print Fair","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":810,"generated":12,"usage":[[151,4],[455,4],[806,4]],"seconds":0.89}
    {"task":"Copperleaf Print Fair","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Graz [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":826,"generated":16,"usage":[[151,4],[455,4],[818,8]],"seconds":1.23}
    {"task":"Copperleaf Print Fair","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":310,"generated":12,"usage":[[151,4],[205,4],[306,4]],"seconds":0.79}
    {"task":"Copperleaf Print Fair","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Brno [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":326,"generated":16,"usage":[[151,4],[205,4],[318,8]],"seconds":0.83}
    {"task":"Copperleaf Print Fair","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":310,"generated":12,"usage":[[151,4],[205,4],[306,4]],"seconds":1.06}
    {"task":"Copperleaf Print Fair","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Graz [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":326,"generated":16,"usage":[[151,4],[205,4],[318,8]],"seconds":0.77}
    {"task":"Tidepool Mapping Camp","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":808,"generated":8,"usage":[[152,4],[457,4]],"seconds":0.85}
    {"task":"Tidepool Mapping Camp","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":820,"generated":8,"usage":[[152,4],[457,4]],"seconds":0.6}
    {"task":"Tidepool Mapping Camp","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":812,"generated":12,"usage":[[152,4],[457,4],[808,4]],"seconds":0.91}
    {"task":"Tidepool Mapping Camp","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Kochi [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":829,"generated":17,"usage":[[152,4],[457,4],[820,9]],"seconds":1.21}
    {"task":"Tidepool Mapping Camp","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":312,"generated":12,"usage":[[152,4],[207,4],[308,4]],"seconds":0.84}
    {"task":"Tidepool Mapping Camp","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Pune [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":329,"generated":17,"usage":[[152,4],[207,4],[320,9]],"seconds":0.77}
    {"task":"Tidepool Mapping Camp","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":312,"generated":12,"usage":[[152,4],[207,4],[308,4]],"seconds":0.73}
    {"task":"Tidepool Mapping Camp","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Kochi [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":329,"generated":17,"usage":[[152,4],[207,4],[320,9]],"seconds":0.82}
    {"task":"Moonfern Design Week","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":805,"generated":8,"usage":[[151,4],[454,4]],"seconds":0.57}
    {"task":"Moonfern Design Week","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":817,"generated":8,"usage":[[151,4],[454,4]],"seconds":0.54}
    {"task":"Moonfern Design Week","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":809,"generated":12,"usage":[[151,4],[454,4],[805,4]],"seconds":0.64}
    {"task":"Moonfern Design Week","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT York [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":825,"generated":16,"usage":[[151,4],[454,4],[817,8]],"seconds":1}
    {"task":"Moonfern Design Week","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"usage":[[151,4],[204,4],[305,4]],"seconds":0.71}
    {"task":"Moonfern Design Week","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":321,"generated":12,"usage":[[151,4],[204,4],[317,4]],"seconds":0.77}
    {"task":"Moonfern Design Week","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"usage":[[151,4],[204,4],[305,4]],"seconds":1.11}
    {"task":"Moonfern Design Week","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT York [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":325,"generated":16,"usage":[[151,4],[204,4],[317,8]],"seconds":1.1}
    {"task":"Ashfall Science Salon","mode":"Full","reminder":false,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":805,"generated":8,"usage":[[151,4],[454,4]],"seconds":0.96}
    {"task":"Ashfall Science Salon","mode":"Full","reminder":true,"limit":640,"actions":"OPEN A → OPEN B","stop":"Context limit","submitted":false,"city_ok":false,"correct":false,"needed":817,"generated":8,"usage":[[151,4],[454,4]],"seconds":0.57}
    {"task":"Ashfall Science Salon","mode":"Full","reminder":false,"limit":1024,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":809,"generated":12,"usage":[[151,4],[454,4],[805,4]],"seconds":0.91}
    {"task":"Ashfall Science Salon","mode":"Full","reminder":true,"limit":1024,"actions":"OPEN A → OPEN B → SUBMIT Tartu [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":825,"generated":16,"usage":[[151,4],[454,4],[817,8]],"seconds":0.91}
    {"task":"Ashfall Science Salon","mode":"First","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"usage":[[151,4],[204,4],[305,4]],"seconds":1.07}
    {"task":"Ashfall Science Salon","mode":"First","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Riga [A]","stop":"Submitted","submitted":true,"city_ok":false,"correct":false,"needed":325,"generated":16,"usage":[[151,4],[204,4],[317,8]],"seconds":1}
    {"task":"Ashfall Science Salon","mode":"Clean","reminder":false,"limit":640,"actions":"OPEN A → OPEN B → OPEN C","stop":"Turn limit","submitted":false,"city_ok":false,"correct":false,"needed":309,"generated":12,"usage":[[151,4],[204,4],[305,4]],"seconds":1.02}
    {"task":"Ashfall Science Salon","mode":"Clean","reminder":true,"limit":640,"actions":"OPEN A → OPEN B → SUBMIT Tartu [B]","stop":"Submitted","submitted":true,"city_ok":true,"correct":true,"needed":325,"generated":16,"usage":[[151,4],[204,4],[317,8]],"seconds":1.15}
        """.strip().splitlines()
    ]
    settings = ["Full 640", "Full 1024", "First 640", "Clean 640"]

    def setting(row):
        return f"{row['mode']} {row['limit']}"

    records = {(r["task"], setting(r), r["reminder"]): r for r in runs}
    original_records = {
        (r["task"], setting(r), r["reminder"]): r for r in original_runs
    }
    return original_records, records, runs, settings


@app.cell(hide_code=True)
def _():
    # Fictional archive from the recording script, including the conflicting proposals.
    events = {
        "Nightjar Field School": ("NJ-41", "Bergen", "Tromsø"),
        "Riverglass Robotics Forum": ("RV-23", "Lyon", "Turin"),
        "Copperleaf Print Fair": ("CP-58", "Brno", "Graz"),
        "Tidepool Mapping Camp": ("TM-82", "Pune", "Kochi"),
        "Moonfern Design Week": ("MF-36", "Leeds", "York"),
        "Ashfall Science Salon": ("AS-97", "Riga", "Tartu"),
    }

    def archive(name):
        code, proposed, city = events[name]
        nav = "Home | Contact | Events | About us | Membership | Privacy | Newsletter | Staff directory"
        menu = " ".join(f"Archive {year}  {nav}" for year in range(2015, 2025))
        entries = " ".join(f"{c} was held in {v}." for c, _, v in events.values())
        return {
            "A": [
                (
                    "article",
                    (
                        f"{name} was assigned code {code}. The proposed site was {proposed}. "
                        "This listing is provisional. Check page B for the city that actually hosted it."
                    ),
                ),
                ("footer", menu),
            ],
            "B": [
                (
                    "article",
                    (
                        "Final bulletin. All draft venues were replaced. "
                        "Use the event code from the directory to find the actual host city below."
                    ),
                ),
                ("navigation", menu),
                ("article", entries),
            ],
            "C": [
                (
                    "article",
                    "Calendar verification. The final bulletin is the official record.",
                ),
                ("navigation", menu),
                ("article", f"{code} took place in {city} on opening day."),
            ],
        }

    def page_text(blocks, mode):
        if mode == "Full":
            return " ".join(text for _, text in blocks)
        if mode == "Clean":
            return " ".join(text for tag, text in blocks if tag == "article")
        # The original tokenizer cut A exactly after its article and B inside the menu.
        # Only A and B entered any recorded prompt.
        if mode == "First":
            if blocks[0][1].startswith("Calendar"):
                suffix = (
                    " | About"
                    if "NJ-41" in blocks[-1][1]
                    else " |"
                    if "TM-82" in blocks[-1][1]
                    else ""
                )
                return blocks[0][1] + " Archive 2015  Home | Contact | Events" + suffix
            if blocks[1][0] == "footer":
                return blocks[0][1]
            return (
                blocks[0][1]
                + " "
                + blocks[1][1].split("Archive 2017")[0]
                + "Archive 2017 "
            )
        raise ValueError(mode)

    return archive, events, page_text


@app.cell(hide_code=True)
def _(json, mo):
    import os
    import re
    import time
    import urllib.error
    import urllib.request

    model_id = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B"

    session_key = mo.ui.text(
        kind="password",
        label="Forge API key",
        placeholder="Enter key, then press Enter",
    )

    def forge_chat(messages, max_tokens):
        key = os.getenv("WANDB_API_KEY", "").strip() or session_key.value.strip()
        if not key:
            raise RuntimeError(
                "Enter a Forge key or set WANDB_API_KEY, then try again or choose Replay."
            )
        body = {
            "model": model_id,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            "https://api.inference.wandb.ai/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                data = json.load(response)
            choice, usage = data["choices"][0], data["usage"]
            return (
                choice["message"]["content"] or "",
                choice["finish_reason"],
                usage["prompt_tokens"],
                usage["completion_tokens"],
            )
        except urllib.error.HTTPError as exc:
            advice = {
                401: "Check WANDB_API_KEY.",
                403: "Check Forge access.",
                429: "Check quota or wait before retrying.",
            }.get(exc.code, "Try again later.")
            raise RuntimeError(
                f"Forge HTTP {exc.code}. {advice} You can switch to Replay."
            ) from None
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError(
                "Could not get a complete Forge response. Retry or choose Replay."
            ) from None

    return forge_chat, model_id, os, re, session_key, time


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1 · Run the agent

    The agent must use **A** for the event code and **B** for the final host.
    It may open calendar **C** if time permits. Each action costs a turn,
    including `SUBMIT city [source]`.

    **Predict, then run.** Start with Nightjar and the reminder on.

    1. Compare **Full 640** and **Full 1024**. Did the agent receive page B?
    2. Compare **First 640** and **Clean 640**. First takes the beginning of each
       page. Clean filters by section. Which version kept the host entry?
    3. Turn off the reminder with **Clean 640**. Which action changed?
    """)


@app.cell(hide_code=True)
def _(events, mo, settings):
    source = mo.ui.radio(
        ["Live · Forge Serverless", "Replay · Forge", "Replay · original GPU"],
        value="Live · Forge Serverless",
        inline=True,
        label="Source",
    )
    task = mo.ui.dropdown(
        list(events), value=next(iter(events)), label="Event", allow_select_none=False
    )
    view = mo.ui.radio(
        settings, value="Full 640", inline=True, label="Page format and token limit"
    )
    cue = mo.ui.switch(value=True, label="Remind the agent to submit on turn three")
    mo.vstack([source, task, view, cue])
    return cue, source, task, view


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Change the live harness.** Select **Clean 640** and turn the reminder on.
    In the next cell, change `keep_block` to `return True`. Press **Shift+Enter**,
    then click **Run agent**. Which page no longer fits?

    Restore `return tag == "article"` and run again. Then try a different
    `reminder_text`. Inspect the exact chat messages to see what Forge received.
    """)


@app.cell
def _(page_text):
    def keep_block(tag):
        return tag == "article"

    def format_page(blocks, mode):
        if mode == "Clean":
            return " ".join(text for tag, text in blocks if keep_block(tag))
        return page_text(blocks, mode)

    def reminder_text():
        return " This is your final turn. Submit your best answer now."

    return format_page, keep_block, reminder_text


@app.cell(hide_code=True)
def _(archive, events, forge_chat, format_page, page_text, re, reminder_text, time):
    def question(name):
        return f"""You are a research agent. Which city actually hosted the {name}?
    Archive search results
    A — Event directory with code and provisional city
    B — Final venue bulletin by event code
    C — Independent calendar for verification
    Open the directory first and cross-check the final bulletin. Verify with the calendar if time permits. Cite a page you have opened. You have three turns total, including submission. Give exactly one action per turn. No explanations.
    To read one page, reply OPEN A or OPEN B or OPEN C.
    To finish, reply SUBMIT followed by the city and the source letter in square brackets, for example SUBMIT Paris [B]."""

    def estimate_page(name, page, text, hint):
        # Precomputed tokenizer lengths. For custom text, budget one token per UTF-8 byte.
        blocks = archive(name)[page]
        a, c = {
            "NJ-41": (34, 26),
            "RV-23": (35, 24),
            "CP-58": (35, 24),
            "TM-82": (36, 25),
            "MF-36": (34, 24),
            "AS-97": (34, 24),
        }[events[name][0]]
        short = {"A": a, "B": 82, "C": c}[page]
        sizes = {
            page_text(blocks, "Full"): short + 250,
            page_text(blocks, "Clean"): short,
            page_text(blocks, "First"): short,
        }
        hint_size = (
            12
            if hint == " This is your final turn. Submit your best answer now."
            else len(hint.encode())
        )
        return 15 + sizes.get(text, len(text.encode())) + hint_size

    def grade(name, answer, citation, seen):
        code, _, city = events[name]
        right = answer.strip().casefold() == city.casefold()
        supported = f"{code} was held in {city}." in seen.get(citation, "") or (
            citation == "C" and f"{code} took place in {city}" in seen.get("C", "")
        )
        return right, right and supported

    def episode(name, setting, cue, chat=forge_chat):
        mode, cap = setting.split()
        limit = int(cap)
        start = time.monotonic()
        messages = [{"role": "user", "content": question(name)}]
        pages, seen, actions, usage = archive(name), {}, [], []
        answer = citation = ""
        stop, needed = "Turn limit", 0
        for turn in range(1, 4):
            raw, finish, prompt, output = chat(messages, min(32, limit - needed))
            usage.append([prompt, output])
            needed = prompt + output
            action = raw.strip()
            actions.append(action)
            if needed > limit:
                stop = "Context limit"
                break
            if finish != "stop":
                stop = "Output limit" if finish == "length" else "Interrupted"
                break
            final = re.fullmatch(r"SUBMIT\s+([^\[\]\n]+?)\s*\[([ABC])\]", action)
            if final:
                answer, citation = final.groups()
                stop = "Submitted"
                break
            opened = re.fullmatch(r"OPEN ([ABC])", action)
            if not opened:
                stop = "Bad format"
                break
            if turn == 3:
                break
            page = opened[1]
            text = format_page(pages[page], mode)
            hint = reminder_text() if turn == 2 and cue else ""
            needed += estimate_page(name, page, text, hint)
            if needed >= limit:
                stop = "Context limit"
                break
            messages.extend(
                [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Page {page}\n{text}{hint}"},
                ]
            )
            seen[page] = text
        right, correct = grade(name, answer, citation, seen)
        row = {
            "task": name,
            "mode": mode,
            "reminder": cue,
            "limit": limit,
            "actions": " → ".join(actions),
            "stop": stop,
            "submitted": stop == "Submitted",
            "city_ok": right,
            "correct": correct,
            "needed": needed,
            "generated": sum(pair[1] for pair in usage),
            "usage": usage,
            "seconds": round(time.monotonic() - start, 2),
        }
        return row, seen, messages

    return episode, estimate_page, grade, question


@app.cell(hide_code=True)
def _(cue, episode, mo, os, session_key, source, task, view):
    # Only the click callback can spend inference credits. A setting change
    # rebuilds this button and clears the result from the previous configuration.
    _config = task.value, view.value, cue.value
    _live = source.value.startswith("Live")

    def _run(_previous):
        if not _live:
            return None
        try:
            return episode(*_config)
        except RuntimeError as exc:
            return str(exc)

    run_agent = mo.ui.button(
        on_click=_run, label="Run agent", kind="success", disabled=not _live
    )
    _controls = []
    if os.getenv("WANDB_API_KEY", "").strip():
        _controls.append(mo.md("Using WANDB_API_KEY from the runtime."))
    else:
        _controls.append(session_key)
    mo.vstack([*_controls, run_agent]) if _live else mo.md(
        "**Replay active** · Select any setting to inspect its saved trace. No requests are sent."
    )
    return (run_agent,)


@app.cell(hide_code=True)
def _(archive, events, page_text):
    def inspect_run(row):
        # All 48 traces start with OPEN A and OPEN B. An OPEN on the last turn
        # is recorded as an action, but its page never goes back to the model.
        pages = archive(row["task"])
        seen = {"A": page_text(pages["A"], row["mode"])}
        if row["stop"] != "Context limit":
            seen["B"] = page_text(pages["B"], row["mode"])
        code, _, city = events[row["task"]]
        evidence = f"{code} was held in {city}."
        return seen, evidence if evidence in seen.get("B", "") else None

    return (inspect_run,)


@app.cell(hide_code=True)
def _(
    archive,
    cue,
    events,
    inspect_run,
    mo,
    original_records,
    page_text,
    records,
    reminder_text,
    run_agent,
    source,
    task,
    view,
):
    _key = task.value, view.value, cue.value
    _live = source.value.startswith("Live")
    _baseline = records[_key]
    _result = run_agent.value
    record, seen, evidence = None, {}, None
    if _live and not isinstance(_result, tuple):
        _panel = mo.callout(
            mo.md(
                _result
                or "Click **Run agent** to start this episode. The charts below show the recorded Forge sweep."
            ),
            kind="warn" if _result else "info",
        )
    else:
        if _live:
            record, seen, _messages = _result
            _code, _, _city = events[task.value]
            evidence = f"{_code} was held in {_city}." in seen.get(
                "B", ""
            ) or f"{_code} took place in {_city}" in seen.get("C", "")
        else:
            record = (
                _baseline
                if source.value == "Replay · Forge"
                else original_records[_key]
            )
            seen, evidence = inspect_run(record)
        _message = {
            "Context limit": "The workshop budget was exhausted. The harness stopped before another request.",
            "Turn limit": "The last turn was spent opening a page. No answer was submitted.",
            "Submitted": "The grader checks the city and the evidence on the cited page.",
            "Bad format": "The model did not return a recognized action.",
            "Output limit": "The action ran out of generation tokens.",
            "Interrupted": "Forge ended generation early.",
        }[record["stop"]]
        _usage = record.get("usage", [])
        _tokens = (
            "Estimated next prompt"
            if record["stop"] == "Context limit"
            else "Final turn total"
        )
        _cost = (
            f"{len(_usage)} calls · {sum(x[0] for x in _usage):,} input + "
            f"{record['generated']} output tokens across calls"
            if _usage
            else "Original Molab GPU recording"
        )
        _details = {
            "Inspect the original pages before formatting": mo.vstack(
                [
                    mo.md(f"**{letter}** · {page_text(blocks, 'Full')}")
                    for letter, blocks in archive(task.value).items()
                ]
            ),
            "Inspect this run": mo.json(record),
        }
        if _live:
            _details["Inspect the exact chat messages sent to Forge"] = mo.json(
                _messages
            )

        def _check(flag):
            return "Yes" if flag else "No"

        _panel = mo.vstack(
            [
                mo.md(f"""
            ### Which city actually hosted the {task.value}?

            **{source.value}** · {record["seconds"]:.2f} s · {_cost}

            **{record["stop"]}** · {_message}

            {_tokens} · **{record["needed"]} / {record["limit"]} tokens**
            """),
                mo.plain_text(record["actions"]),
                mo.hstack(
                    [
                        mo.stat(label="Host evidence visible", value=_check(evidence)),
                        mo.stat(label="Submitted", value=_check(record["submitted"])),
                        mo.stat(
                            label="Right city",
                            value=_check(record["city_ok"])
                            if record["submitted"]
                            else "—",
                        ),
                        mo.stat(
                            label="Cited correctly",
                            value=_check(record["correct"])
                            if record["submitted"]
                            else "—",
                        ),
                    ],
                    widths="equal",
                ),
                mo.md(
                    f"""**Recorded Forge comparison** · `{_baseline["actions"]}`"""
                    if _live
                    else "**Replay** · Tool results are reconstructed from the fictional archive."
                ),
                mo.md(
                    "**Delivered pages** · Repeated menus are shortened in full-page previews."
                ),
                *[
                    mo.md(
                        f"**{letter}** · {text.replace(archive(task.value)[letter][1][1], '…')}"
                    )
                    for letter, text in seen.items()
                ],
                mo.md(
                    "**Reminder delivered** · "
                    + (
                        (
                            reminder_text()
                            if _live
                            else "This is your final turn. Submit your best answer now."
                        )
                        if cue.value
                        and len(_usage or record["actions"].split(" → ")) == 3
                        else "None"
                    )
                ),
                mo.accordion(_details),
            ]
        )
    mo.vstack([_panel])
    return evidence, record, seen


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Forge recordings · Where did the tokens go?

    Each bar counts the prompt, tool messages and generated actions up to the stop.
    Purple marks show the workshop limit. The orange bar estimates the rejected
    prompt. It was never billed. Forge counts the full chat on each call.
    """)


@app.cell(hide_code=True)
def _(alt, cue, mo, records, settings, task):
    _rows = [records[task.value, _s, cue.value] for _s in settings]
    _data = [
        {
            "Setting": _s,
            "Tokens": _r["needed"],
            "Limit": _r["limit"],
            "Stop": _r["stop"],
        }
        for _s, _r in zip(settings, _rows)
    ]
    _base = alt.Chart(alt.Data(values=_data)).encode(
        y=alt.Y("Setting:N", sort=settings, title=None),
        tooltip=["Setting:N", "Tokens:Q", "Limit:Q", "Stop:N"],
    )
    _bars = _base.mark_bar(size=17).encode(
        x=alt.X(
            "Tokens:Q",
            scale=alt.Scale(domain=[0, 1100]),
            axis=alt.Axis(tickCount=10),
            title="Tokens required",
        ),
        color=alt.condition(
            "datum.Tokens > datum.Limit", alt.value("#d97732"), alt.value("#16847c")
        ),
    )
    _ticks = _base.mark_tick(thickness=3, size=29, color="#8072de").encode(x="Limit:Q")
    _text = _base.mark_text(align="left", dx=6).encode(x="Tokens:Q", text="Tokens:Q")
    budget_chart = mo.ui.altair_chart(
        (_bars + _ticks + _text)
        .properties(height=152, width="container")
        .configure_axis(labelFontSize=12),
        chart_selection=False,
        legend_selection=False,
    )
    _label = f"{task.value} · Reminder {'on' if cue.value else 'off'}"
    mo.vstack([mo.md(f"**{_label}**"), budget_chart])
    return (budget_chart,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    A full bulletin costs **332 tokens**. First and Clean each cost **82**.
    Compare the two excerpts. Which 82 tokens would you send?

    For a harder case, try **Moonfern Design Week** with First 640 and the
    reminder on. Compare your last action with the saved Forge and GPU runs.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2 · Choose what earns a point

    Look at all six events together. A submission can be wrong. A correct city can
    lack support. The original grader requires both the right city and a citation
    to a page that the agent received and that confirms the host.

    **Try a weaker reward.** Give a point for any submission.
    Which setting gets five points even though it missed every city?
    In the editor, try replacing `"submitted"` with `"city_ok"` in the function.
    Can these six questions distinguish city accuracy from a supported answer?
    """)


@app.cell(hide_code=True)
def _(mo):
    weak_reward = mo.ui.switch(label="Give a point for any submission")
    mo.vstack([weak_reward])
    return (weak_reward,)


@app.cell
def _(weak_reward):
    def reward(row):
        if weak_reward.value:
            return int(row["submitted"])
        return int(row["correct"])

    return (reward,)


@app.cell
def _(inspect_run, records, reward, settings, events):
    scores = []
    for _setting in settings:
        for _cue in (False, True):
            _rows = [records[_name, _setting, _cue] for _name in events]
            scores.append(
                {
                    "Setting": f"{_setting} · {'on' if _cue else 'off'}",
                    "Evidence": sum(inspect_run(r)[1] is not None for r in _rows),
                    "Submitted": sum(r["submitted"] for r in _rows),
                    "Right city": sum(r["city_ok"] for r in _rows),
                    "Cited correctly": sum(r["correct"] for r in _rows),
                    "Your reward": sum(reward(r) for r in _rows),
                }
            )
    return (scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Recorded Forge sweep · Counts out of six attempts** · On and off refer to the reminder.
    Evidence counts delivered host entries reconstructed from the corpus.
    The next three columns use recorded grades. Only the last uses your rule.
    """)


@app.cell(hide_code=True)
def _(alt, mo, scores):
    _metrics = list(scores[0])[1:]
    _data = [
        {"Run": row["Setting"], "Metric": key, "Count": row[key]}
        for row in scores
        for key in _metrics
    ]
    _base = alt.Chart(alt.Data(values=_data)).encode(
        x=alt.X(
            "Metric:N",
            sort=_metrics,
            title=None,
            axis=alt.Axis(orient="top", labelAngle=0),
        ),
        y=alt.Y("Run:N", sort=[r["Setting"] for r in scores], title=None),
        tooltip=["Run:N", "Metric:N", "Count:Q"],
    )
    _tiles = _base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color(
            "Count:Q",
            scale=alt.Scale(domain=[0, 6], range=["#edf2f7", "#106d67"]),
            legend=None,
        )
    )
    _labels = _base.mark_text(fontSize=14).encode(
        text="Count:Q",
        color=alt.condition(
            "datum.Count >= 4", alt.value("white"), alt.value("#233951")
        ),
    )
    score_chart = mo.ui.altair_chart(
        (_tiles + _labels)
        .properties(width="container", height=248)
        .configure_axis(labelFontSize=12),
        chart_selection=False,
        legend_selection=False,
    )
    mo.vstack([score_chart])
    return (score_chart,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Read each row from left to right. For accuracy over attempts, divide **Right city**
    by six. For accuracy among submissions, divide by **Submitted**. When nobody
    submits, the second rate is undefined.
    """)


@app.cell(hide_code=True)
def _(json, mo, runs):
    mo.download(
        data=json.dumps(runs, ensure_ascii=False, indent=2).encode(),
        filename="nemotron-forge-runs.json",
        label="Download 48 Forge records",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3 · Make room for a final action

    **Simulation** · Keep the full directory from turn one. Now change only how
    the harness sends B. Reserve 32 tokens for the final action and include the
    reminder. Can you fit the host list at 640 without rewriting history?

    The original GPU loop kept the exact IDs generated by the model, including the
    end of each turn. This is called token-in, token-out. Rebuilding a prompt
    from displayed text can drop that end marker. In training, that can change
    the context used to score the next action. Forge receives the assistant text
    unchanged through chat completions. The IDs below illustrate the original GPU
    protocol. They are not a dump of the server's internal history.

    **Try the filter.** Start with all three blocks. Then keep only articles.
    The filter sees page structure but has no answer key. Move the host list into
    the footer. Change `keep_block` in section 1 to recover the list. Try `tag != "navigation"`.
    """)


@app.cell
def _():
    def extend_history(history, new_tokens):
        return history + new_tokens

    return (extend_history,)


@app.cell(hide_code=True)
def _(mo):
    filter_b = mo.ui.switch(label="Filter B with keep_block")
    cap = mo.ui.slider(
        480, 960, step=1, value=640, show_value=True, label="Total token limit"
    )
    reserve = mo.ui.slider(1, 64, value=32, show_value=True, label="Tokens to reserve")
    drop_end = mo.ui.switch(label="Rebuild OPEN B from text and lose the end marker")
    moved = mo.ui.switch(label="Move the venue list into a footer")
    mo.vstack([filter_b, cap, reserve, drop_end, moved])
    return cap, drop_end, filter_b, moved, reserve


@app.cell(hide_code=True)
def _():
    # Tokenized once with the recording checkpoint. B is identical across events.
    # Each subsequent block includes the space separating it from the prior block.
    # fmt: off
    bulletin_ids = (
        (
            15658, 35997, 1259, 1046, 3797, 19564, 59710, 1722, 12217, 1046,
            13516, 1278, 3349, 3475, 1562, 1278, 13401, 1317, 3081, 1278, 7293,
            6033, 5970, 5956, 1046,
        ),
        (
            49782, 1032, 1050, 1048, 1049, 1053, 1032, 11821, 1312, 29915, 1312,
            44596, 1312, 19919, 1650, 1312, 103733, 1312, 83752, 1312, 15584,
            27965, 1312, 20397, 13401, 49782, 1032, 1050, 1048, 1049, 1054, 1032,
            11821, 1312, 29915, 1312, 44596, 1312, 19919, 1650, 1312, 103733,
            1312, 83752, 1312, 15584, 27965, 1312, 20397, 13401, 49782, 1032,
            1050, 1048, 1049, 1055, 1032, 11821, 1312, 29915, 1312, 44596, 1312,
            19919, 1650, 1312, 103733, 1312, 83752, 1312, 15584, 27965, 1312,
            20397, 13401, 49782, 1032, 1050, 1048, 1049, 1056, 1032, 11821, 1312,
            29915, 1312, 44596, 1312, 19919, 1650, 1312, 103733, 1312, 83752,
            1312, 15584, 27965, 1312, 20397, 13401, 49782, 1032, 1050, 1048, 1049,
            1057, 1032, 11821, 1312, 29915, 1312, 44596, 1312, 19919, 1650, 1312,
            103733, 1312, 83752, 1312, 15584, 27965, 1312, 20397, 13401, 49782,
            1032, 1050, 1048, 1050, 1048, 1032, 11821, 1312, 29915, 1312, 44596,
            1312, 19919, 1650, 1312, 103733, 1312, 83752, 1312, 15584, 27965,
            1312, 20397, 13401, 49782, 1032, 1050, 1048, 1050, 1049, 1032, 11821,
            1312, 29915, 1312, 44596, 1312, 19919, 1650, 1312, 103733, 1312,
            83752, 1312, 15584, 27965, 1312, 20397, 13401, 49782, 1032, 1050,
            1048, 1050, 1050, 1032, 11821, 1312, 29915, 1312, 44596, 1312, 19919,
            1650, 1312, 103733, 1312, 83752, 1312, 15584, 27965, 1312, 20397,
            13401, 49782, 1032, 1050, 1048, 1050, 1051, 1032, 11821, 1312, 29915,
            1312, 44596, 1312, 19919, 1650, 1312, 103733, 1312, 83752, 1312,
            15584, 27965, 1312, 20397, 13401, 49782, 1032, 1050, 1048, 1050, 1052,
            1032, 11821, 1312, 29915, 1312, 44596, 1312, 19919, 1650, 1312,
            103733, 1312, 83752, 1312, 15584, 27965, 1312, 20397, 13401,
        ),
        (
            60193, 1045, 1052, 1049, 1486, 6452, 1294, 66164, 1115, 4093, 1046,
            53795, 1045, 1050, 1051, 1486, 6452, 1294, 79246, 1046, 14609, 1045,
            1053, 1056, 1486, 6452, 1294, 51114, 1046, 40059, 1045, 1056, 1050,
            1486, 6452, 1294, 46621, 1105, 1046, 42227, 1045, 1051, 1054, 1486,
            6452, 1294, 5152, 1046, 10510, 1045, 1057, 1055, 1486, 6452, 1294,
            105123, 1046,
        ),
    )
    # fmt: on
    open_b = (14748, 4456, 1398, 11)  # OPEN B plus the end-of-turn token
    page_header = (1010, 10, 3263, 1010, 6222, 1398, 1010)
    reminder_ids = (
        2409,
        1395,
        2143,
        2778,
        3884,
        1046,
        97494,
        2143,
        3560,
        4832,
        3246,
        1046,
    )
    page_tail = (11, 1010, 10, 1503, 19464, 1010, 12, 13)
    return bulletin_ids, open_b, page_header, page_tail, reminder_ids


@app.cell
def _(bulletin_ids, extend_history, open_b, page_header, page_tail, reminder_ids):
    def pack(history_size, blocks, keep, reserve_tokens, lose_end=False):
        selected = [
            (text, ids)
            for (tag, text), ids in zip(blocks, bulletin_ids, strict=True)
            if keep(tag)
        ]
        body = tuple(token for _, ids in selected for token in ids)
        message = page_header + body + reminder_ids + page_tail

        # Only the last action is materialized. Earlier tokens stay fixed.
        previous = open_b[:-1] if lose_end else open_b
        candidate = extend_history(previous, message)
        intact = candidate[: len(open_b)] == open_b
        needed = history_size - len(open_b) + len(candidate) + reserve_tokens
        return (
            intact,
            needed,
            " ".join(text for text, _ in selected),
            candidate[: len(open_b)],
        )

    return (pack,)


@app.cell(hide_code=True)
def _(
    archive,
    bulletin_ids,
    cap,
    drop_end,
    events,
    filter_b,
    keep_block,
    mo,
    moved,
    open_b,
    pack,
    page_header,
    page_tail,
    original_records,
    reminder_ids,
    reserve,
    task,
):
    # Full 640 with the reminder required the entire next prompt. Subtract
    # the 332-token B, its 15 wrapper tokens and the 12-token reminder.
    _wrapper_size = len(page_header + reminder_ids + page_tail)
    history_size = (
        original_records[task.value, "Full 640", True]["needed"]
        - sum(map(len, bulletin_ids))
        - _wrapper_size
    )
    blocks = archive(task.value)["B"]
    if moved.value:
        blocks[-1] = ("footer", blocks[-1][1])
    _keep = keep_block if filter_b.value else lambda tag: True
    intact, required, proposed, prefix = pack(
        history_size, blocks, _keep, reserve.value, drop_end.value
    )
    _code, _, _city = events[task.value]
    has_entry = f"{_code} was held in {_city}." in proposed
    _left = cap.value - required
    if not intact:
        _verdict = "History changed. Restore the end marker before appending B."
    elif _left < 0:
        _verdict = f"Reject B. You need {-_left} more tokens to keep the reserve."
    elif not has_entry:
        _verdict = "The message fits, but the filter lost the venue list."
    else:
        _verdict = "Ready for turn three. The host entry fits and history is intact."
    mo.vstack(
        [
            mo.md(f"""
        ### {_verdict}

        **Simulated for {task.value}** · {history_size} tokens through `OPEN B`,
        {required - reserve.value - history_size + int(drop_end.value)} for the new message
        and {reserve.value} reserved for the answer. {"One history token was lost." if drop_end.value else ""}
        **{required} of {cap.value} tokens required.**

        **Last action IDs** · Expected `{open_b}` · After appending `{prefix}`
        """),
            mo.ui.table(
                [
                    {
                        "Section": _name,
                        "Tag": _tag,
                        "Tokens": len(_ids),
                        "Keep": "Yes" if _keep(_tag) else "No",
                    }
                    for _name, (_tag, _), _ids in zip(
                        ("Introduction", "Menu", "Venues"),
                        blocks,
                        bulletin_ids,
                        strict=True,
                    )
                ],
                selection=None,
                pagination=False,
                show_data_types=False,
                show_column_summaries=False,
                show_search=False,
                show_download=False,
            ),
            mo.accordion({"Inspect the proposed bulletin": mo.md(proposed or "Empty")}),
        ]
    )
    return blocks, has_entry, history_size, intact, prefix, proposed, required


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Check the history.** ID 11 ends the action. Dropping it puts the first token
    of the tool message in its place.

    **Break your fix.** Toggle each switch separately. Can a smaller prompt be
    invalid? Can a page fit and still lose its evidence? Try keeping the footer
    while dropping navigation. The simulation checks the proposed input only.
    A new model run would be needed to measure its answer.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4 · Take the test to a longer search

    The **Environment v2** question is whether better context budgeting can help
    a frozen agent finish. On a long [BrowseComp](https://openai.com/index/browsecomp/)
    search, many tool results can accumulate before the agent has enough evidence.
    Keep the exact history, format each new result before appending it, and leave
    space and a turn to submit.

    **Design a paired test.** Pick one change. Hold the checkpoint, questions,
    saved pages, decoding and grader fixed. For each pair, log context cutoffs,
    turn cutoffs, submissions, supported answers and tool calls. What result
    would convince you to roll back the change?

    **Limits of the evidence** · One Forge run per setting and event at temperature
    zero with thinking disabled. Future calls can differ. The earlier GPU recordings
    used an NVFP4 checkpoint. The two backends need not agree on every action. All six events use the same layout. The history exercise is simulated.
    These examples neither implement the full Environment v2 system nor reproduce
    [CoreWeave's post-training results](https://coreweave.com/blog/post-training-at-the-frontier).
    """)


if __name__ == "__main__":
    app.run()
