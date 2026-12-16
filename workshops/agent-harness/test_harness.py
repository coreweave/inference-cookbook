# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: inference-cookbook

"""Run with python -m unittest discover -s workshops/agent-harness."""

import hashlib
import json
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from nemotron_harness import app


def replay(**values):
    # marimo overrides all controls defined in the same cell together.
    _, definitions = app.run(
        defs={key: SimpleNamespace(value=value) for key, value in values.items()}
    )
    return definitions


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = replay()

    def test_capture_and_coverage(self):
        # Canonical digest of the original nemotron-harness-runs.json, including timings.
        payload = json.dumps(self.lab["original_runs"], sort_keys=True).encode()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "34ee8e2cc65a1f613b76ea0eaded92c71bddc6d9065ea5b21f0350f7e1ea016f",
        )
        forge = json.dumps(self.lab["runs"], sort_keys=True).encode()
        self.assertEqual(
            hashlib.sha256(forge).hexdigest(),
            "0fc1a7328bd32156a4374b8d5dd59cc1902b1759d9d4865bae0c6248890f6b17",
        )
        self.assertEqual(sum(len(r["usage"]) for r in self.lab["runs"]), 132)
        expected = set(product(self.lab["events"], self.lab["settings"], [False, True]))
        self.assertEqual(len(expected), 48)
        self.assertEqual(set(self.lab["records"]), expected)
        self.assertEqual(set(self.lab["original_records"]), expected)

    def test_all_replay_choices(self):
        for (name, setting, cue), row in self.lab["records"].items():
            with self.subTest(name=name, setting=setting, cue=cue):
                result = replay(
                    source="Replay · Forge", task=name, view=setting, cue=cue
                )
                gpu = replay(
                    source="Replay · original GPU", task=name, view=setting, cue=cue
                )
                self.assertEqual(
                    gpu["record"], self.lab["original_records"][name, setting, cue]
                )
                self.assertEqual(result["record"], row)
                self.assertTrue(row["actions"].startswith("OPEN A → OPEN B"))
                self.assertEqual("B" in result["seen"], row["needed"] <= row["limit"])
                self.assertNotIn("C", result["seen"])
                self.assertEqual(
                    bool(result["evidence"]), setting in {"Full 1024", "Clean 640"}
                )
                self.assertEqual(row["submitted"], "SUBMIT" in row["actions"])
                self.assertEqual(
                    row["correct"], bool(result["evidence"] and row["city_ok"])
                )
                if row["correct"]:
                    city = result["events"][name][2]
                    self.assertTrue(row["actions"].endswith(f"SUBMIT {city} [B]"))

    def test_reward_changes_without_changing_grades(self):
        weak = replay(weak_reward=True)
        self.assertEqual(weak["runs"], self.lab["runs"])
        for strict, loose in zip(self.lab["scores"], weak["scores"], strict=True):
            self.assertEqual(strict["Your reward"], strict["Cited correctly"])
            self.assertEqual(loose["Your reward"], strict["Submitted"])
            if strict["Setting"] == "First 640 · on":
                self.assertEqual((strict["Your reward"], loose["Your reward"]), (0, 5))

    def test_live_loop_matches_the_capture_without_network(self):
        for config, saved in self.lab["records"].items():
            with self.subTest(config=config):
                replies = iter(
                    zip(saved["actions"].split(" → "), saved["usage"], strict=True)
                )

                def chat(messages, max_tokens, replies=replies):
                    self.assertEqual(max_tokens, 32)
                    action, (prompt, output) = next(replies)
                    return action, "stop", prompt, output

                actual, seen, messages = self.lab["episode"](*config, chat=chat)
                self.assertEqual(actual | {"seconds": saved["seconds"]}, saved)
                self.assertEqual(seen, self.lab["inspect_run"](saved)[0])
                self.assertEqual(len(messages), 2 * len(saved["usage"]) - 1)

    def test_no_automatic_requests_and_errors(self):
        with (
            patch.dict("os.environ", {"WANDB_API_KEY": "test-placeholder"}),
            patch("urllib.request.urlopen") as post,
        ):
            live = replay()
            self.assertIsNone(live["record"])
            self.assertEqual(live["source"].value, "Live · Forge Serverless")
            post.assert_not_called()
            post.side_effect = HTTPError(
                "https://example.invalid", 429, "rate limited", {}, None
            )
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                live["forge_chat"]([], 32)
            post.assert_called_once()
        with (
            patch.dict("os.environ", {"WANDB_API_KEY": ""}),
            patch("urllib.request.urlopen") as post,
        ):
            with self.assertRaisesRegex(RuntimeError, "WANDB_API_KEY"):
                self.lab["forge_chat"]([], 32)
            post.assert_not_called()

    def test_grades_and_history_for_unseen_actions(self):
        name = "Nightjar Field School"
        actions = iter(["OPEN A\n", "OPEN C", "SUBMIT Tromsø [C]"])

        def chat(messages, max_tokens):
            return next(actions), "stop", 100, 4

        row, seen, messages = self.lab["episode"](name, "Clean 640", True, chat)
        self.assertTrue(row["correct"])
        self.assertEqual(messages[1]["content"], "OPEN A\n")
        self.assertTrue(messages[-1]["content"].endswith(self.lab["reminder_text"]()))
        self.assertEqual(self.lab["grade"](name, "Tromsø", "B", seen), (True, False))
        for action, finish, reason in [
            ("OPEN D", "stop", "Bad format"),
            ("SUBMIT Tromsø [B]", "length", "Output limit"),
        ]:
            row, _, _ = self.lab["episode"](
                name, "First 640", True, lambda *_, a=action, f=finish: (a, f, 100, 5)
            )
            self.assertEqual(row["stop"], reason)
            self.assertFalse(row["submitted"])

    def test_budget_and_history(self):
        self.assertEqual(list(map(len, self.lab["bulletin_ids"])), [25, 250, 57])
        self.assertEqual(self.lab["required"], 849)
        controls = {
            "cap": 640,
            "reserve": 32,
            "filter_b": True,
            "moved": False,
            "drop_end": False,
        }
        clean = replay(**controls)
        self.assertEqual(clean["required"], 599)
        self.assertTrue(clean["intact"] and clean["has_entry"])
        self.assertEqual(
            clean["proposed"], clean["page_text"](clean["blocks"], "Clean")
        )
        damaged = replay(**(controls | {"drop_end": True}))
        self.assertFalse(damaged["intact"])
        self.assertEqual(damaged["required"], 598)
        moved = replay(**(controls | {"moved": True}))
        self.assertFalse(moved["has_entry"])
        self.assertEqual(moved["record"], self.lab["record"])
        intact, needed, text, _ = moved["pack"](
            moved["history_size"], moved["blocks"], lambda tag: tag != "navigation", 32
        )
        self.assertTrue(intact)
        self.assertEqual((needed, text), (599, clean["proposed"]))
