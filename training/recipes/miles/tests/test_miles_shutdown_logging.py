# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: inference-cookbook

"""Shutdown logs identify the worker without serializing its full configuration."""

import ast
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from cwtrain.integrations.launch import apply_patches

SOURCE = """
class Base:
    async def stop(self) -> None:
        if self.actor_handle is None:
            return

        await self._shutdown_gracefully()

        try:
            ray.kill(self.actor_handle)
            logger.info(f"Killed actor at {self=}")
        except Exception as e:
            logger.warning(f"Failed to kill actor at {self=} ({e})")

    async def _shutdown_gracefully(self) -> None:
        pass

class Command:
    async def _shutdown_gracefully(self) -> None:
        try:
            await asyncio.wait_for(self.actor_handle.shutdown.remote(), timeout=_SHUTDOWN_TIMEOUT)
        except Exception as e:
            logger.warning(f"Graceful shutdown of {self=} failed ({e})")


@dataclass
class Serve:
    pass
"""


@pytest.mark.parametrize("case", ["killed", "kill_failed", "graceful_failed"])
def test_shutdown_logs_bounded_worker_identity(tmp_path, caplog, case):
    target = tmp_path / "miles/utils/workers/ray_worker_manager.py"
    target.parent.mkdir(parents=True)
    target.write_text(SOURCE)
    patch = Path(__file__).resolve().parents[1] / "patches/0006-bound-worker-shutdown-logging.patch"
    apply_patches(tmp_path, [patch], tested="miles v0.2.0")
    tree = ast.parse(target.read_text())
    owner_class = tree.body[1 if case == "graceful_failed" else 0]
    method = owner_class.body[0]
    logger = logging.getLogger("shutdown-regression")
    kill = Mock(side_effect=RuntimeError("kill failed") if case == "kill_failed" else None)
    namespace = {
        "logger": logger,
        "ray": SimpleNamespace(kill=kill),
        "asyncio": asyncio,
        "_SHUTDOWN_TIMEOUT": 1,
    }
    exec(  # noqa: S102 - execute only the patched upstream fixture method
        compile(ast.Module(body=[method], type_ignores=[]), str(target), "exec"),
        namespace,
    )

    class Worker:
        name = "trainer-engine-actor-00000-00063"
        actor_handle = SimpleNamespace(
            shutdown=SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("shutdown failed")))
        )
        _shutdown_gracefully = AsyncMock()

        def __repr__(self):
            raise AssertionError("must not serialize recursive worker configuration")

    with caplog.at_level(logging.INFO, logger=logger.name):
        asyncio.run(namespace[method.name](Worker()))
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert Worker.name in messages[0]
    assert len(messages[0]) < 200
    assert caplog.records[0].levelname == ("INFO" if case == "killed" else "WARNING")
    if case == "kill_failed":
        assert "kill failed" in messages[0]
    elif case == "graceful_failed":
        assert "shutdown failed" in messages[0]
