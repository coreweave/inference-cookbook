# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: inference-cookbook

"""Trainer controller flushes tracking on live worker cells before teardown."""

import ast
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from cwtrain.integrations.launch import apply_patches

SOURCES = {
    "miles/ray/train_actor.py": (
        "class TrainRayActor:\n"
        '    @rpc(concurrency_group="fault_injector")\n'
        "    def control_fault_hook(self, command: FaultHookCommand) -> FaultHookRecord:\n"
        "        return fault_hook_controller.apply(command)\n\n"
        '    @rpc(concurrency_group="kill_self")\n'
        "    def kill_self(self) -> None:\n"
        "        os._exit(1)\n"
    ),
    "miles/ray/train/group.py": (
        "class TrainerController:\n"
        "    async def dispose(self) -> None:\n"
        "        self._disposed = True\n"
        "        if (disposer := self._watcher_disposer) is not None:\n"
        "            self._watcher_disposer = None\n"
        "            await disposer()\n\n"
        "    def _raise_if_disposed(self) -> None:\n"
        "        if self._disposed:\n"
        '            raise RuntimeError("Trainer controller was disposed")\n'
    ),
}


@pytest.fixture
def patched_tree(tmp_path):
    for name, source in SOURCES.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source)
    patch = (
        Path(__file__).resolve().parents[1] / "patches/0004-flush-worker-tracking.patch"
    )
    apply_patches(tmp_path, [patch], tested="miles v0.2.1")
    return tmp_path


def _load_method(root: Path, relpath: str, method_name: str, **namespace):
    tree = ast.parse((root / relpath).read_text())
    method = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == method_name
    )
    exec(  # noqa: S102 - execute only the patched fixture method
        compile(ast.Module(body=[method], type_ignores=[]), relpath, "exec"), namespace
    )
    return namespace[method_name]


def test_trainer_flushes_healthy_cells_with_deadline(patched_tree):
    live, dead = (
        SimpleNamespace(is_alive=True, execute=AsyncMock()),
        SimpleNamespace(is_alive=False, execute=AsyncMock()),
    )
    stop = AsyncMock()
    owner = SimpleNamespace(_disposed=False, _watcher_disposer=stop, _cells=[live, dead])
    dispose = _load_method(patched_tree, "miles/ray/train/group.py", "dispose", asyncio=asyncio)
    asyncio.run(dispose(owner))
    stop.assert_awaited_once()
    live.execute.assert_awaited_once_with(
        "finish_tracking", kill_on_failure=False, timeout=60
    )
    dead.execute.assert_not_called()
    assert owner._disposed is True
    assert owner._watcher_disposer is None


def test_train_actor_finish_tracking_calls_tracking_finish(patched_tree, monkeypatch):
    finish = Mock()
    for name in ("miles", "miles.utils", "miles.utils.tracking_utils"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "miles.utils.tracking_utils.tracking",
        SimpleNamespace(finish_tracking=finish),
    )
    finish_tracking = _load_method(patched_tree, "miles/ray/train_actor.py", "finish_tracking")
    finish_tracking(SimpleNamespace())
    finish.assert_called_once_with()
