# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import pytest

import pynguin.configuration as config
from pynguin.large_language_model.llmagent import (
    context_tools_enabled,
    get_context_tool_instructions,
    serialize_tool_calls,
)


def _assistant(content=None, tool_calls=None):
    calls = [
        SimpleNamespace(
            id=f"call_{i}",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for i, (name, args) in enumerate(tool_calls or [])
    ]
    return SimpleNamespace(content=content, tool_calls=calls)


@pytest.fixture
def sample_module(tmp_path, monkeypatch):
    """A module in ``sys.modules`` standing in for the module under test."""
    file = tmp_path / "samplemod.py"
    file.write_text('"""Sample."""\n\n\ndef f(x):\n    return x\n', encoding="utf-8")
    module = types.ModuleType("samplemod")
    module.__file__ = str(file)
    namespace: dict = {}
    exec(compile(file.read_text(encoding="utf-8"), str(file), "exec"), namespace)  # noqa: S102
    for key, value in namespace.items():
        setattr(module, key, value)
    monkeypatch.setattr(config.configuration, "project_path", str(tmp_path))
    monkeypatch.setattr(config.configuration, "module_name", "samplemod")
    sys.modules["samplemod"] = module
    yield module
    sys.modules.pop("samplemod", None)


def test_serialize_tool_calls():
    message = _assistant(content=None, tool_calls=[("read_module", {"module": "m"})])
    serialized = serialize_tool_calls(message)
    assert serialized[0]["type"] == "function"
    assert json.loads(serialized[0]["function"]["arguments"]) == {"module": "m"}


def test_serialize_tool_calls_missing_attribute():
    assert serialize_tool_calls(SimpleNamespace()) == []


def test_tools_unavailable_when_module_not_imported(monkeypatch):
    monkeypatch.setattr(config.configuration, "module_name", "never_imported_mod")
    monkeypatch.setattr(
        config.configuration.large_language_model, "context_tools", list(config.ContextTool)
    )
    # Without an imported module the tools have nothing to serve.
    assert not context_tools_enabled()


def test_tool_instructions_list_enabled_tools(sample_module, monkeypatch):
    assert callable(sample_module.f)
    monkeypatch.setattr(
        config.configuration.large_language_model,
        "context_tools",
        [config.ContextTool.OUTLINE, config.ContextTool.DOCSTRING],
    )
    assert context_tools_enabled()
    text = get_context_tool_instructions()
    assert "get_module_outline" in text
    assert "get_docstrings" in text
    assert "read_module" not in text
    assert "get_api_signatures" not in text
