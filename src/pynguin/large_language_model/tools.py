# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Context-retrieval tools the LLM can call while generating tests.

Instead of embedding the module under test in every prompt, the model can pull
the context it needs itself, like the POC in ``mcptest/agent.py``: an outline of
the module, the call signatures of its public API, the docstrings of its symbols,
and ranged reads of its source.

Everything the tools answer comes from what Pynguin already has in memory: the
module objects of :data:`sys.modules` (Pynguin imported them when it built the
test cluster).  A tool never imports anything.  Source *files* are read from disk
only when a tool actually needs source lines, at most once per file, and only for
modules Pynguin managed to import.  When the module under test is not in memory,
no file is read at all and the tools report that they have no context.

Like the POC, the tools are deliberately limited: module names are validated,
only project code (the module under test and already-imported modules whose file
lies under the project path) can be inspected, a read returns at most
:data:`MAX_LINES` numbered lines, and every line is truncated to
:data:`MAX_LINE_LEN` characters.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import logging
import operator
import re
import sys
import threading
from typing import TYPE_CHECKING, Any

import pynguin.configuration as config
from pynguin.refinement.api_signatures import api_entries
from pynguin.utils.report import CoverageReport, latest_coverage_report

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path
    from types import ModuleType

_logger = logging.getLogger(__name__)

#: Lines a ``read_module`` call returns by default, and the maximum a single call
#: returns. This matches what a coding agent's file reader gives (OpenCode's
#: Read returns 400 lines) for a measured reason: a smaller cap makes the model
#: walk the file with one small read per turn (r10/r11 measured a 4b ramping
#: read_module by 50-line steps for 15 turns, dodging the repeat guard whose
#: key is the exact arguments). The pre-cache era bound such reads because
#: every later turn re-paid their prefill; with wave compaction (r11) the
#: cached prefix survives them, and MAX_RESULT_CHARS still caps the answer.
MAX_LINES = 400
#: Each returned line is truncated to this many characters.
MAX_LINE_LEN = 400
#: Maximum number of symbols a single ``get_docstrings`` call resolves.
MAX_DOCSTRING_SYMBOLS = 24
#: Callables a single ``get_coverage_overview`` call lists by default, and the
#: most it lists with `limit`.
COVERAGE_LIMIT = 15
#: Definitions a single ``get_module_outline`` call lists by default, and the
#: most it lists with `limit`. The bigger study modules' outlines run to 10k
#: characters (measured); 100 signature lines stay near 2k characters.
OUTLINE_LIMIT = 100
#: Lines a single ``get_api_signatures`` call returns by default, and the most
#: it returns with `limit` (one line per class header or function signature).
API_LIMIT = 100
#: Characters a single ``get_docstrings`` entry returns. Library docstrings run
#: to thousands of characters and repeat what the source shows; the head of a
#: docstring carries the summary and the parameter list.
MAX_DOCSTRING_CHARS = 1500
#: Definitions a single ``find_symbol`` call lists by default, and the most it
#: lists with `limit`.
MAX_SYMBOL_RESULTS = 20
#: Characters a single tool result carries at most.  A longer answer is cut at a
#: line boundary and the model is told how to fetch the rest, following the
#: paginating tools of coding agents (OpenCode's Read truncates the same way).
#: 24k characters is a small model's comfortable working set; no study module's
#: outline, docstring batch or 400-line read exceeds it by much.
MAX_RESULT_CHARS = 24000

_MODULE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")

#: Error an out-of-scope or unavailable query answers with, so the model can move on.
NO_CONTEXT = (
    "No context available: this module was not imported by Pynguin, so it is not "
    "accessible to the context tools."
)


def _coerce_arguments(arguments: dict) -> dict:
    r"""Repairs the argument shapes small models mistype into JSON.

    A stringified JSON list for a list parameter (measured with qwen 2b:
    ``symbols="[\"a\", \"b\"]"``) is parsed back; anything else passes through
    untouched so the handler's own validation still applies.

    Args:
        arguments: The decoded arguments from the model.

    Returns:
        The arguments with list-shaped values restored to lists.
    """
    fixed = dict(arguments)
    for key, value in fixed.items():
        if isinstance(value, str) and value.strip().startswith("["):
            with contextlib.suppress(ValueError):
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    fixed[key] = parsed
    return fixed


def _call_shape(name: str, handler: Callable[..., str]) -> str:
    """The exact call shape of a tool, for the argument-error answer.

    Args:
        name: The tool name.
        handler: The bound method the call failed on.

    Returns:
        ``name(param=type, ...)`` from the handler's signature.
    """
    parts: list[str] = []
    for parameter in inspect.signature(handler).parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        kind = "list" if parameter.annotation in {list[str], "list[str]"} else "value"
        parts.append(f"{parameter.name}=<{kind}>")
    return f"{name}({', '.join(parts)})"


def _truncate_result(name: str, result: str) -> str:
    """Caps one tool result at :data:`MAX_RESULT_CHARS` with a continuation.

    Args:
        name: The tool name, to point at the right continuation (paginating
            tools continue with ``offset``, the others with a narrower query).
        result: The full tool result.

    Returns:
        The result, or its head up to a line boundary plus the instruction to
        fetch the rest.
    """
    if len(result) <= MAX_RESULT_CHARS:
        return result
    head = result[:MAX_RESULT_CHARS]
    cut = head.rfind("\n")
    if cut > 0:
        head = head[:cut]
    shown = head.count("\n") + 1
    if name == "read_module":
        # Not "read on from here": that is the sentence that taught a 4b to
        # walk a whole file one capped read per turn. Point back at the
        # outline instead, whose line numbers give the body of the callable.
        how = ("read the lines of the callable you are about to test (their"
               " numbers are in the outline), not the next chunk of the file")
    elif name in {"get_coverage_overview", "find_symbol", "get_module_outline",
                  "get_api_signatures", "get_docstrings"}:
        how = "call this tool again with offset set past the last entry you saw"
    else:
        how = "call this tool again for a smaller part (e.g. fewer symbols)"
    return head + f"\n[output truncated after {shown} lines: {how} to continue]"


def _coverage_hint(annotations: Sequence[Any], start: int, end: int) -> str:
    """Diagnoses one callable's coverage the way the iteration prompts phrase it.

    The problem-card hints the ``LLM`` arm's iteration prompt carries for every
    uncovered callable (never reached / a branch outcome never taken) are
    derivable from the same coverage report the tools serve, so the harness's
    coverage tools answer with them too: without the hint, a model that sees
    "0/12 statements" re-guesses why, and a weak model re-guesses forever.

    Args:
        annotations: The report's line annotations.
        start: The callable's first line.
        end: The callable's last line.

    Returns:
        The hint, or "" when the callable is fully covered.
    """
    inside = [line for line in annotations if start <= line.line_no <= end]
    covered = sum(line.total.covered for line in inside)
    total = sum(line.total.existing for line in inside)
    if total == 0 or covered >= total:
        return ""
    if covered == 0:
        return (
            "never reached; the setup likely fails before the call is made -- "
            "construct valid inputs/state and invoke it directly"
        )
    missing = [
        f"line {line.line_no} took {line.branches.covered}/{line.branches.existing} outcomes"
        for line in inside
        if line.branches.existing > line.branches.covered
    ]
    if missing:
        return (
            "partially covered: "
            + ", ".join(missing[:6])
            + " -- find the input that takes the missing outcome"
        )
    uncovered = [line.line_no for line in inside if line.total.existing and not line.total.covered]
    listed = ", ".join(str(line) for line in uncovered[:10])
    return f"lines {listed} never executed -- what input reaches them?" if uncovered else ""


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Builds an OpenAI function-calling schema for one context tool.

    Args:
        name: The tool name.
        description: What the model sees as the tool's purpose.
        properties: The JSON-schema of the tool's properties.
        required: Names of the required properties.

    Returns:
        The tool schema in OpenAI chat-completions format.
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_MODULE_ARG = {
    "type": "string",
    "description": (
        "Dotted name of a module of the project under test, e.g. 'mathutils'. "
        "Omit it for the module under test itself."
    ),
}


_TOOL_SCHEMA_ENTRIES: list[dict | list[dict]] = [
    _tool(
        "get_module_outline",
        "List the classes, functions and methods of a project module with their "
        "signature and line number, without their bodies. Use it to find out what a "
        f"module defines and which source lines to read. Lists at most "
        f"{OUTLINE_LIMIT} definitions; `offset` pages past the ones you already "
        "saw.",
        {
            "module": _MODULE_ARG,
            "offset": {
                "type": "integer",
                "description": "How many definitions to skip (0-based).",
            },
            "limit": {
                "type": "integer",
                "description": f"How many definitions to list, at most {OUTLINE_LIMIT}.",
            },
        },
        [],
    ),
    _tool(
        "get_api_signatures",
        "Show how to call the public classes and functions of a project module: "
        "constructor and function signatures with their annotations. Use it before "
        "writing calls so that arguments match the real API. Lists at most "
        f"{API_LIMIT} entries (one class or function each); `offset` pages past "
        "the ones you already saw.",
        {
            "module": _MODULE_ARG,
            "offset": {
                "type": "integer",
                "description": "How many API entries to skip (0-based).",
            },
            "limit": {
                "type": "integer",
                "description": f"How many entries to list, at most {API_LIMIT}.",
            },
        },
        [],
    ),
    _tool(
        "get_docstrings",
        "Return the docstrings of symbols of a project module (the module itself, a "
        "function name, or 'Class.method'). Use it to learn intended behaviour, "
        "arguments and exceptions of specific symbols. Returns at most "
        f"{MAX_DOCSTRING_SYMBOLS} docstrings per call (each capped at "
        f"{MAX_DOCSTRING_CHARS} characters); `offset` pages past symbols you "
        "already saw.",
        {
            "module": _MODULE_ARG,
            "offset": {
                "type": "integer",
                "description": "How many of the requested symbols to skip (0-based).",
            },
            "limit": {
                "type": "integer",
                "description": (
                    f"How many docstrings to return, at most {MAX_DOCSTRING_SYMBOLS}."
                ),
            },
            "symbols": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Names of the symbols, e.g. ['module', 'moving_average', "
                    "'Statistics.mean']; use 'module' for the module docstring."
                ),
            },
        },
        ["symbols"],
    ),
    [
        _tool(
            "get_coverage_overview",
            "Show the coverage the current test suite reached: the module totals and "
            "the callables (function, method or constructor) with their statement "
            "coverage and start-to-end line range, least covered first. `offset` is "
            f"the position to start listing from and `limit` how many to list "
            f"(default and maximum {COVERAGE_LIMIT}). Use it to pick which "
            "callable increases coverage the most; drill into it with "
            "get_function_coverage.",
            {
                "offset": {
                    "type": "integer",
                    "description": (
                        "The position to start listing from (0-based); 0 lists the "
                        "least covered callables first."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": f"How many callables to list, at most {COVERAGE_LIMIT}.",
                },
            },
            [],
        ),
        _tool(
            "get_function_coverage",
            "Show one callable line by line: each of its source lines marked covered "
            "or NOT covered, with the branch outcomes per line when the line has "
            "branches (e.g. '1/2 branches' means one of its two branch outcomes was "
            "never taken). Use it to write tests that hit exactly the missing lines "
            "and branch outcomes.",
            {
                "module": _MODULE_ARG,
                "symbol": {
                    "type": "string",
                    "description": (
                        "Name of the callable, e.g. 'moving_average' or "
                        "'Statistics.mean' for a method."
                    ),
                },
            },
            ["symbol"],
        ),
        _tool(
            "find_symbol",
            "Look up a callable by (short or dotted) name across the module under "
            "test and the imported project modules: returns every match with its "
            "full dotted name, defining module and start-to-end source lines "
            f"(at most {MAX_SYMBOL_RESULTS}, fewer with `limit`). Use "
            "it when a name is ambiguous or you need another module's definition; "
            "then pass the answer's module and symbol to the other tools.",
            {
                "name": {"type": "string", "description": "Callable name or short name."},
                "limit": {
                    "type": "integer",
                    "description": f"How many matches to list, at most {MAX_SYMBOL_RESULTS}.",
                },
            },
            ["name"],
        ),
    ],
    _tool(
        "read_module",
        "Read numbered lines from the source file of a project module; lines "
        f"longer than {MAX_LINE_LEN} characters are truncated. `offset` is the "
        f"line to start reading from and `limit` how many lines to read; both "
        f"omitted reads from the top of the file. A read never returns more "
        f"than {MAX_LINES} lines: use the outline's line numbers to read the "
        "body of the function you are testing, or `grep`, rather than walking "
        "the whole file.",
        {
            "module": _MODULE_ARG,
            "offset": {
                "type": "integer",
                "description": "The line to start reading from (1-based).",
            },
            "limit": {
                "type": "integer",
                "description": (f"How many lines to read, at most {MAX_LINES}."),
            },
            "grep": {
                "type": "string",
                "description": "Only keep lines containing this case-insensitive text.",
            },
        },
        [],
    ),
]

TOOL_SCHEMAS: list[dict] = [
    schema
    for entry in _TOOL_SCHEMA_ENTRIES
    for schema in ([entry] if isinstance(entry, dict) else entry)
]


def _signature_of(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Renders a compact signature line for a parsed function definition.

    Args:
        node: The function or method node.

    Returns:
        One line like ``def name(a, b: int) -> str``.
    """
    parts: list[str] = []
    prefix: list[str] = []
    if node.args.posonlyargs:
        prefix.append("/")
    if node.args.vararg:
        parts.append("*" + node.args.vararg.arg)
    elif node.args.kwonlyargs:
        parts.append("*")
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
        if arg.annotation is not None:
            with contextlib.suppress(Exception):
                parts.append(f"{arg.arg}: {ast.unparse(arg.annotation)}")
                continue
        parts.append(arg.arg)
    if node.args.kwarg:
        parts.append("**" + node.args.kwarg.arg)
    if prefix:
        parts.insert(len(node.args.posonlyargs), "/")
    returns = ""
    if node.returns is not None:
        with contextlib.suppress(Exception):
            returns = f" -> {ast.unparse(node.returns)}"
    kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{kind} {node.name}({', '.join(parts)}){returns}"


class ModuleContextTools:
    """Serves the context tools from the modules Pynguin already imported.

    The toolkit is built once per generation query.  It resolves module names
    against :data:`sys.modules` only; source files of already-imported project
    modules are read lazily and cached.
    """

    def __init__(self, module_under_test: ModuleType | None) -> None:
        """Creates the toolkit.

        Args:
            module_under_test: The imported module under test, or None when Pynguin
                could not import it (then the tools answer without context).
        """
        self._module = module_under_test
        self._lock = threading.Lock()
        self._sources: dict[Path, list[str]] = {}
        self._calls = 0

    @classmethod
    def for_module_under_test(cls) -> ModuleContextTools:
        """Builds the toolkit for the configured module under test.

        Returns:
            The toolkit; its tools report that no context is available when the
            module under test is not in :data:`sys.modules`.
        """
        name = config.configuration.module_name
        module = sys.modules.get(name)
        if module is None:
            # ``import_module`` supports aliases; mirror their canonical name here
            # without importing anything.
            with contextlib.suppress(Exception, ValueError):
                from pynguin.utils.naming import canonical_module_name  # noqa: PLC0415

                module = sys.modules.get(canonical_module_name(name))
        return cls(module)

    @property
    def available(self) -> bool:
        """Whether at least the module under test can be inspected."""
        return self._module is not None

    @property
    def calls(self) -> int:
        """How many tool calls this toolkit served."""
        return self._calls

    # ------------------------------------------------------------------
    # Name resolution (memory only, no imports)
    # ------------------------------------------------------------------

    def _resolve(self, module: str | None) -> ModuleType | None:
        """Resolves a module name to an already-imported project module.

        Args:
            module: The dotted module name, or None for the module under test.

        Returns:
            The module, or None if it is not accessible (not imported, or not
            project code).
        """
        if module is None or module in {"", self._module_name()}:
            return self._module
        if not _MODULE_NAME_RE.fullmatch(module):
            return None
        candidate = sys.modules.get(module)
        if candidate is None:
            return None
        # Only project code: a module whose file lies under the project path.
        return candidate if self._is_project_module(candidate) else None

    def _module_name(self) -> str:
        return self._module.__name__ if self._module is not None else ""

    @staticmethod
    def _is_project_module(module: ModuleType) -> bool:
        file_name = getattr(module, "__file__", None)
        project = config.configuration.project_path
        if not file_name or not project:
            return False
        from pathlib import Path  # noqa: PLC0415

        with contextlib.suppress(Exception):
            return Path(file_name).resolve().is_relative_to(Path(project).resolve())
        return False

    # ------------------------------------------------------------------
    # Source access (lazy, cached, project files only)
    # ------------------------------------------------------------------

    def _source_file(self, module: ModuleType) -> Path | None:
        from pathlib import Path  # noqa: PLC0415

        file_name = getattr(module, "__file__", None)
        if not file_name:
            return None
        path = Path(file_name)
        if path.suffix != ".py" or not path.is_file():
            return None
        if module is not self._module and not self._is_project_module(module):
            return None
        return path.resolve()

    def _source_lines(self, module: ModuleType) -> list[str] | None:
        """Returns the module's source lines, reading the file at most once."""
        path = self._source_file(module)
        if path is None:
            return None
        with self._lock:
            lines = self._sources.get(path)
            if lines is None:
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    _logger.debug("Could not read source file %s", path, exc_info=True)
                    return None
                self._sources[path] = lines
            return lines

    # ------------------------------------------------------------------
    # The tools
    # ------------------------------------------------------------------

    def get_module_outline(
        self, module: str | None = None, offset: int = 0, limit: int | None = None
    ) -> str:
        """Lists the definitions of a module with signatures and line numbers.

        Args:
            module: The module name; None for the module under test.
            offset: How many (already seen) definitions to skip; 0 starts at the
                first one.
            limit: How many definitions to list; omit it for the default, and
                either way capped at :data:`OUTLINE_LIMIT`.

        Returns:
            The outline, or a notice that no context is available.
        """
        target = self._resolve(module)
        if target is None:
            return NO_CONTEXT
        lines = self._source_lines(target)
        if lines is None:
            # No readable source: fall back to what is in memory.
            return self.get_api_signatures(module)
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            return self.get_api_signatures(module)
        out: list[str] = []
        for node in tree.body:
            self._outline_node(node, out)
        header = f"# outline of {target.__name__} ({len(lines)} lines"
        if target is self._module:
            header += (
                "; a callable's body is shown by get_function_coverage, its source "
                "is read with read_module"
            )
        header += ")\n"
        if not out:
            return header + f"# {target.__name__}: no top-level definitions"
        try:
            start = max(0, int(offset))
            count = OUTLINE_LIMIT if limit is None else min(OUTLINE_LIMIT, max(1, int(limit)))
        except (TypeError, ValueError):
            start, count = 0, OUTLINE_LIMIT
        page = out[start : start + count]
        if not page:
            return header + f"# no definition beyond position {start} ({len(out)} in total)"
        rest = len(out) - start - len(page)
        footer = (
            f"\n# {rest} more definitions: call again with offset={start + len(page)}"
            if rest
            else "\n# end of the outline"
        )
        return (
            header
            + f"definitions {start + 1}-{start + len(page)} of {len(out)}:\n"
            + "\n".join(page)
            + footer
        )

    def _outline_node(self, node: ast.stmt, out: list[str], indent: str = "") -> None:
        if isinstance(node, ast.ClassDef):
            out.append(f"line {node.lineno:4d} | {indent}class {node.name}")
            for child in node.body:
                self._outline_node(child, out, indent + "  ")
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            out.append(f"line {node.lineno:4d} | {indent}{_signature_of(node)}")
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            with contextlib.suppress(Exception):
                out.append(f"line {node.lineno:4d} | {indent}{ast.unparse(node)[:100]}")

    def get_api_signatures(
        self, module: str | None = None, offset: int = 0, limit: int | None = None
    ) -> str:
        """Shows how to call the public API of a module, one slice of its entries.

        Args:
            module: The module name; None for the module under test.
            offset: How many (already seen) API entries to skip; 0 starts at the
                first one. An entry is one class (with its methods) or function.
            limit: How many entries to list; omit it for the default, and either
                way capped at :data:`API_LIMIT`.

        Returns:
            The API summary, or a notice that no context is available.
        """
        target = self._resolve(module)
        if target is None:
            return NO_CONTEXT
        entries = api_entries(target)
        if not entries:
            return f"# {target.__name__}: no public classes or functions"
        try:
            start = max(0, int(offset))
            count = API_LIMIT if limit is None else min(API_LIMIT, max(1, int(limit)))
        except (TypeError, ValueError):
            start, count = 0, API_LIMIT
        page = entries[start : start + count]
        if not page:
            return f"# {target.__name__}: no API entry beyond position {start}"
        rest = len(entries) - start - len(page)
        footer = (
            f"\n# {rest} more entries: call again with offset={start + len(page)}"
            if rest
            else ""
        )
        shown = "\n".join(page)
        if len(shown) > MAX_RESULT_CHARS:
            shown = _truncate_result("get_api_signatures", shown)
        return (
            f"# public API of {target.__name__}, entries {start + 1}-{start + len(page)}"
            f" of {len(entries)}:\n{shown}{footer}"
        )

    def get_docstrings(
        self,
        symbols: list[str],
        module: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> str:
        """Returns the docstrings of symbols of a module, from its objects in memory.

        Args:
            symbols: The dotted symbol names; ``module`` selects the module's own
                docstring.
            module: The module name; None for the module under test.
            offset: How many (already asked) symbols to skip; 0 starts at the
                first one.
            limit: How many docstrings to return; omit it for the default, and
                either way capped at :data:`MAX_DOCSTRING_SYMBOLS`.

        Returns:
            The docstrings, or a notice that no context is available. Each one
            is capped at :data:`MAX_DOCSTRING_CHARS`: a library docstring that
            continues into examples lives in the source, which ``read_module``
            reads around its line range.
        """
        target = self._resolve(module)
        if target is None:
            return NO_CONTEXT
        import inspect  # noqa: PLC0415

        try:
            start = max(0, int(offset))
            count = (
                MAX_DOCSTRING_SYMBOLS
                if limit is None
                else min(MAX_DOCSTRING_SYMBOLS, max(1, int(limit)))
            )
        except (TypeError, ValueError):
            start, count = 0, MAX_DOCSTRING_SYMBOLS
        asked = list(symbols)[start : start + count]
        out: list[str] = []
        for symbol in asked:
            if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
                out.append(f"{symbol!r}: invalid symbol name")
                continue
            obj = self._resolve_symbol(target, symbol)
            if obj is None:
                out.append(f"{symbol}: not found in {target.__name__}")
                continue
            doc = inspect.getdoc(obj)
            if doc and len(doc) > MAX_DOCSTRING_CHARS:
                doc = (
                    doc[:MAX_DOCSTRING_CHARS]
                    + "\n[docstring truncated: the rest lives in the source, see"
                    " the tool that gave the line range]"
                )
            out.append(f"{symbol}:\n{doc}" if doc else f"{symbol}: (no docstring)")
        if not symbols:
            return "get_docstrings: pass at least one symbol name"
        rest = len(symbols) - start - len(asked)
        if rest:
            out.append(
                f"# {rest} more symbols omitted: call again"
                f" with offset={start + len(asked)}"
            )
        return "\n\n".join(out)

    @staticmethod
    def _resolve_symbol(module: ModuleType, symbol: str) -> Any | None:
        """Resolves a dotted symbol through ``vars()`` only.

        ``vars()`` is used instead of ``getattr`` so that a module-level
        ``__getattr__`` never runs module code while the tracer is inactive.
        """
        if symbol == "module":
            return module
        import types  # noqa: PLC0415

        obj: Any = module
        for part in symbol.split("."):
            if not isinstance(obj, types.ModuleType | type):
                return None
            namespace = vars(obj)
            if part not in namespace:
                return None
            obj = namespace[part]
        return obj

    def read_module(
        self,
        module: str | None = None,
        offset: int | None = None,
        limit: int | None = None,
        grep: str = "",
    ) -> str:
        """Reads numbered lines from a project module's source file.

        Args:
            module: The module name; None for the module under test.
            offset: The line to start reading from, 1-based; omit it to start at
                line 1.
            limit: How many lines to read; omit it for the default, and either
                way capped at :data:`MAX_LINES`.
            grep: Only keep lines containing this text (case-insensitive).

        Returns:
            The numbered lines, or a notice about the invalid or empty range.
        """
        target = self._resolve(module)
        if target is None:
            return NO_CONTEXT
        lines = self._source_lines(target)
        if lines is None:
            return f"read_module: no source file available for {target.__name__}"
        try:
            start = 1 if offset is None else max(1, int(offset))
            count = MAX_LINES if limit is None else max(1, int(limit))
        except (TypeError, ValueError):
            return "error: offset and limit must be integers"
        count = min(count, MAX_LINES)
        if start > len(lines):
            return f"(the file has {len(lines)} lines: offset={start} is out of range)"
        end = min(start + count - 1, len(lines))
        return self._numbered(target, lines, start, end, grep)

    @staticmethod
    def _numbered(target: ModuleType, lines: list[str], start: int, end: int, grep: str) -> str:
        """Formats ``lines[start..end]`` (1-based, inclusive) with line numbers."""
        kept = []
        for number in range(start, end + 1):
            line = lines[number - 1]
            if grep and grep.lower() not in line.lower():
                continue
            kept.append(f"{number:4d} | {line[:MAX_LINE_LEN]}")
        if not kept:
            return f"(no line between {start} and {end} contains {grep!r})"
        return f"# {target.__name__}, lines {start}-{end} of {len(lines)}\n" + "\n".join(kept)

    # ------------------------------------------------------------------
    # Coverage (from the search's latest snapshot)
    # ------------------------------------------------------------------

    def _coverage_report_or_message(self, module: str | None) -> CoverageReport | str:
        """The coverage snapshot usable for a coverage query.

        Args:
            module: The module argument the model passed, if any.

        Returns:
            The latest report, or a message telling the model what to do instead.
        """
        name = module or ""
        if name and name not in {"", self._module_name()}:
            return (
                "get_coverage_overview: coverage is tracked for the module under test "
                f"only, not for {name!r}; omit the module argument."
            )
        report = latest_coverage_report()
        if report is None:
            return (
                "No test has run yet, so there is no coverage to report; get the "
                "module outline and write your tests from it."
            )
        return report

    @staticmethod
    def _coverage_entry(
        annotations: Sequence[Any], name: str, start: int, end: int
    ) -> tuple[float, str]:
        """The overview listing line of one callable, with its diagnosis hint."""
        covered = sum(line.total.covered for line in annotations if start <= line.line_no <= end)
        total = sum(line.total.existing for line in annotations if start <= line.line_no <= end)
        ratio = covered / total if total else 0.0
        text = f"- {name} (lines {start}-{end}): {covered}/{total} statements ({ratio:.0%})"
        hint = _coverage_hint(annotations, start, end)
        return ratio, f"{text}\n  Hint: {hint}" if hint else text

    def get_coverage_overview(self, offset: int = 0, limit: int | None = None) -> str:
        """Shows per-callable coverage, least covered callables first, one slice.

        Args:
            offset: How many (already seen) callables to skip; 0 starts at the
                least covered one.
            limit: How many callables to list; omit it for the default, and
                either way capped at :data:`COVERAGE_LIMIT`.

        Returns:
            The module totals plus at most ``COVERAGE_LIMIT`` callables, or a
            notice.
        """
        report = self._coverage_report_or_message(None)
        if isinstance(report, str):
            return report
        definitions = self._module_definitions()
        if definitions is None:
            return "get_coverage_overview: the module source is not readable."
        entries = [
            self._coverage_entry(report.line_annotations, name, start, end)
            for name, start, end in definitions
        ]
        header = f"# coverage of {report.module}:"
        if report.lines.existing:
            header += f" lines {report.lines.covered}/{report.lines.existing}"
        if report.branches.existing:
            header += f", branches {report.branches.covered}/{report.branches.existing}"
        if not entries:
            return header + "\n# the module defines no inspectable callables"
        entries.sort(key=operator.itemgetter(0, 1))
        try:
            start = max(0, int(offset))
            count = COVERAGE_LIMIT if limit is None else min(COVERAGE_LIMIT, max(1, int(limit)))
        except (TypeError, ValueError):
            start, count = 0, COVERAGE_LIMIT
        page = [text for _, text in entries[start : start + count]]
        if not page:
            return header + f"\n# no callable beyond position {start} ({len(entries)} in total)"
        rest = len(entries) - start - len(page)
        if rest:
            footer = (
                f"\n# {rest} more callables, all better covered: "
                f"call again with offset={start + count}"
            )
        else:
            footer = "\n# end of the list"
        return (
            header + f"\nCallables {start + 1}-{start + len(page)} of {len(entries)}, "
            "least covered first (drill into one with "
            "get_function_coverage(symbol=...)):\n" + "\n".join(page) + footer
        )

    def _module_definitions(self) -> list[tuple[str, int, int]] | None:
        """The module under test's (qualified name, first, last) definitions."""
        if self._module is None:
            return None
        return self._definitions_of(self._module)

    @staticmethod
    def _collect_definitions(
        body: list[ast.stmt], prefix: str, out: list[tuple[str, int, int]]
    ) -> None:
        """Collects (qualified name, first line, last line) of functions and classes.

        A class contributes its own header span only if it has no methods (e.g. an
        enum or dataclass tested through its body); its methods are listed as
        ``Class.method``.
        """
        for node in body:
            if isinstance(node, ast.ClassDef):
                methods: list[tuple[str, int, int]] = []
                ModuleContextTools._collect_definitions(node.body, "", methods)
                if methods:
                    out.extend((f"{prefix}{node.name}.{m}", s, e) for m, s, e in methods)
                else:
                    end = node.end_lineno or node.lineno
                    out.append((f"{prefix}{node.name}", node.lineno, end))
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                end = node.end_lineno or node.lineno
                out.append((f"{prefix}{node.name}", node.lineno, end))

    def get_function_coverage(self, symbol: str, module: str | None = None) -> str:
        """Shows one callable's source lines marked covered or NOT covered.

        Args:
            symbol: The dotted callable name ('Class.method' for a method).
            module: The module name; only the module under test has coverage.

        Returns:
            The annotated lines, or a notice.
        """
        report = self._coverage_report_or_message(module)
        if isinstance(report, str):
            return "get_function_coverage: " + report.removeprefix("get_coverage_overview: ")
        target = self._module
        if target is None:
            return "get_function_coverage: the module under test is not in memory"
        if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
            return "get_function_coverage: invalid symbol name"
        obj = self._resolve_symbol(target, symbol)
        if obj is None:
            return f"get_function_coverage: {symbol!r} not found in the module under test"
        try:
            _, start = inspect.getsourcelines(obj)
            end = start + len(inspect.getsourcelines(obj)[0]) - 1
        except (TypeError, OSError):
            return f"get_function_coverage: no source lines for {symbol!r}"
        lines = self._source_lines(target)
        if lines is None:
            return f"get_function_coverage: no source file for {target.__name__}"
        out = self._annotate_coverage_lines(report, lines, start, end)
        if not out:
            return f"get_function_coverage: no executable line found inside {symbol!r}"
        hint = _coverage_hint(report.line_annotations, start, end)
        header = f"# {symbol}, lines {start}-{end} ('NOT' = never executed)"
        if hint:
            header += f"\n# Hint: {hint}"
        return header + "\n" + "\n".join(out)

    @staticmethod
    def _annotate_coverage_lines(
        report: CoverageReport, lines: list[str], start: int, end: int
    ) -> list[str]:
        """Build the annotated source lines for a coverage report.

        One entry per executable line in ``start..end`` (1-based): the source with
        a NOT marker when the line never ran, plus the branch-outcome counts when
        the line has branches.
        """
        by_line = {annotation.line_no: annotation for annotation in report.line_annotations}
        out = []
        for number in range(start, min(end, len(lines)) + 1):
            annotation = by_line.get(number)
            if annotation is None or annotation.total.existing == 0:
                continue  # not executable (blank lines, decorators, comments)
            mark = "    " if annotation.total.covered else "NOT "
            extra = ""
            if annotation.branches.existing:
                branches = annotation.branches
                extra = f"  <- {branches.covered}/{branches.existing} branch outcomes"
            out.append(f"{number:4d} |{mark}{lines[number - 1][:MAX_LINE_LEN]}{extra}")
        return out

    def find_symbol(self, name: str, limit: int | None = None) -> str:
        """Lists every callable named ``name`` among the accessible project modules.

        Searches the module under test and the already-imported project modules
        (the same memory-only rule as the other tools), matching the short name
        or the dotted name, top-level functions and ``Class.method`` alike.

        Args:
            name: The callable's (possibly dotted) name.
            limit: How many matches to list; omit it for the default, and either
                way capped at :data:`MAX_SYMBOL_RESULTS`.

        Returns:
            One line per match: full dotted name, module, line range; or a notice.
        """
        if not isinstance(name, str) or not _SYMBOL_RE.fullmatch(name):
            return "find_symbol: invalid name"
        try:
            cap = (
                MAX_SYMBOL_RESULTS if limit is None else min(MAX_SYMBOL_RESULTS, max(1, int(limit)))
            )
        except (TypeError, ValueError):
            cap = MAX_SYMBOL_RESULTS
        import types  # noqa: PLC0415

        short = name.rpartition(".")[2] or name
        modules: list[ModuleType] = [
            candidate
            for candidate in ([self._module] if self._module is not None else [])
            + [
                m
                for m in list(sys.modules.values())
                if isinstance(m, types.ModuleType) and m is not self._module
            ]
            if candidate is not None and self._is_accessible(candidate)
        ]
        if not modules:
            return NO_CONTEXT
        out: list[str] = []
        for module in modules:
            definitions = self._definitions_of(module)
            for dotted, start, end in definitions or []:
                if dotted in {name, short} or dotted.rpartition(".")[2] == short:
                    out.append(f"- {module.__name__}.{dotted} (lines {start}-{end})")
                    if len(out) >= cap:
                        return "\n".join(out) + "\n- ... (more matches suppressed)"
        if not out:
            return f"find_symbol: no callable named {name!r} in the accessible modules"
        return f"# matches for {name!r}\n" + "\n".join(out)

    def _is_accessible(self, module: ModuleType) -> bool:
        """Whether a module may be searched: the SUT or project code."""
        return module is self._module or self._is_project_module(module)

    def _definitions_of(self, module: ModuleType) -> list[tuple[str, int, int]] | None:
        """The (qualified name, first, last) definitions of one module, from its file."""
        lines = self._source_lines(module)
        if lines is None:
            return None
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            return None
        definitions: list[tuple[str, int, int]] = []
        self._collect_definitions(tree.body, "", definitions)
        return definitions

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def schemas(self) -> list[dict]:
        """Returns the OpenAI tool schemas of the context tools.

        Returns:
            The schemas of all of them; the harness always offers the full set.
        """
        return list(TOOL_SCHEMAS)

    def call(self, name: str, arguments: dict) -> str:
        """Executes one tool call and returns its result for the model.

        Args:
            name: The tool name.
            arguments: The JSON-decoded arguments from the model.

        Returns:
            The tool result; errors are described to the model instead of raised.
            Results over :data:`MAX_RESULT_CHARS` are cut at a line boundary with
            a pointer to continue reading, so no single answer can flood the
            conversation.
        """
        self._calls += 1
        handlers: dict[str, Callable[..., str]] = {
            "get_module_outline": self.get_module_outline,
            "get_api_signatures": self.get_api_signatures,
            "get_docstrings": self.get_docstrings,
            "read_module": self.read_module,
            "get_coverage_overview": self.get_coverage_overview,
            "get_function_coverage": self.get_function_coverage,
            "find_symbol": self.find_symbol,
        }
        handler = handlers.get(name)
        if handler is None:
            return f"error: unknown tool {name!r}"
        if not isinstance(arguments, dict):
            return "error: tool arguments must be a JSON object"
        try:
            result = handler(**_coerce_arguments(arguments))
        except TypeError as error:
            # A small model mis-shaped the arguments (e.g. a JSON list sent as a
            # string): answer with the exact call shape instead of a bare error
            # the model would only repeat.
            return f"error: {error}. Correct call shape: {_call_shape(name, handler)}"
        except Exception as error:  # noqa: BLE001
            # The model sees the error and can correct its arguments.
            return f"error: {error}"
        return _truncate_result(name, result)
