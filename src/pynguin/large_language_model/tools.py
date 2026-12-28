# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""The tools the LLM agent offers the model while it generates tests."""

from __future__ import annotations

import ast
import inspect
import logging
import operator
import re
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynguin.utils.report import CoverageReport, LineAnnotation

_logger = logging.getLogger(__name__)

MAX_LINES = 400
MAX_LINE_LEN = 400
COVERAGE_LIMIT = 15
OUTLINE_LIMIT = 100
MODULES_LIMIT = 100
MAX_RESULT_CHARS = 25000

_SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")

NO_CONTEXT = (
    "No context available: the module under test was not imported, "
    "so it is not accessible to the context tools."
)

_OFFSET_HINT = "call this tool again with offset set past the last entry you saw"

_NO_TESTS_MESSAGE = (
    "No test has run yet, so there is no coverage to report. Get "
    "the module outline and write your tests from it."
)


class Tool(Protocol):
    """One tool of a test-generation conversation.

    The schema is what the model is offered: calling the tool with the
    JSON-decoded arguments of a model's call returns the result message for
    the model, errors described to it rather than raised.
    """

    schema: dict[str, Any]

    def __call__(self, **arguments: Any) -> str:
        """Answers one call of this tool with the model's JSON arguments.

        Args:
            **arguments: The model's JSON-decoded arguments.

        Returns:
            The result message for the model, or an error description.
        """
        ...


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Builds an OpenAI function-calling schema for one harness tool.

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
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _target(
    analysed_modules: dict[str, ModuleType],
    module_under_test: str,
    name: str,
) -> ModuleType | str:
    """The module a tool call targets, or an error message for the model.

    Args:
        analysed_modules: The modules the analysis loaded, by name.
        module_under_test: The name of the module under test.
        name: The ``module`` argument of the call; "" targets the module under test.

    Returns:
        The targeted module, or the message refusing a module the analysis
        did not load for the module under test.
    """
    if module_under_test not in analysed_modules:
        return NO_CONTEXT

    if not name:
        return analysed_modules[module_under_test]

    module = analysed_modules.get(name)

    if module is not None:
        return module

    return f"module {name!r} was not loaded when analysing the module under test"


def _source_file(module: ModuleType) -> Path | None:
    """The source file of the module, or None when there is none to read.

    Args:
        module: The module to read.

    Returns:
        The source file path, or None when the module has no source file.
    """
    file_name = getattr(module, "__file__", None)

    if not file_name:
        return None

    path = Path(file_name)

    if path.suffix != ".py" or not path.is_file():
        return None

    return path.resolve()


def _source_lines(module: ModuleType) -> list[str] | None:
    """The module's source lines, read from its file."""
    path = _source_file(module)

    if path is None:
        return None

    try:
        return path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        _logger.debug("Could not read source file %s", path, exc_info=True)
        return None


def _coverage_hint(annotations: list[LineAnnotation], start: int, end: int) -> str:
    """Diagnoses one callable's coverage the way the iteration prompts phrase it.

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
            "Never reached: the setup likely fails before the call is made. "
            "Construct valid inputs/state and invoke it directly"
        )

    missing = [
        f"line {line.line_no} took {line.branches.covered}/{line.branches.existing} outcomes"
        for line in inside
        if line.branches.existing > line.branches.covered
    ]

    if missing:
        return (
            "Partially covered: "
            + ", ".join(missing[:6])
            + ". Find the input that takes the missing outcome"
        )

    uncovered = [line.line_no for line in inside if line.total.existing and not line.total.covered]
    listed = ", ".join(str(line) for line in uncovered[:10])

    return f"Lines {listed} never executed. What input reaches them?" if uncovered else ""


def _truncate_result(result: str, how: str) -> str:
    """Caps one tool result at ``MAX_RESULT_CHARS`` with a continuation.

    Args:
        result: The full tool result.
        how: How the model fetches the rest, in the tool's own terms.

    Returns:
        The result, or its head up to a line boundary plus ``how``.
    """
    if len(result) <= MAX_RESULT_CHARS:
        return result

    head = result[:MAX_RESULT_CHARS]
    cut = head.rfind("\n")

    if cut > 0:
        head = head[:cut]

    shown = head.count("\n") + 1

    return head + f"\n[output truncated after {shown} lines: {how} to continue]"


def _paginate(
    items: list[Any],
    offset: int,
    limit: int | None,
    cap: int,
    noun: str,
    *,
    more: str = "",
) -> tuple[int, list[Any], str]:
    """Pages one tool's listing through the call's offset and limit.

    Args:
        items: The full listing, in the order the tool shows it.
        offset: How many (already seen) entries to skip; unusable values page
            from the top.
        limit: How many entries to show; None takes the cap.
        cap: The most entries one page shows.
        noun: What one entry is called, e.g. "name"; the notices pluralize it.
        more: A note on the rest, appended to the notice pointing at it.

    Returns:
        The position the page starts at, the page's entries, and the note that
        follows them: where the rest is, or that the listing ended.
    """
    try:
        start = max(0, int(offset))
        count = cap if limit is None else min(cap, max(1, int(limit)))
    except (TypeError, ValueError):
        start = 0
        count = cap

    page = items[start : start + count]
    rest = len(items) - start - len(page)

    if not page:
        return start, page, f"\n# no {noun} beyond position {start} ({len(items)} in total)"

    if rest:
        again = f"call again with offset={start + len(page)}"
        return start, page, f"\n# {rest} more {noun}s{more}: {again}"

    return start, page, "\n# end of the list"


class ListModulesTool:
    """The ``list_modules`` tool: the names the analysis loaded."""

    schema = _tool(
        "list_modules",
        "List the modules loaded while analysing the module under test. "
        f"Lists at most {MODULES_LIMIT} names, `offset` pages past the ones you "
        "already saw.",
        {
            "offset": {
                "type": "integer",
                "description": "How many names to skip (0-based).",
            },
            "limit": {
                "type": "integer",
                "description": f"How many names to list, at most {MODULES_LIMIT}.",
            },
            "grep": {
                "type": "string",
                "description": (
                    "Only keep names containing this case-insensitive text, "
                    "e.g. a package prefix to find its submodules."
                ),
            },
        },
        [],
    )

    def __init__(self, module_under_test: str, analysed_modules: dict[str, ModuleType]) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test; when it is
                not among the analysed modules, the tool answers without context.
            analysed_modules: The modules the test cluster analysed, by name (the
                module under test plus its transitive imports).
        """
        self._module_name = module_under_test
        self._analysed_modules = analysed_modules

    def __call__(self, offset: int = 0, limit: int | None = None, grep: str = "") -> str:
        """Lists the analysed modules by name.

        Args:
            offset: How many (already seen) names to skip; 0 starts at the first one.
            limit: How many names to list; omit it for the default, and either
                way capped at ``MODULES_LIMIT``.
            grep: Only keep names containing this text (case-insensitive).

        Returns:
            The names, or a notice that no context is available.
        """
        if self._module_name not in self._analysed_modules:
            return NO_CONTEXT

        names = sorted(self._analysed_modules)

        if grep:
            names = [name for name in names if grep.lower() in name.lower()]

        if not names:
            return f"(no analysed module name contains {grep!r})"

        start, page, footer = _paginate(names, offset, limit, MODULES_LIMIT, "name")
        header = f"# modules analysed for `{self._module_name}`"

        if not page:
            return header + footer

        return _truncate_result(
            header
            + f"\nnames {start + 1}-{start + len(page)} of {len(names)}:\n"
            + "\n".join(f"  {name}" for name in page)
            + footer,
            _OFFSET_HINT,
        )


class GetModuleOutlineTool:
    """The ``get_module_outline`` tool: a module's symbols and body ranges."""

    schema = _tool(
        "get_module_outline",
        "List the symbols of a module with their signature and the line range "
        "of their body, e.g. '1-13 | def foo(bar: str) -> int'. Use it to find "
        "out what the module defines and which source lines to read. Lists at "
        f"most {OUTLINE_LIMIT} definitions, `offset` pages past the ones you "
        "already saw.",
        {
            "module": {
                "type": "string",
                "description": (
                    "Name of the module to list, omit it for the module under "
                    "test. Only the module under test and the modules loaded when "
                    "analysing it can be listed."
                ),
            },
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
    )

    def __init__(self, module_under_test: str, analysed_modules: dict[str, ModuleType]) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test; when it is
                not among the analysed modules, the tool answers without context.
            analysed_modules: The modules the test cluster analysed, by name (the
                module under test plus its transitive imports).
        """
        self._module_name = module_under_test
        self._analysed_modules = analysed_modules

    def __call__(self, module: str = "", offset: int = 0, limit: int | None = None) -> str:
        """Lists the module's symbols with signatures and body line ranges.

        Args:
            module: The module to list: "" lists the module under test, a name
                must be a module the analysis loaded for it.
            offset: How many (already seen) definitions to skip, 0 starts at the
                first one.
            limit: How many definitions to list, omit it for the default, and
                either way capped at ``OUTLINE_LIMIT``.

        Returns:
            The outline, or a notice that no context is available.
        """
        target = _target(self._analysed_modules, self._module_name, module)
        if isinstance(target, str):
            return target

        lines = _source_lines(target)
        if lines is None:
            return f"get_module_outline: no source file available for {target.__name__}"

        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            return f"get_module_outline: the source of {target.__name__} does not parse"

        definitions: list[str] = []
        for node in tree.body:
            self._outline_node(node, definitions)

        header = (
            f"# outline of {target.__name__} ({len(lines)} lines; the "
            "line range is the symbol's body, shown by get_function_coverage "
            "or read with read_module)\n"
        )
        if not definitions:
            return header + f"# {target.__name__}: no top-level definitions"

        start, page, footer = _paginate(definitions, offset, limit, OUTLINE_LIMIT, "definition")

        if not page:
            return header + footer

        return _truncate_result(
            header
            + f"definitions {start + 1}-{start + len(page)} of {len(definitions)}:\n"
            + "\n".join(page)
            + footer,
            _OFFSET_HINT,
        )

    @staticmethod
    def _outline_node(node: ast.stmt, out: list[str], indent: str = "") -> None:
        """Appends one node's outline to the list, recursing into classes.

        Args:
            node: The AST node to outline.
            out: The list to append the outline to.
            indent: The current indentation level.
        """
        end = node.end_lineno or node.lineno

        if isinstance(node, ast.ClassDef):
            out.append(f"{node.lineno}-{end} | {indent}class {node.name}")

            for child in node.body:
                GetModuleOutlineTool._outline_node(child, out, indent + "  ")
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            out.append(f"{node.lineno}-{end} | {indent}{GetModuleOutlineTool._signature_of(node)}")
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            out.append(f"{node.lineno} | {indent}{ast.unparse(node)[:100]}")

    @staticmethod
    def _signature_of(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        """Renders a compact signature line for a parsed function definition.

        Args:
            node: The function or method node.

        Returns:
            One line like ``def name(a, b: int) -> str``.
        """
        parts: list[str] = []

        if node.args.vararg:
            parts.append("*" + node.args.vararg.arg)
        elif node.args.kwonlyargs:
            parts.append("*")

        for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
            if arg.annotation is not None:
                parts.append(f"{arg.arg}: {ast.unparse(arg.annotation)}")
            else:
                parts.append(arg.arg)

        if node.args.kwarg:
            parts.append("**" + node.args.kwarg.arg)
        if node.args.posonlyargs:
            parts.insert(len(node.args.posonlyargs), "/")

        returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
        kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"

        return f"{kind} {node.name}({', '.join(parts)}){returns}"


class ReadModuleTool:
    """The ``read_module`` tool: numbered lines of a module's source."""

    schema = _tool(
        "read_module",
        "Read numbered lines from the source file of a module; lines longer "
        f"than {MAX_LINE_LEN} characters are truncated. `offset` "
        f"is the line to start reading from and `limit` how many lines to read; "
        f"both omitted reads from the top of the file. A read never returns "
        f"more than {MAX_LINES} lines: use the outline's line numbers to read "
        "the body of the function you are testing, or the `grep` parameter, rather than "
        "walking the whole file.",
        {
            "module": {
                "type": "string",
                "description": (
                    "Name of the module to read, omit it for the module under "
                    "test. Only the module under test and the modules loaded when "
                    "analysing it can be read."
                ),
            },
            "offset": {
                "type": "integer",
                "description": "The line to start reading from (1-based).",
            },
            "limit": {
                "type": "integer",
                "description": f"How many lines to read, at most {MAX_LINES}.",
            },
            "grep": {
                "type": "string",
                "description": "Only keep lines containing this case-insensitive text.",
            },
        },
        [],
    )

    def __init__(self, module_under_test: str, analysed_modules: dict[str, ModuleType]) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test; when it is
                not among the analysed modules, the tool answers without context.
            analysed_modules: The modules the test cluster analysed, by name (the
                module under test plus its transitive imports).
        """
        self._module_name = module_under_test
        self._analysed_modules = analysed_modules

    def __call__(
        self,
        module: str = "",
        offset: int | None = None,
        limit: int | None = None,
        grep: str = "",
    ) -> str:
        """Reads numbered lines from the module's source file.

        Args:
            module: The module to read, "" reads the module under test, a name
                must be a module the analysis loaded for it.
            offset: The line to start reading from, 1-based; omit it to start
                at line 1.
            limit: How many lines to read; omit it for the default, and either
                way capped at ``MAX_LINES``.
            grep: Only keep lines containing this text (case-insensitive).

        Returns:
            The numbered lines, or a notice about the invalid or empty range.
        """
        target = _target(self._analysed_modules, self._module_name, module)

        if isinstance(target, str):
            return target

        lines = _source_lines(target)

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

        return _truncate_result(
            self._numbered(target, lines, start, end, grep),
            "read the lines of the callable you are about to test (their"
            " numbers are in the outline), not the next chunk of the file",
        )

    @staticmethod
    def _numbered(target: ModuleType, lines: list[str], start: int, end: int, grep: str) -> str:
        """Formats ``lines[start..end]`` (1-based, inclusive) with line numbers.

        Args:
            target: The module whose lines are read.
            lines: The module's source lines.
            start: The first line to read, 1-based.
            end: The last line to read, 1-based.
            grep: Only keep lines containing this text (case-insensitive).

        Returns:
            The numbered lines, or a notice about the invalid or empty range.
        """
        kept = []

        for number in range(start, end + 1):
            line = lines[number - 1]

            if grep and grep.lower() not in line.lower():
                continue

            kept.append(f"{number:4d} | {line[:MAX_LINE_LEN]}")

        if not kept:
            return f"(no line between {start} and {end} contains {grep!r})"

        return f"# {target.__name__}, lines {start}-{end} of {len(lines)}\n" + "\n".join(kept)


class GetCoverageOverviewTool:
    """The ``get_coverage_overview`` tool: per-callable coverage, worst first."""

    schema = _tool(
        "get_coverage_overview",
        "Show the coverage the current test suite reached: the module totals "
        "and the callables (function, method or constructor) with their "
        "statement coverage and start-to-end line range, least covered first. "
        "`offset` is the position to start listing from and `limit` how many to "
        f"list (default and maximum {COVERAGE_LIMIT}). Use it to pick which "
        "callable increases coverage the most, drill into it with "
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
    )

    def __init__(
        self,
        module_under_test: str,
        module: ModuleType | None,
        get_coverage: Callable[[], CoverageReport | None],
    ) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test.
            module: The module under test itself, the overview lists its
                definitions from its source file.
            get_coverage: The session's current coverage report, or None while
                no test has run.
        """
        self._module_name = module_under_test
        self._module = module
        self._get_coverage = get_coverage

    def __call__(self, offset: int = 0, limit: int | None = None) -> str:
        """Shows per-callable coverage, least covered callables first, one slice.

        Args:
            offset: How many (already seen) callables to skip, 0 starts at the
                least covered one.
            limit: How many callables to list, omit it for the default, and
                either way capped at ``COVERAGE_LIMIT``.

        Returns:
            The module totals plus at most ``COVERAGE_LIMIT`` callables, or a
            notice.
        """
        report = self._get_coverage()

        if report is None:
            return _NO_TESTS_MESSAGE

        definitions = self._definitions_of()
        if definitions is None:
            return "get_coverage_overview: the module source is not readable."

        entries = [
            self._entry(report.line_annotations, name, start, end)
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

        start, page, footer = _paginate(
            entries, offset, limit, COVERAGE_LIMIT, "callable", more=", all better covered"
        )
        page = [text for _, text in page]

        if not page:
            return header + footer

        return _truncate_result(
            header + f"\nCallables {start + 1}-{start + len(page)} of {len(entries)}, "
            "least covered first (drill into one with "
            "get_function_coverage(symbol=...)):\n" + "\n".join(page) + footer,
            _OFFSET_HINT,
        )

    def _entry(
        self,
        annotations: list[LineAnnotation],
        name: str,
        start: int,
        end: int,
    ) -> tuple[float, str]:
        """The overview listing line of one callable, with its diagnosis hint.

        Args:
            annotations: The report's line annotations.
            name: The callable's qualified name.
            start: The callable's first line.
            end: The callable's last line.

        Returns:
            The coverage ratio and the overview line, with a hint when the
            callable is not fully covered.
        """
        covered = sum(line.total.covered for line in annotations if start <= line.line_no <= end)
        total = sum(line.total.existing for line in annotations if start <= line.line_no <= end)
        ratio = covered / total if total else 0.0
        text = f"- {name} (lines {start}-{end}): {covered}/{total} statements ({ratio:.0%})"
        hint = _coverage_hint(annotations, start, end)

        return ratio, f"{text}\n  Hint: {hint}" if hint else text

    def _definitions_of(self) -> list[tuple[str, int, int]] | None:
        """The (qualified name, first, last) definitions of the module, from its file.

        Returns:
            A list of (qualified name, first line, last line) tuples, or None if the
            module's source cannot be retrieved.
        """
        if self._module is None:
            return None

        lines = _source_lines(self._module)

        if lines is None:
            return None

        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            return None

        definitions: list[tuple[str, int, int]] = []
        self._collect_definitions(tree.body, "", definitions)

        return definitions

    @staticmethod
    def _collect_definitions(
        body: list[ast.stmt],
        prefix: str,
        out: list[tuple[str, int, int]],
    ) -> None:
        """Collects (qualified name, first line, last line) of functions and classes.

        Args:
            body: The AST nodes to inspect.
            prefix: The qualified name prefix for nested definitions.
            out: The list to append the definitions to.
        """
        for node in body:
            if isinstance(node, ast.ClassDef):
                methods: list[tuple[str, int, int]] = []
                GetCoverageOverviewTool._collect_definitions(node.body, "", methods)

                if methods:
                    out.extend((f"{prefix}{node.name}.{m}", s, e) for m, s, e in methods)
                else:
                    end = node.end_lineno or node.lineno
                    out.append((f"{prefix}{node.name}", node.lineno, end))

            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                end = node.end_lineno or node.lineno
                out.append((f"{prefix}{node.name}", node.lineno, end))


class GetFunctionCoverageTool:
    """The ``get_function_coverage`` tool: one callable, line by line."""

    schema = _tool(
        "get_function_coverage",
        "Show one callable line by line: each of its source lines marked "
        "'+' (executed) or '-' (never executed), with the branch outcomes per line when the "
        "line has branches (e.g. '1/2 branches' means one of its two branch "
        "outcomes was never taken). Use it to write tests that hit exactly the "
        "missing lines and branch outcomes.",
        {
            "symbol": {
                "type": "string",
                "description": (
                    "Name of the callable, e.g. 'moving_average' or 'Statistics.mean' for a method."
                ),
            },
        },
        ["symbol"],
    )

    def __init__(
        self,
        module_under_test: str,
        module: ModuleType | None,
        get_coverage: Callable[[], CoverageReport | None],
    ) -> None:
        """Creates the tool.

        Args:
            module_under_test: The name of the module under test.
            module: The module under test itself, the overview lists its
                definitions from its source file.
            get_coverage: The session's current coverage report, or None while
                no test has run.
        """
        self._module_name = module_under_test
        self._module = module
        self._get_coverage = get_coverage

    def __call__(self, symbol: str) -> str:
        """Shows one callable's source lines marked '+' (executed) or '-' (never).

        Args:
            symbol: The dotted callable name ('Class.method' for a method).

        Returns:
            The annotated lines, or a notice.
        """
        report = self._get_coverage()

        if report is None:
            return "get_function_coverage: " + _NO_TESTS_MESSAGE

        if self._module is None:
            return "get_function_coverage: the module under test is not in memory"

        if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
            return "get_function_coverage: invalid symbol name"

        obj = self._resolve_symbol(self._module, symbol)
        if obj is None:
            return f"get_function_coverage: {symbol!r} not found in the module under test"

        try:
            _, start = inspect.getsourcelines(obj)
            end = start + len(inspect.getsourcelines(obj)[0]) - 1
        except (TypeError, OSError):
            return f"get_function_coverage: no source lines for {symbol!r}"

        lines = _source_lines(self._module)
        if lines is None:
            return f"get_function_coverage: no source file for {self._module_name}"

        out = self._annotate_coverage_lines(report, lines, start, end)
        if not out:
            return f"get_function_coverage: no executable line found inside {symbol!r}"

        hint = _coverage_hint(report.line_annotations, start, end)
        header = f"# {symbol}, lines {start}-{end} ('-' = never executed, '+' = executed)"

        if hint:
            header += f"\n# Hint: {hint}"

        return _truncate_result(
            header + "\n" + "\n".join(out),
            "call this tool again for a smaller part (e.g. fewer symbols)",
        )

    @staticmethod
    def _resolve_symbol(module: ModuleType, symbol: str) -> Any | None:
        """Resolves a dotted symbol through ``vars()`` only.

        ``vars()`` is used instead of ``getattr`` so that a module-level
        ``__getattr__`` never runs module code while the tracer is inactive.

        Args:
            module: The module to resolve the symbol in.
            symbol: The dotted symbol name.

        Returns:
            The resolved object, or None when the symbol is not found.
        """
        obj: Any = module

        for part in symbol.split("."):
            if not isinstance(obj, ModuleType | type):
                return None

            namespace = vars(obj)

            if part not in namespace:
                return None

            obj = namespace[part]

        return obj

    @staticmethod
    def _annotate_coverage_lines(
        report: CoverageReport,
        lines: list[str],
        start: int,
        end: int,
    ) -> list[str]:
        """Build the annotated source lines for a coverage report.

        Args:
            report: The coverage report to annotate.
            lines: The module's source lines.
            start: The first line of the callable.
            end: The last line of the callable.

        Returns:
            The annotated lines, or an empty list when the callable has no
            executable lines.
        """
        by_line = {annotation.line_no: annotation for annotation in report.line_annotations}
        out = []

        for number in range(start, min(end, len(lines)) + 1):
            annotation = by_line.get(number)

            if annotation is None or annotation.total.existing == 0:
                continue  # not executable (blank lines, decorators, comments)

            mark = "+ " if annotation.total.covered else "- "
            extra = ""

            if annotation.branches.existing:
                branches = annotation.branches
                extra = f"  <- {branches.covered}/{branches.existing} branch outcomes"

            out.append(f"{number:4d} |{mark}{lines[number - 1][:MAX_LINE_LEN]}{extra}")

        return out
