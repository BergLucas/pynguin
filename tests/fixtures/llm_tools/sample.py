#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#

"""A sample module for the LLM context tools."""


CONSTANT = 3


def add(a, b):
    """Add two numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    return a + b


class Calc:
    """A calculator."""

    def mul(self, x, y):
        """Multiply."""
        return x * y
