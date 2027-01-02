# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Experimental, declarative Kit composition on an executor-owned workload.

Resolution downloads only public OCI metadata and never executes Kit code.
The returned plan is the input to build/guest lifecycle facilities, not a
claim of Docker Sandbox security equivalence.
"""

from ._resolve import resolve_kit
from ._types import KitPlan

__all__ = ["KitPlan", "resolve_kit"]
