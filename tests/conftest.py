"""Test bootstrap.

InvokeAI loads a node pack as a *top-level* package whose ``__path__`` is the
repository root (see ``invokeai/app/invocations/load_custom_nodes.py``), which is
what makes the pack's relative imports (``from ..utils import ...``) resolve.

The repository directory is named ``tts-node``, which is not a valid Python
identifier, so these tests register the pack under a valid alias and import
through it. That reproduces InvokeAI's structure rather than working around it,
so a relative import that would break in InvokeAI breaks here too.

The pack's ``__init__.py`` is deliberately *not* executed: it imports the node
modules, which need ``invokeai``. Registering the package path is enough for the
relative imports the tests exercise.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACK_NAME = "tts_node_pack"

# `vendor/`, `utils/` and `nodes/` are also importable as top-level packages when
# the repository root is on the path, which the vendored-package tests rely on.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if PACK_NAME not in sys.modules:
    _module = types.ModuleType(PACK_NAME)
    _module.__path__ = [str(REPO_ROOT)]
    _module.__package__ = PACK_NAME
    sys.modules[PACK_NAME] = _module
