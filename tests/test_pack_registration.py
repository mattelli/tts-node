"""The pack's entry point: both nodes are registered when the pack loads.

.. important::
   This test imports ``invokeai`` (the nodes subclass ``BaseInvocation``), so it
   must run **inside the InvokeAI environment**. Elsewhere it skips itself.

It also exercises the pack's own ``__init__.py``, which is what InvokeAI executes
when it loads the pack -- so a relative import that would break there breaks here.
"""

from __future__ import annotations

import importlib.util

import pytest

requires_invokeai = pytest.mark.skipif(
    importlib.util.find_spec("invokeai") is None,
    reason="not in the InvokeAI environment (invokeai is not installed)",
)


@requires_invokeai
def test_the_pack_entry_point_registers_both_nodes() -> None:
    """Loading the pack's ``__init__`` must register both invocations.

    The pack is loaded the way InvokeAI loads it: as a top-level package whose
    ``__path__`` is the repository root. ``conftest`` registers that package but
    deliberately does not execute its ``__init__`` (which needs ``invokeai``), so
    this test executes it here.
    """
    import importlib
    from pathlib import Path

    from invokeai.app.invocations.baseinvocation import InvocationRegistry

    # Run the pack's real entry point, which is what InvokeAI executes on load.
    importlib.import_module("tts_node_pack")
    entry_point = Path(__file__).resolve().parent.parent / "__init__.py"
    exec(compile(entry_point.read_text(), str(entry_point), "exec"), vars(importlib.import_module("tts_node_pack")))

    assert InvocationRegistry.get_invocation_for_type("qwen3_tts_custom_voice") is not None
    assert InvocationRegistry.get_invocation_for_type("ltx2_encode_audio") is not None


def test_the_shipped_workflow_is_well_formed() -> None:
    """The example workflow must be importable: it needs `nodes` and `edges`, and
    every edge and form field must name a node that exists."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "workflows" / "tts_to_video_ltx2.json"
    workflow = json.loads(path.read_text())

    assert "nodes" in workflow and "edges" in workflow

    node_ids = {node["id"] for node in workflow["nodes"]}
    for edge in workflow["edges"]:
        assert edge["source"] in node_ids, f"edge source {edge['source']} is not a node"
        assert edge["target"] in node_ids, f"edge target {edge['target']} is not a node"

    for element in workflow["form"]["elements"].values():
        if element["type"] == "node-field":
            node_id = element["data"]["fieldIdentifier"]["nodeId"]
            assert node_id in node_ids, f"form field names missing node {node_id}"

    # The two nodes this pack contributes must be present.
    assert "qwen3_tts_custom_voice" in {node["data"].get("type") for node in workflow["nodes"]}
    assert "ltx2_encode_audio" in {node["data"].get("type") for node in workflow["nodes"]}
