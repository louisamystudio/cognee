"""G2 fix proof — Entity-id lane isolation (PURE FUNCTION, no engine, no DB).

Root cause (proven, peer-approved): cognee derived Entity node id = uuid5(NAMESPACE_OID,
name.lower()) -- NAME ALONE -- so an entity named in an agent_memory turn-card collapsed
onto the SAME graph node as the same-named entity in a document. On the second cognify
neo4j MERGEs by id, unions belongs_to_set (the node joins the doc NodeSet) and overwrites
`description` with memory-lane text => doc graphs got polluted by conversation text.

The fix threads an optional `lane` discriminator (derived from the `lane:` NodeSet tag(s))
into generate_node_id for Entity ids only. This test asserts:

  (a) same name + same lane  -> SAME id      (intra-lane / cross-document dedup preserved)
  (b) same name + DIFFERENT lane -> DIFFERENT id   (the G2 collision is fixed)
  (c) the live collision case from evidence ("asce" in agent_memory vs in a doc dataset)
      now diverges
  (d) BACKWARD COMPAT: the no-lane (legacy) form reproduces the exact live colliding ids
      from the G2 evidence -- proving every un-namespaced caller (NodeSet ids, EntityType
      ids, triplet/timestamp/chunk ids) is byte-identical to pre-patch and only the Entity
      path changes.

Plus an edge-integrity guard: lane-namespacing entity NODE ids but not edge ENDPOINT ids
would make _populate_node_relations silently drop every entity-entity edge. We assert
relations survive lane namespacing through the real expand_with_nodes_and_edges code path
(mock resolver, no DB).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

from cognee.infrastructure.engine.utils.generate_node_id import generate_node_id
from cognee.modules.graph.utils.expand_with_nodes_and_edges import (
    _extract_lane,
    expand_with_nodes_and_edges,
)
from cognee.shared.data_models import Edge as KGEdge
from cognee.shared.data_models import KnowledgeGraph, Node

# Live ids captured from D:\LouisAmy-Derived\ops\gatefix-20260613\G2\ (the colliding nodes).
LEGACY_ASCE_ID = UUID("6f08a6ab-fd62-5c19-85a0-b5e8adf813fc")
LEGACY_ASCE_716_ID = UUID("906af90c-ae07-55ee-959f-11268d041219")

DOC_LANE = "lane:mineru_structured"
MEMORY_LANE = "lane:agent_memory"


# ---------------------------------------------------------------------------
# (d) BACKWARD COMPAT — the strongest call-site-safety evidence.
# Every currently-persisted id is the no-lane form; if these change, an
# un-namespaced caller would have shifted. They reproduce the live evidence ids.
# ---------------------------------------------------------------------------
def test_no_lane_form_is_byte_identical_to_legacy_live_ids():
    assert generate_node_id("asce") == LEGACY_ASCE_ID
    assert generate_node_id("asce_7-16") == LEGACY_ASCE_716_ID
    # Explicit None is identical to omitting the arg (default).
    assert generate_node_id("asce", None) == LEGACY_ASCE_ID
    assert generate_node_id("asce", lane=None) == LEGACY_ASCE_ID


# ---------------------------------------------------------------------------
# (a) same name + same lane -> SAME id (dedup preserved, incl. cross-document).
# ---------------------------------------------------------------------------
def test_same_name_same_lane_merges():
    # Two different documents, same lane -> entity 'asce' must still resolve to one node.
    doc1 = generate_node_id("asce", DOC_LANE)
    doc2 = generate_node_id("asce", DOC_LANE)
    assert doc1 == doc2

    # Within agent_memory, the same entity name across turns/sessions still merges.
    mem1 = generate_node_id("asce", MEMORY_LANE)
    mem2 = generate_node_id("asce", MEMORY_LANE)
    assert mem1 == mem2


# ---------------------------------------------------------------------------
# (b) same name + DIFFERENT lane -> DIFFERENT id (collision fixed, general case).
# ---------------------------------------------------------------------------
def test_same_name_different_lane_diverges():
    doc = generate_node_id("asce", DOC_LANE)
    mem = generate_node_id("asce", MEMORY_LANE)
    assert doc != mem


# ---------------------------------------------------------------------------
# (c) the exact live G2 collision case now diverges between lanes.
# ---------------------------------------------------------------------------
def test_live_g2_collision_case_now_diverges():
    # The memory-lane 'asce' (which carried the "driver swap" ops description) must no
    # longer share an id with the document-lane 'asce' org entity.
    mem_asce = generate_node_id("asce", MEMORY_LANE)
    doc_asce = generate_node_id("asce", DOC_LANE)
    assert mem_asce != doc_asce
    # The doc-lane entity keeps its meaning isolated; the memory-lane entity moves OFF
    # the legacy colliding id.
    assert mem_asce != LEGACY_ASCE_ID
    assert doc_asce != LEGACY_ASCE_ID  # doc lane is also namespaced (clean re-cognify)

    # Same for the second named phrase's entity ('asce_7-16').
    assert generate_node_id("asce_7-16", MEMORY_LANE) != generate_node_id(
        "asce_7-16", DOC_LANE
    )
    assert generate_node_id("asce_7-16", MEMORY_LANE) != LEGACY_ASCE_716_ID


# ---------------------------------------------------------------------------
# _extract_lane behaviour — the discriminator selection rule.
# ---------------------------------------------------------------------------
def _ns(name):
    return SimpleNamespace(name=name)


def test_extract_lane_selects_only_lane_tags_not_doc_or_session():
    # The live decisive node carried BOTH lanes + doc/session/date/agent tags.
    belongs = [
        _ns("lane:agent_memory"),
        _ns("kind:turn"),
        _ns("project:LA-Studio-cognee-mineru-docker-wslg"),
        _ns("session:5ede2a3c"),
        _ns("date:20260609"),
        _ns("agent:claude_code"),
        _ns("lane:mineru_structured"),
        _ns("doc:34517557"),
    ]
    lane = _extract_lane(belongs)
    # Only lane: tags, sorted + deduped. NOT doc:/session:/date:.
    assert lane == "lane:agent_memory,lane:mineru_structured"
    assert "doc:" not in lane
    assert "session:" not in lane


def test_extract_lane_none_when_no_lane_tag():
    assert _extract_lane(None) is None
    assert _extract_lane([]) is None
    assert _extract_lane([_ns("doc:34517557"), _ns("kind:turn")]) is None


def test_extract_lane_is_order_insensitive():
    a = _extract_lane([_ns("lane:agent_memory"), _ns("lane:mineru_structured")])
    b = _extract_lane([_ns("lane:mineru_structured"), _ns("lane:agent_memory")])
    assert a == b


def test_extract_lane_handles_plain_string_tag_form():
    # belongs_to_set is `list[DataPoint] | list[str]`; the string form must work too.
    assert _extract_lane(["lane:agent_memory", "doc:34517557"]) == "lane:agent_memory"
    # Object-form and string-form yield the SAME discriminator (so ids stay stable).
    obj = _extract_lane([_ns("lane:agent_memory")])
    txt = _extract_lane(["lane:agent_memory"])
    assert obj == txt == "lane:agent_memory"


def test_pure_doc_lane_diverges_from_mixed_lane():
    # A clean doc chunk (single doc lane) must NOT collide with the contaminated
    # multi-lane membership of the merged node.
    doc_only = _extract_lane([_ns("lane:mineru_structured")])
    mixed = _extract_lane([_ns("lane:mineru_structured"), _ns("lane:agent_memory")])
    assert generate_node_id("asce", doc_only) != generate_node_id("asce", mixed)


# ---------------------------------------------------------------------------
# EDGE-INTEGRITY GUARD (no DB): namespacing node ids but not edge endpoints would
# silently drop entity-entity edges in _populate_node_relations. Drive the real
# expand_with_nodes_and_edges with a lane-tagged chunk and assert relations survive.
# ---------------------------------------------------------------------------
def _mock_resolver():
    resolver = MagicMock()
    resolver.get_subgraph.return_value = ([], [], None)
    return resolver


def _make_lane_chunk(lane_name):
    chunk = MagicMock()
    chunk.contains = None
    # Use the plain-string tag form here: the real Entity model validates
    # belongs_to_set as `list[DataPoint] | list[str]`, and this list is passed straight
    # into Entity(belongs_to_set=...). The NodeSet(.name) form is exercised separately by
    # the _extract_lane unit tests above.
    chunk.belongs_to_set = [lane_name]
    chunk.importance_weight = 0.5
    return chunk


def test_edges_survive_lane_namespacing_through_real_expand_path():
    chunk = _make_lane_chunk(MEMORY_LANE)
    graph = KnowledgeGraph(
        nodes=[
            Node(id="n1", name="Alice", type="Person", description="desc"),
            Node(id="n2", name="Bob", type="Person", description="desc"),
        ],
        edges=[KGEdge(source_node_id="n1", target_node_id="n2", relationship_name="knows")],
    )

    _, entity_nodes = expand_with_nodes_and_edges([chunk], [graph], _mock_resolver())

    alice = next(e for e in entity_nodes if e.name == "alice")
    bob = next(e for e in entity_nodes if e.name == "bob")

    # The edge must have resolved despite lane-namespaced ids (NOT silently dropped).
    assert len(alice.relations) == 1, "lane-namespaced entity-entity edge was dropped"
    edge_obj, target = alice.relations[0]
    assert target.name == "bob"
    assert edge_obj.relationship_type == "knows"

    # And the created node ids are in fact lane-namespaced (so the fix is actually active).
    # NOTE: the Entity id seed is node.id (here "n1"/"n2"), NOT the display name -- see
    # _create_entity_node(node.id, node.name, ...). So we namespace the id seed.
    assert alice.id == generate_node_id("n1", MEMORY_LANE)
    assert bob.id == generate_node_id("n2", MEMORY_LANE)
    assert alice.id != generate_node_id("n1")  # diverged from legacy no-lane id
