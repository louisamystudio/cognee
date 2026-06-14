from typing import Optional
from uuid import NAMESPACE_OID, UUID, uuid5


def generate_node_id(node_id: str, lane: Optional[str] = None) -> UUID:
    """Derive a deterministic UUID5 node id from a name.

    G2 fix (2026-06-13): Entity identity was name-only and therefore lane-agnostic,
    so an entity named (e.g.) "asce" extracted from an agent_memory turn-card collapsed
    onto the SAME graph node as the "ASCE" org entity extracted from a document. On
    re-cognify neo4j MERGEs by id, unioning belongs_to_set and overwriting `description`,
    so conversation text contaminated document graphs.

    Passing an optional `lane` discriminator namespaces the seed so the same entity name
    in different lanes yields DIFFERENT ids, while same-name+same-lane still merges
    (cross-document entity resolution within a lane is preserved).

    `lane` is intentionally OPT-IN: every existing caller (NodeSet ids, EntityType/type
    ids, triplet ids, timestamp ids, chunk ids) passes no lane and therefore produces the
    exact same id as before this patch. Only the Entity-creation path threads a lane.
    """
    normalized = node_id.lower().replace(" ", "_").replace("'", "")
    if lane:
        lane_norm = lane.lower().replace(" ", "_").replace("'", "")
        normalized = f"{lane_norm}::{normalized}"
    return uuid5(NAMESPACE_OID, normalized)
