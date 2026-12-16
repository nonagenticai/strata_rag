-- Directed, verb-qualified, weighted entity relation edges. source -> target encodes direction.
CREATE TABLE entity_relations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant uuid NOT NULL,
    source_entity_id uuid NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    target_entity_id uuid NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    relation text NOT NULL,
    strength real NOT NULL CHECK (strength > 0),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant, source_entity_id, target_entity_id, relation, document_id)
);
CREATE INDEX entity_relations_source_idx ON entity_relations (tenant, source_entity_id, target_entity_id);
CREATE INDEX entity_relations_target_idx ON entity_relations (tenant, target_entity_id, source_entity_id);
CREATE INDEX entity_relations_document_idx ON entity_relations (document_id);
