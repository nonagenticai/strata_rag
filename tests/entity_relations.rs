//! Typed directed weighted entity relations: persistence from the graph build worker, query
//! helpers, upsert strength semantics and tenant scoping.

mod common;

use std::time::Duration;

use strata_rag::db::graph::{related_documents, relation_facts};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::ingest::IngestOutcome;
use strata_rag::relations::{ResolvedRelation, upsert_relations};
use uuid::Uuid;

use common::{other, test_engine, tn};

async fn root_store(engine: &Engine, name: &str) -> Uuid {
    engine
        .create_store(
            tn(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Router,
                name: name.to_string(),
                description: "relations root".to_string(),
            },
        )
        .await
        .expect("root store")
        .id
}

async fn leaf_store(engine: &Engine, root: Uuid, name: &str) -> Uuid {
    engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: name.to_string(),
                description: "relations leaf".to_string(),
            },
        )
        .await
        .expect("leaf store")
        .id
}

async fn ingest_doc(engine: &Engine, leaf: Uuid, name: &str, title: &str, text: &str) -> Uuid {
    match engine
        .ingest(
            tn(),
            leaf,
            format!("{name}.txt"),
            Some(title.to_string()),
            text,
        )
        .await
        .expect("ingest")
    {
        IngestOutcome::Created(doc) | IngestOutcome::Existing(doc) => doc.id,
    }
}

async fn wait_graph_done(engine: &Engine, store: Uuid, job: Uuid) {
    for _ in 0..1500 {
        let current = engine.graph_job(tn(), store, job).await.expect("graph job");
        if current.state != "running" && current.state != "queued" {
            assert_eq!(current.state, "done", "{current:?}");
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("graph job {job} never finished");
}

#[tokio::test]
async fn graph_build_persists_directed_verb_relations_with_upsert_and_isolation() {
    let (engine, db) = test_engine().await;
    let root = root_store(&engine, "relations-root").await;
    let leaf = leaf_store(&engine, root, "relations-leaf").await;
    let doc_id = ingest_doc(
        &engine,
        leaf,
        "acme",
        "Acme",
        "Acme leads Project X. Acme leads Project X.",
    )
    .await;

    let started = engine.start_graph(tn(), leaf).await.expect("start graph");
    wait_graph_done(&engine, leaf, started.id).await;

    let acme_id: Uuid =
        sqlx::query_scalar("SELECT id FROM entities WHERE tenant = $1 AND norm = $2")
            .bind(tn().id())
            .bind("acme")
            .fetch_one(&db.pool)
            .await
            .expect("acme entity");
    let project_id: Uuid =
        sqlx::query_scalar("SELECT id FROM entities WHERE tenant = $1 AND norm = $2")
            .bind(tn().id())
            .bind("project x")
            .fetch_one(&db.pool)
            .await
            .expect("project x entity");

    let stored: Option<(Uuid, Uuid, String, f32)> = sqlx::query_as(
        "SELECT source_entity_id, target_entity_id, relation, strength \
         FROM entity_relations WHERE tenant = $1 AND document_id = $2",
    )
    .bind(tn().id())
    .bind(doc_id)
    .fetch_optional(&db.pool)
    .await
    .expect("relation row");
    let (source_id, target_id, relation, strength) = stored.expect("relation persisted");
    assert_eq!(source_id, acme_id, "source is the left-hand entity");
    assert_eq!(target_id, project_id, "target is the right-hand entity");
    assert_eq!(relation, "leads");
    assert!(
        strength > 0.0 && strength <= 2.0,
        "strength is bounded and positive: {strength}"
    );

    let facts = relation_facts(&db.pool, tn(), &[doc_id], 10)
        .await
        .expect("relation facts");
    assert_eq!(facts.len(), 1, "{facts:?}");
    let fact = &facts[0];
    assert_eq!(fact.source_id, acme_id);
    assert_eq!(fact.target_id, project_id);
    assert!(fact.source.eq_ignore_ascii_case("acme"), "{}", fact.source);
    assert!(
        fact.target.eq_ignore_ascii_case("project x"),
        "{}",
        fact.target
    );
    assert_eq!(fact.relation, "leads");
    assert!((fact.strength - strength).abs() < 1e-6);

    // Re-upserting the same unique key keeps the greater strength.
    let mut conn = db.pool.acquire().await.expect("acquire");
    upsert_relations(
        &mut conn,
        tn(),
        &[ResolvedRelation {
            document_id: doc_id,
            source_entity_id: acme_id,
            target_entity_id: project_id,
            relation: "leads".to_string(),
            strength: 0.25,
        }],
    )
    .await
    .expect("weaker upsert");
    let kept: f32 = sqlx::query_scalar(
        "SELECT strength FROM entity_relations \
         WHERE tenant = $1 AND document_id = $2 AND relation = 'leads'",
    )
    .bind(tn().id())
    .bind(doc_id)
    .fetch_one(&db.pool)
    .await
    .expect("strength after weaker upsert");
    assert!((kept - strength).abs() < 1e-6, "GREATEST kept {kept}");

    let stronger = strength + 0.5;
    upsert_relations(
        &mut conn,
        tn(),
        &[ResolvedRelation {
            document_id: doc_id,
            source_entity_id: acme_id,
            target_entity_id: project_id,
            relation: "leads".to_string(),
            strength: stronger,
        }],
    )
    .await
    .expect("stronger upsert");
    drop(conn);
    let raised: f32 = sqlx::query_scalar(
        "SELECT strength FROM entity_relations \
         WHERE tenant = $1 AND document_id = $2 AND relation = 'leads'",
    )
    .bind(tn().id())
    .bind(doc_id)
    .fetch_one(&db.pool)
    .await
    .expect("strength after stronger upsert");
    assert!(
        (raised - stronger).abs() < 1e-6,
        "stronger upsert raised {raised}"
    );

    // Another tenant sees neither the fact nor the edge.
    let other_facts = relation_facts(&db.pool, other(), &[doc_id], 10)
        .await
        .expect("other tenant facts");
    assert!(other_facts.is_empty(), "{other_facts:?}");
    let other_count: i64 =
        sqlx::query_scalar("SELECT count(*) FROM entity_relations WHERE tenant = $1")
            .bind(other().id())
            .fetch_one(&db.pool)
            .await
            .expect("other tenant relation count");
    assert_eq!(other_count, 0);
}

#[tokio::test]
async fn related_documents_scores_relation_neighbours_both_directions() {
    let (engine, db) = test_engine().await;
    let root = root_store(&engine, "related-root").await;
    let leaf = leaf_store(&engine, root, "related-leaf").await;
    let other_leaf = leaf_store(&engine, root, "related-other-leaf").await;

    let seed_doc = ingest_doc(&engine, leaf, "seed", "Seed", "seed seed seed").await;
    let out_doc = ingest_doc(&engine, leaf, "out", "Target", "target target target").await;
    let in_doc = ingest_doc(&engine, leaf, "in", "Source", "source source source").await;
    let outside_doc =
        ingest_doc(&engine, other_leaf, "outside", "Outside", "outside outside").await;

    let seed_entity = Uuid::now_v7();
    let target_entity = Uuid::now_v7();
    let source_entity = Uuid::now_v7();

    for (id, norm, name, idf) in [
        (seed_entity, "seed-entity", "Seed Entity", 4.0_f32),
        (target_entity, "target-entity", "Target Entity", 1.5_f32),
        (source_entity, "source-entity", "Source Entity", 0.5_f32),
    ] {
        sqlx::query(
            "INSERT INTO entities (id, tenant, norm, name, kind, doc_freq, idf) \
             VALUES ($1, $2, $3, $4, 'term', 1, $5)",
        )
        .bind(id)
        .bind(tn().id())
        .bind(norm)
        .bind(name)
        .bind(idf)
        .execute(&db.pool)
        .await
        .expect("insert entity");
    }
    for (doc, entity) in [
        (seed_doc, seed_entity),
        (seed_doc, target_entity),
        (out_doc, target_entity),
        (in_doc, source_entity),
        (outside_doc, target_entity),
    ] {
        sqlx::query(
            "INSERT INTO document_entities (document_id, entity_id, weight) VALUES ($1, $2, 1.0)",
        )
        .bind(doc)
        .bind(entity)
        .execute(&db.pool)
        .await
        .expect("insert document_entities");
    }
    for (source, target, relation, strength) in [
        (seed_entity, target_entity, "leads", 2.0_f32),
        (source_entity, seed_entity, "manages", 3.0_f32),
    ] {
        sqlx::query(
            "INSERT INTO entity_relations \
                 (tenant, source_entity_id, target_entity_id, relation, strength, document_id) \
             VALUES ($1, $2, $3, $4, $5, $6)",
        )
        .bind(tn().id())
        .bind(source)
        .bind(target)
        .bind(relation)
        .bind(strength)
        .bind(seed_doc)
        .execute(&db.pool)
        .await
        .expect("insert entity_relations");
    }

    let related = related_documents(
        &db.pool,
        tn(),
        &[leaf],
        &[tn().id()],
        &[seed_entity],
        &[seed_doc],
        10,
    )
    .await
    .expect("related documents");
    assert_eq!(related.len(), 2, "{related:?}");
    assert_eq!(related[0].0, out_doc, "outgoing neighbour doc first");
    assert!((related[0].1 - 3.0).abs() < 1e-4, "score {}", related[0].1);
    assert_eq!(related[1].0, in_doc, "incoming neighbour doc second");
    assert!((related[1].1 - 1.5).abs() < 1e-4, "score {}", related[1].1);
    assert!(!related.iter().any(|(doc, _)| *doc == seed_doc));
    assert!(!related.iter().any(|(doc, _)| *doc == outside_doc));

    let limited = related_documents(
        &db.pool,
        tn(),
        &[leaf],
        &[tn().id()],
        &[seed_entity],
        &[seed_doc],
        1,
    )
    .await
    .expect("limited related documents");
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].0, out_doc);

    let isolated = related_documents(
        &db.pool,
        other(),
        &[leaf],
        &[other().id()],
        &[seed_entity],
        &[seed_doc],
        10,
    )
    .await
    .expect("other tenant related documents");
    assert!(isolated.is_empty(), "{isolated:?}");
}
