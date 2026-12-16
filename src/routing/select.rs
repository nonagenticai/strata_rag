use uuid::Uuid;

use super::AMBIGUITY_MARGIN;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RouteMode {
    Embed,
    Laya,
    #[default]
    Hybrid,
    /// Select leaves from searchable store-summary passages (multi-level); see `query::engine`.
    Hierarchical,
    /// Search every leaf under the root without routing (rank globally, read locally).
    Flat,
}

#[derive(Debug, Clone, Copy)]
pub struct RouteParams {
    pub mode: RouteMode,
    pub beam: usize,
    pub min_score: f32,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RouteOutcome {
    pub mode_used: RouteMode,
    pub leaves: Vec<Uuid>,
    pub laya_consulted: bool,
    pub laya_fallback: Option<String>,
}

/// Top `beam` children plus every child scoring ≥ `min_score`, capped at `2·beam`. Input sorted desc.
pub fn embed_select(scored_desc: &[(Uuid, f32)], beam: usize, min_score: f32) -> Vec<Uuid> {
    scored_desc
        .iter()
        .enumerate()
        .filter(|(i, (_, s))| *i < beam || *s >= min_score)
        .take(beam.saturating_mul(2))
        .map(|(_, (id, _))| *id)
        .collect()
}

/// Ambiguous when the top two are within `AMBIGUITY_MARGIN`, or more than `beam` children clear `min_score`.
pub fn is_ambiguous(scored_desc: &[(Uuid, f32)], beam: usize, min_score: f32) -> bool {
    let close = scored_desc.len() >= 2 && scored_desc[0].1 - scored_desc[1].1 < AMBIGUITY_MARGIN;
    let crowded = scored_desc.iter().filter(|(_, s)| *s >= min_score).count() > beam;
    close || crowded
}
