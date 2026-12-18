//! The served-model constant and the models endpoint.
//!
//! [`SERVED_MODELS`] is the one source for both the models listing (`GET
//! /v1/models`) and the transcription endpoint's model validation: the handler
//! renders one model object per entry, and [`accepts_model_id`] accepts
//! exactly an entry's listed id or one of its aliases, so the list and the
//! validation cannot drift.
//!
//! The interim constant holds one hard-coded entry. Its listed id is
//! `whisper-1`, the reference's model name the alias keeps working for
//! clients written against it; the alias `whisper-large-v3-turbo` is this
//! engine's own model id, the served line's name. The entry's `created` is
//! a Unix timestamp, and `shutdown_date` is `null` because this engine announces
//! no shutdown for its served model.
//!
//! The response shape is the reference's: HTTP 200 `application/json` with a
//! list object `{"object":"list","data":[...]}`, each entry a model object
//! carrying `id`, `object` (`"model"`), `created`, `owned_by` and
//! `shutdown_date`.

use axum::Json;
use serde::Serialize;

/// One model the server lists and accepts.
///
/// The fields carry the entry's listed id, the ids accepted beside it and the
/// metadata of the model object it renders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServedModel {
    /// The id the models list publishes for this model.
    pub id: &'static str,
    /// Other model ids the validation accepts for the same model.
    pub aliases: &'static [&'static str],
    /// Creation time as Unix seconds, rendered on the model object.
    pub created: i64,
    /// The organization that owns the model, rendered on the model object.
    pub owned_by: &'static str,
    /// The announced shutdown date, or `None` when no shutdown is announced.
    pub shutdown_date: Option<&'static str>,
}

/// The one source behind the models list and the model validation.
///
/// The interim list holds one hard-coded entry: listed id `whisper-1` with
/// the engine's own model id `whisper-large-v3-turbo` as an alias.
pub const SERVED_MODELS: &[ServedModel] = &[ServedModel {
    id: "whisper-1",
    aliases: &["whisper-large-v3-turbo"],
    created: 1_797_206_400,
    owned_by: "colcheia",
    shutdown_date: None,
}];

/// A model object in the models list's `data` array.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelObject<'a> {
    /// The id the list publishes.
    pub id: &'a str,
    /// The constant `"model"`.
    pub object: &'a str,
    /// Creation time as Unix seconds.
    pub created: i64,
    /// The organization that owns the model.
    pub owned_by: &'a str,
    /// The announced shutdown date, or `null` when none is announced.
    pub shutdown_date: Option<&'a str>,
}

/// The reference's list object: `{"object":"list","data":[...]}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelList<'a> {
    /// The constant `"list"`.
    pub object: &'a str,
    /// One model object per entry of [`SERVED_MODELS`].
    pub data: Vec<ModelObject<'a>>,
}

/// Whether `model_id` is an entry's listed id or one of its aliases.
pub fn accepts_model_id(model_id: &str) -> bool {
    SERVED_MODELS
        .iter()
        .any(|entry| entry.id == model_id || entry.aliases.contains(&model_id))
}

/// The models list rendered from [`SERVED_MODELS`].
pub fn model_list() -> ModelList<'static> {
    let mut data = Vec::with_capacity(SERVED_MODELS.len());
    data.extend(SERVED_MODELS.iter().map(model_object));
    ModelList {
        object: "list",
        data,
    }
}

/// `GET /v1/models`: the reference's list object from [`SERVED_MODELS`].
pub async fn list_models() -> Json<ModelList<'static>> {
    Json(model_list())
}

fn model_object(entry: &ServedModel) -> ModelObject<'static> {
    ModelObject {
        id: entry.id,
        object: "model",
        created: entry.created,
        owned_by: entry.owned_by,
        shutdown_date: entry.shutdown_date,
    }
}
