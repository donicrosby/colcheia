//! The executor's engine startup: registers a served architecture, resolves
//! the checkpoint source through the loader registry, loads its engine from
//! the resolved directory and resolves the engine typed.

use crate::checkpoints::{valid_pin, CheckpointLoader, LoaderRegistry};
use crate::{Architecture, ArchitectureId, CheckpointSource, ExecutorError, Revision};

/// Registers a served architecture and loads its engine from a checkpoint
/// source in the one order startup takes.
///
/// A start resolves the source before it loads: a remote source is settled
/// through the selected checkpoint loader into the directory the resolution
/// hands the architecture's own loader; a local path is read directly, with
/// no remote contact — the load itself is the presence proof. The load then
/// runs the architecture's own configure-before-load order, so a caller that
/// starts through this type can never create a tensor before the device
/// settings are settled. The start also allocates the architecture's one
/// cache slot through the trait, and every slot borrow resets it for the
/// request that follows.
///
/// Construction resolves the hub-backed checkpoint loader's model home from
/// the process environment; when no home resolves the construction refuses.
pub struct EngineStartup {
    registry: crate::ArchitectureRegistry,
    loaders: LoaderRegistry,
}

impl EngineStartup {
    /// Create an engine startup with no architecture registered and the
    /// hub-backed checkpoint loader registered first, serving by default.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::CheckpointResolve`] when the environment
    /// resolves no model home for the hub-backed loader: the loader never
    /// caches under a world-writable directory.
    pub fn new() -> Result<Self, ExecutorError> {
        Ok(Self {
            registry: crate::ArchitectureRegistry::new(),
            loaders: LoaderRegistry::new()?,
        })
    }

    /// Resolve the checkpoint source's revision before any device opens: a
    /// pinned revision must satisfy the pin contract — a full commit sha or
    /// a tag name — refused here, typed, before the settle the start later
    /// runs. A local source or an unpinned one resolves as given.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::CheckpointResolve`] carrying
    /// [`crate::CheckpointResolveError::InvalidRevision`] when the pin is
    /// neither a full commit sha nor a tag name.
    pub fn resolve_checkpoint(&self, source: &CheckpointSource) -> Result<(), ExecutorError> {
        if let CheckpointSource::Remote {
            reference: _,
            revision: Revision::Pinned(pin),
        } = source
        {
            if !valid_pin(pin) {
                return Err(ExecutorError::CheckpointResolve {
                    source: crate::CheckpointResolveError::InvalidRevision {
                        revision: pin.clone(),
                    },
                });
            }
        }
        Ok(())
    }

    /// Register `architecture` under its identifier.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::DuplicateArchitecture`] when the identifier is
    /// already registered; the duplicate is refused before any load runs.
    pub fn register<A: Architecture>(&mut self, architecture: A) -> Result<(), ExecutorError> {
        self.registry.register(architecture)
    }

    /// Register a checkpoint loader under its open name, after the hub
    /// default.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::DuplicateLoader`] when the name is already
    /// carried by a registered loader.
    pub fn register_loader(
        &mut self,
        loader: impl CheckpointLoader + 'static,
    ) -> Result<(), ExecutorError> {
        self.loaders.register(loader)
    }

    /// The checkpoint loader registry: the hub-backed loader is first and
    /// serves by default.
    pub fn loaders(&self) -> &LoaderRegistry {
        &self.loaders
    }

    /// Load the architecture registered under `id` from `source`, allocate
    /// its one cache slot through the architecture trait, warm every served
    /// shape and resolve its engine typed by the architecture that loaded
    /// it. The source is resolved through the default checkpoint loader before
    /// the load.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::UnknownArchitecture`] when `id` is not
    /// registered, [`ExecutorError::UnknownLoader`] when the default loader
    /// is absent, [`ExecutorError::CheckpointResolve`] when the resolution
    /// refuses the source — before any load runs —
    /// [`ExecutorError::ArchitectureLoad`] when the architecture refuses the
    /// resolved source — with the architecture's typed refusal as its
    /// source — [`ExecutorError::CacheAllocation`] when the slot allocation
    /// is refused, [`ExecutorError::WarmupShapes`] or
    /// [`ExecutorError::Warmup`] when the shape enumeration or a bucket is
    /// refused, [`ExecutorError::CacheReset`] when the closing reset is
    /// refused, and the registry's typed refusal when `A` did not load
    /// the engine.
    pub fn start<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
        source: &CheckpointSource,
    ) -> Result<&mut A::Engine, ExecutorError> {
        self.start_selected::<A>(None, id, source)
    }

    /// As [`EngineStartup::start`], resolving through the loader registered
    /// under `loader`. An unregistered name is refused before any fetch or
    /// load, naming the name.
    ///
    /// # Errors
    ///
    /// As [`EngineStartup::start`], with [`ExecutorError::UnknownLoader`]
    /// naming the loader when no registered loader carries it.
    pub fn start_with_loader<A: Architecture>(
        &mut self,
        loader: &str,
        id: &ArchitectureId,
        source: &CheckpointSource,
    ) -> Result<&mut A::Engine, ExecutorError> {
        self.start_selected::<A>(Some(loader), id, source)
    }

    fn start_selected<A: Architecture>(
        &mut self,
        loader: Option<&str>,
        id: &ArchitectureId,
        source: &CheckpointSource,
    ) -> Result<&mut A::Engine, ExecutorError> {
        // The loader selection is a configuration fact: an unregistered name
        // is refused before any fetch or load.
        let selected = self.loaders.select(loader)?;
        let resolved = match source {
            CheckpointSource::Local { .. } => source.clone(),
            CheckpointSource::Remote { .. } => {
                let files = self.registry.checkpoint_files(id)?;
                let directory = selected
                    .settle(source, files)
                    .map_err(|source| ExecutorError::CheckpointResolve { source })?;
                CheckpointSource::Local { path: directory }
            }
        };
        self.registry.load(id, &resolved)?;
        self.registry.allocate_cache::<A>(id)?;
        self.registry.warmup::<A>(id)?;
        self.registry.engine::<A>(id)
    }

    /// Resolve the loaded engine by the architecture's type.
    ///
    /// # Errors
    ///
    /// As [`ArchitectureRegistry::engine`].
    pub fn engine<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
    ) -> Result<&mut A::Engine, ExecutorError> {
        self.registry.engine::<A>(id)
    }

    /// Borrow the architecture's cache slot for one decode, resetting it
    /// first: the committed length returns to zero and the unfilled
    /// positions are re-filled. The reset is the one request-boundary site
    /// and runs behind the architecture trait.
    ///
    /// # Errors
    ///
    /// As [`ArchitectureRegistry::cache`].
    pub fn cache<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
    ) -> Result<&mut A::Cache, ExecutorError> {
        self.registry.cache::<A>(id)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use super::EngineStartup;
    use crate::{
        Architecture, ArchitectureId, CheckpointResolveError, CheckpointSource, ExecutorError,
        Revision, WarmupShape,
    };

    #[derive(Debug, thiserror::Error)]
    #[error("fake architecture load failed")]
    struct FakeError;

    #[derive(Debug, PartialEq, Eq)]
    struct FakeEngine(u32);

    struct FakeArchitecture {
        id: ArchitectureId,
        fail_load: bool,
    }

    impl FakeArchitecture {
        fn new(id: ArchitectureId, fail_load: bool) -> Self {
            Self { id, fail_load }
        }
    }

    impl Architecture for FakeArchitecture {
        type Engine = FakeEngine;
        type Cache = ();
        type Error = FakeError;

        fn id(&self) -> ArchitectureId {
            self.id.clone()
        }

        fn checkpoint_files(&self) -> &'static [&'static str] {
            &[]
        }

        fn load(&self, _source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
            if self.fail_load {
                Err(FakeError)
            } else {
                Ok(FakeEngine(73))
            }
        }

        fn allocate_cache(&self, _engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
            Ok(())
        }

        fn reset_cache(&self, _cache: &mut Self::Cache) -> Result<(), Self::Error> {
            Ok(())
        }

        fn warmup_shapes(&self, _engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error> {
            Ok(Vec::new())
        }

        fn warmup(
            &self,
            _engine: &mut Self::Engine,
            _cache: &mut Self::Cache,
            _shape: &WarmupShape,
        ) -> Result<Duration, Self::Error> {
            Ok(Duration::ZERO)
        }
    }

    fn local_source() -> CheckpointSource {
        CheckpointSource::Local {
            path: PathBuf::from("checkpoint"),
        }
    }

    #[test]
    fn startup_loads_through_the_registry_and_resolves_the_engine_typed() {
        let id = ArchitectureId::new("fake");
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("registration succeeds");

        let engine = startup
            .start::<FakeArchitecture>(&id, &local_source())
            .expect("load succeeds");

        assert_eq!(engine.0, 73);
        assert_eq!(startup.engine::<FakeArchitecture>(&id).unwrap().0, 73);
        startup
            .cache::<FakeArchitecture>(&id)
            .expect("the start allocated the architecture's cache slot");
    }

    #[test]
    fn resolve_checkpoint_refuses_a_pin_that_is_neither_a_sha_nor_a_tag_before_any_load() {
        let startup = EngineStartup::new().expect("the environment resolves a model home");
        let remote = |revision: Revision| CheckpointSource::Remote {
            reference: "org/model".to_string(),
            revision,
        };

        for pin in ["a".repeat(64), "main~2".to_string()] {
            let error = startup
                .resolve_checkpoint(&remote(Revision::Pinned(pin.clone())))
                .expect_err("the resolve refuses the pin the contract does not name");
            assert!(
                matches!(
                    error,
                    ExecutorError::CheckpointResolve {
                        source: CheckpointResolveError::InvalidRevision { ref revision }
                    } if revision == &pin
                ),
                "the typed refusal names the pin: {error}"
            );
        }

        startup
            .resolve_checkpoint(&remote(Revision::Pinned("a".repeat(40))))
            .expect("a full commit sha resolves as given");
        startup
            .resolve_checkpoint(&remote(Revision::Pinned("v1.2.3".to_string())))
            .expect("a tag name resolves as given");
        startup
            .resolve_checkpoint(&remote(Revision::Latest))
            .expect("an absent pin resolves as given");
        startup
            .resolve_checkpoint(&local_source())
            .expect("a local source resolves as given");
    }

    #[test]
    fn startup_refuses_a_duplicate_registration_before_any_load() {
        let id = ArchitectureId::new("fake");
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("first registration succeeds");

        let error = startup
            .register(FakeArchitecture::new(id.clone(), false))
            .expect_err("the duplicate registration is refused");

        assert!(matches!(
            error,
            ExecutorError::DuplicateArchitecture { id: duplicate } if duplicate == id
        ));
        assert!(matches!(
            startup.engine::<FakeArchitecture>(&id),
            Err(ExecutorError::ArchitectureNotLoaded { id: not_loaded }) if not_loaded == id
        ));
    }

    #[test]
    fn startup_load_refusal_carries_the_architecture_typed_error_as_its_source() {
        let id = ArchitectureId::new("fake");
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(FakeArchitecture::new(id.clone(), true))
            .expect("registration succeeds");

        let error = startup
            .start::<FakeArchitecture>(&id, &local_source())
            .expect_err("the loader refusal is returned");

        assert!(matches!(error, ExecutorError::ArchitectureLoad { .. }));
        let source = std::error::Error::source(&error).expect("the typed refusal is the source");
        assert!(source.downcast_ref::<FakeError>().is_some());
    }

    /// A loader behind the trait the resolution tests use: a fake loader,
    /// never a fake hub.
    struct FakeLoader {
        name: &'static str,
        directory: PathBuf,
    }

    impl crate::CheckpointLoader for FakeLoader {
        fn name(&self) -> &str {
            self.name
        }

        fn settle(
            &self,
            _source: &CheckpointSource,
            _files: &[&str],
        ) -> Result<PathBuf, crate::CheckpointResolveError> {
            Ok(self.directory.clone())
        }
    }

    struct RecordingArchitecture {
        id: ArchitectureId,
        seen: std::sync::Arc<std::sync::Mutex<Option<CheckpointSource>>>,
    }

    impl Architecture for RecordingArchitecture {
        type Engine = FakeEngine;
        type Cache = ();
        type Error = FakeError;

        fn id(&self) -> ArchitectureId {
            self.id.clone()
        }

        fn checkpoint_files(&self) -> &'static [&'static str] {
            &[]
        }

        fn load(&self, source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
            *self.seen.lock().expect("the recording is not poisoned") = Some(source.clone());
            Ok(FakeEngine(73))
        }

        fn allocate_cache(&self, _engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
            Ok(())
        }

        fn reset_cache(&self, _cache: &mut Self::Cache) -> Result<(), Self::Error> {
            Ok(())
        }

        fn warmup_shapes(
            &self,
            _engine: &Self::Engine,
        ) -> Result<Vec<crate::WarmupShape>, Self::Error> {
            Ok(Vec::new())
        }

        fn warmup(
            &self,
            _engine: &mut Self::Engine,
            _cache: &mut Self::Cache,
            _shape: &crate::WarmupShape,
        ) -> Result<std::time::Duration, Self::Error> {
            Ok(std::time::Duration::ZERO)
        }
    }

    /// A loader that records the file list the resolution hands `settle`.
    struct FileListLoader {
        name: &'static str,
        directory: PathBuf,
        files: std::sync::Arc<std::sync::Mutex<Option<Vec<String>>>>,
    }

    impl crate::CheckpointLoader for FileListLoader {
        fn name(&self) -> &str {
            self.name
        }

        fn settle(
            &self,
            _source: &CheckpointSource,
            files: &[&str],
        ) -> Result<PathBuf, CheckpointResolveError> {
            *self.files.lock().expect("the recording is not poisoned") =
                Some(files.iter().map(|file| (*file).to_string()).collect());
            Ok(self.directory.clone())
        }
    }

    /// A fake architecture that declares the files its checkpoint carries.
    struct FileListArchitecture {
        id: ArchitectureId,
        files: &'static [&'static str],
    }

    impl Architecture for FileListArchitecture {
        type Engine = FakeEngine;
        type Cache = ();
        type Error = FakeError;

        fn id(&self) -> ArchitectureId {
            self.id.clone()
        }

        fn checkpoint_files(&self) -> &'static [&'static str] {
            self.files
        }

        fn load(&self, _source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
            Ok(FakeEngine(73))
        }

        fn allocate_cache(&self, _engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
            Ok(())
        }

        fn reset_cache(&self, _cache: &mut Self::Cache) -> Result<(), Self::Error> {
            Ok(())
        }

        fn warmup_shapes(&self, _engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error> {
            Ok(Vec::new())
        }

        fn warmup(
            &self,
            _engine: &mut Self::Engine,
            _cache: &mut Self::Cache,
            _shape: &WarmupShape,
        ) -> Result<Duration, Self::Error> {
            Ok(Duration::ZERO)
        }
    }

    #[test]
    fn startup_settles_a_remote_source_with_the_architecture_own_file_list() {
        let id = ArchitectureId::new("files");
        let recorded = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register_loader(FileListLoader {
                name: "fixture",
                directory: PathBuf::from("settled-checkpoint"),
                files: std::sync::Arc::clone(&recorded),
            })
            .expect("the loader registration succeeds");
        startup
            .register(FileListArchitecture {
                id: id.clone(),
                files: &["config.json", "model.safetensors"],
            })
            .expect("registration succeeds");

        startup
            .start_with_loader::<FileListArchitecture>(
                "fixture",
                &id,
                &CheckpointSource::Remote {
                    reference: "org/model".to_string(),
                    revision: Revision::Latest,
                },
            )
            .expect("the resolved source loads");

        assert_eq!(
            recorded
                .lock()
                .expect("the recording is not poisoned")
                .clone()
                .expect("the loader settled the remote source"),
            vec!["config.json".to_string(), "model.safetensors".to_string()],
            "the resolution hands the loader the architecture's own file list"
        );
    }

    #[test]
    fn startup_resolves_a_remote_source_through_the_named_loader_before_loading() {
        let id = ArchitectureId::new("fake");
        let settled = PathBuf::from("settled-checkpoint");
        let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register_loader(FakeLoader {
                name: "fixture",
                directory: settled.clone(),
            })
            .expect("the loader registration succeeds");
        startup
            .register(RecordingArchitecture {
                id: id.clone(),
                seen: std::sync::Arc::clone(&seen),
            })
            .expect("registration succeeds");

        let engine = startup
            .start_with_loader::<RecordingArchitecture>(
                "fixture",
                &id,
                &CheckpointSource::Remote {
                    reference: "org/model".to_string(),
                    revision: crate::Revision::Latest,
                },
            )
            .expect("the resolved source loads");
        assert_eq!(engine.0, 73);

        let source = seen
            .lock()
            .expect("the recording is not poisoned")
            .clone()
            .expect("the architecture loaded from the resolved directory");
        assert_eq!(
            source,
            CheckpointSource::Local { path: settled },
            "the resolution settles the remote source before the load"
        );
    }

    #[test]
    fn an_unregistered_loader_name_is_refused_before_any_load() {
        let id = ArchitectureId::new("fake");
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("registration succeeds");

        let error = startup
            .start_with_loader::<FakeArchitecture>(
                "s3",
                &id,
                &CheckpointSource::Remote {
                    reference: "org/model".to_string(),
                    revision: crate::Revision::Latest,
                },
            )
            .expect_err("the unregistered name is refused");

        assert!(
            matches!(error, ExecutorError::UnknownLoader { name } if name == "s3"),
            "the refusal names the name"
        );
        assert!(matches!(
            startup.engine::<FakeArchitecture>(&id),
            Err(ExecutorError::ArchitectureNotLoaded { id: not_loaded }) if not_loaded == id
        ));
    }

    /// A fake architecture whose warm-up records every bucket it runs and can
    /// refuse the shape enumeration, one chosen bucket or the closing reset.
    struct WarmupArchitecture {
        id: ArchitectureId,
        events: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        fail_shapes: bool,
        fail_bucket: Option<&'static str>,
        fail_reset: bool,
    }

    impl WarmupArchitecture {
        const SHAPES: [&'static str; 3] = ["detector:576", "encoder:3000", "decoder:16"];

        fn new(id: ArchitectureId) -> (Self, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
            let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            (
                Self {
                    id,
                    events: std::sync::Arc::clone(&events),
                    fail_shapes: false,
                    fail_bucket: None,
                    fail_reset: false,
                },
                events,
            )
        }
    }

    impl Architecture for WarmupArchitecture {
        type Engine = FakeEngine;
        type Cache = ();
        type Error = FakeError;

        fn id(&self) -> ArchitectureId {
            self.id.clone()
        }

        fn checkpoint_files(&self) -> &'static [&'static str] {
            &[]
        }

        fn load(&self, _source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
            Ok(FakeEngine(73))
        }

        fn allocate_cache(&self, _engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
            Ok(())
        }

        fn reset_cache(&self, _cache: &mut Self::Cache) -> Result<(), Self::Error> {
            if self.fail_reset {
                return Err(FakeError);
            }
            self.events
                .lock()
                .expect("the recording is not poisoned")
                .push("reset".to_string());
            Ok(())
        }

        fn warmup_shapes(&self, _engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error> {
            if self.fail_shapes {
                return Err(FakeError);
            }
            Ok(Self::SHAPES
                .iter()
                .map(|shape| WarmupShape::new(*shape))
                .collect())
        }

        fn warmup(
            &self,
            _engine: &mut Self::Engine,
            _cache: &mut Self::Cache,
            shape: &WarmupShape,
        ) -> Result<Duration, Self::Error> {
            if self.fail_bucket == Some(shape.as_str()) {
                return Err(FakeError);
            }
            self.events
                .lock()
                .expect("the recording is not poisoned")
                .push(format!("warmup:{}", shape.as_str()));
            Ok(Duration::from_micros(7))
        }
    }

    /// A fake architecture whose warm-up shapes are the talker's prefix and
    /// step shapes, enumerated from the cache's position bucket table.
    struct TalkerWarmupArchitecture {
        id: ArchitectureId,
        events: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl TalkerWarmupArchitecture {
        /// The capacity the design's bucket example reads: 448 positions.
        const CAPACITY: usize = 448;

        fn new(id: ArchitectureId) -> (Self, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
            let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            (
                Self {
                    id,
                    events: std::sync::Arc::clone(&events),
                },
                events,
            )
        }
    }

    impl Architecture for TalkerWarmupArchitecture {
        type Engine = FakeEngine;
        type Cache = ();
        type Error = FakeError;

        fn id(&self) -> ArchitectureId {
            self.id.clone()
        }

        fn checkpoint_files(&self) -> &'static [&'static str] {
            &[]
        }

        fn load(&self, _source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
            Ok(FakeEngine(73))
        }

        fn allocate_cache(&self, _engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
            Ok(())
        }

        fn reset_cache(&self, _cache: &mut Self::Cache) -> Result<(), Self::Error> {
            self.events
                .lock()
                .expect("the recording is not poisoned")
                .push("reset".to_string());
            Ok(())
        }

        fn warmup_shapes(&self, _engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error> {
            Ok(crate::prefix_step_shapes("talker", Self::CAPACITY))
        }

        fn warmup(
            &self,
            _engine: &mut Self::Engine,
            _cache: &mut Self::Cache,
            shape: &WarmupShape,
        ) -> Result<Duration, Self::Error> {
            self.events
                .lock()
                .expect("the recording is not poisoned")
                .push(format!("warmup:{}", shape.as_str()));
            Ok(Duration::from_micros(7))
        }
    }

    #[derive(Clone, Default)]
    struct LogBuffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for LogBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .expect("the log buffer is not poisoned")
                .extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Capture the `info`-level events emitted while `emit` runs.
    fn capture_info(emit: impl FnOnce()) -> String {
        let buffer = LogBuffer::default();
        let writer = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_max_level(tracing::Level::INFO)
            .with_ansi(false)
            .finish();
        tracing::subscriber::with_default(subscriber, emit);
        let bytes = buffer.0.lock().expect("the buffer is not poisoned").clone();
        String::from_utf8(bytes).expect("the log lines are utf-8")
    }

    #[test]
    fn startup_warms_every_served_shape_once_in_order_and_resets_the_cache() {
        let id = ArchitectureId::new("warm");
        let (architecture, events) = WarmupArchitecture::new(id.clone());
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(architecture)
            .expect("registration succeeds");

        startup
            .start::<WarmupArchitecture>(&id, &local_source())
            .expect("the start warms every shape and returns the engine");

        assert_eq!(
            *events.lock().expect("the recording is not poisoned"),
            vec![
                "warmup:detector:576",
                "warmup:encoder:3000",
                "warmup:decoder:16",
                "reset",
            ],
            "every bucket runs once in the enumerated order and the slot resets after the last"
        );
    }

    #[test]
    fn startup_warms_every_enumerated_talker_shape_before_readiness() {
        let id = ArchitectureId::new("talker");
        let (architecture, events) = TalkerWarmupArchitecture::new(id.clone());
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(architecture)
            .expect("registration succeeds");

        startup
            .start::<TalkerWarmupArchitecture>(&id, &local_source())
            .expect("the start warms every enumerated talker shape and returns the engine");

        let ends = colcheia_layers::cache::position_bucket_ends(TalkerWarmupArchitecture::CAPACITY);
        let mut expected: Vec<String> = ends
            .iter()
            .flat_map(|end| {
                [
                    format!("warmup:talker:prefix:{end}"),
                    format!("warmup:talker:decode:{end}"),
                ]
            })
            .collect();
        expected.push("reset".to_string());
        assert_eq!(
            *events.lock().expect("the recording is not poisoned"),
            expected,
            "every enumerated shape runs in order before the start returns and the slot resets after the last"
        );
    }

    #[test]
    fn the_talker_warm_up_is_skipped_when_the_talker_is_not_loaded() {
        let other_id = ArchitectureId::new("warm");
        let (other, other_events) = WarmupArchitecture::new(other_id.clone());
        let talker_id = ArchitectureId::new("talker");
        let (talker, talker_events) = TalkerWarmupArchitecture::new(talker_id.clone());
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup.register(other).expect("registration succeeds");
        startup.register(talker).expect("registration succeeds");

        startup
            .start::<WarmupArchitecture>(&other_id, &local_source())
            .expect("a start of the other architecture warms only its own shapes");

        assert!(
            talker_events
                .lock()
                .expect("the recording is not poisoned")
                .is_empty(),
            "the talker is registered but not loaded: its shapes are not warmed"
        );
        assert!(
            other_events
                .lock()
                .expect("the recording is not poisoned")
                .iter()
                .all(|event| !event.contains("talker:")),
            "a start of the other architecture warms no talker shape"
        );

        let missing_id = ArchitectureId::new("talker-missing");
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        let (other, _events) = WarmupArchitecture::new(other_id.clone());
        startup.register(other).expect("registration succeeds");
        let error = startup
            .start::<TalkerWarmupArchitecture>(&missing_id, &local_source())
            .expect_err("the registry holds no talker entry to load");
        assert!(
            matches!(error, ExecutorError::UnknownArchitecture { .. }),
            "the missing talker is refused by the registry before any shape runs: {error}"
        );
    }

    #[test]
    fn startup_logs_one_metadata_only_completion_record_per_bucket() {
        let id = ArchitectureId::new("warm");
        let (architecture, _events) = WarmupArchitecture::new(id.clone());
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(architecture)
            .expect("registration succeeds");

        let text = capture_info(|| {
            startup
                .start::<WarmupArchitecture>(&id, &local_source())
                .expect("the start warms every shape");
        });
        let records: Vec<&str> = text
            .lines()
            .filter(|line| line.contains("shape="))
            .collect();

        assert_eq!(
            records.len(),
            WarmupArchitecture::SHAPES.len(),
            "one completion record per bucket: {text}"
        );
        for (record, shape) in records.iter().zip(WarmupArchitecture::SHAPES) {
            assert!(
                record.contains(&format!("shape={shape}")),
                "the record names its bucket: {record}"
            );
            assert!(
                record.contains("duration_us=7"),
                "the record carries the bucket's measured duration: {record}"
            );
            assert!(
                !record.contains("warmup:") && !record.contains('{'),
                "the record carries only bucket metadata, never the warmed input: {record}"
            );
        }
    }

    #[test]
    fn every_warm_up_stage_refusal_ends_startup_with_its_typed_cause() {
        let id = ArchitectureId::new("warm");

        // The shape enumeration refuses before any bucket runs.
        let (mut architecture, events) = WarmupArchitecture::new(id.clone());
        architecture.fail_shapes = true;
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(architecture)
            .expect("registration succeeds");
        let error = startup
            .start::<WarmupArchitecture>(&id, &local_source())
            .expect_err("a refused enumeration ends the start");
        assert!(
            matches!(error, ExecutorError::WarmupShapes { .. }),
            "the enumeration refusal is its own typed stage: {error}"
        );
        assert!(std::error::Error::source(&error)
            .expect("the architecture refusal is the source")
            .downcast_ref::<FakeError>()
            .is_some());
        assert!(events
            .lock()
            .expect("the recording is not poisoned")
            .is_empty());

        // Each bucket refuses in its turn and stops the following buckets.
        for (index, bucket) in WarmupArchitecture::SHAPES.iter().enumerate() {
            let (mut architecture, events) = WarmupArchitecture::new(id.clone());
            architecture.fail_bucket = Some(bucket);
            let mut startup = EngineStartup::new().expect("the environment resolves a model home");
            startup
                .register(architecture)
                .expect("registration succeeds");
            let error = startup
                .start::<WarmupArchitecture>(&id, &local_source())
                .expect_err("a refused bucket ends the start");
            assert!(
                matches!(&error, ExecutorError::Warmup { shape, .. } if shape.as_str() == *bucket),
                "the refusal names the refused bucket `{bucket}`: {error}"
            );
            assert!(
                error.to_string().contains(bucket),
                "the display names the bucket: {error}"
            );
            assert!(std::error::Error::source(&error)
                .expect("the architecture refusal is the source")
                .downcast_ref::<FakeError>()
                .is_some());
            let recorded = events
                .lock()
                .expect("the recording is not poisoned")
                .clone();
            assert_eq!(
                recorded,
                WarmupArchitecture::SHAPES[..index]
                    .iter()
                    .map(|shape| format!("warmup:{shape}"))
                    .collect::<Vec<_>>(),
                "no bucket runs past the refused one and the slot is not reset"
            );
        }

        // The closing reset refuses after every bucket ran.
        let (mut architecture, events) = WarmupArchitecture::new(id.clone());
        architecture.fail_reset = true;
        let mut startup = EngineStartup::new().expect("the environment resolves a model home");
        startup
            .register(architecture)
            .expect("registration succeeds");
        let error = startup
            .start::<WarmupArchitecture>(&id, &local_source())
            .expect_err("a refused reset ends the start");
        assert!(
            matches!(error, ExecutorError::CacheReset { .. }),
            "the reset refusal is its typed stage: {error}"
        );
        assert!(std::error::Error::source(&error)
            .expect("the architecture refusal is the source")
            .downcast_ref::<FakeError>()
            .is_some());
        assert_eq!(
            events.lock().expect("the recording is not poisoned").len(),
            WarmupArchitecture::SHAPES.len(),
            "every bucket ran before the reset refused"
        );
    }
}
