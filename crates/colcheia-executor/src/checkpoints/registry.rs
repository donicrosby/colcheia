//! The registry of checkpoint loaders. Loaders register under open names;
//! the configuration selects one by name and the first registered serves by
//! default. The hub-backed loader is the first registration.

use crate::checkpoints::hub::HubCheckpointLoader;
use crate::checkpoints::loader::CheckpointLoader;
use crate::error::ExecutorError;

/// Checkpoint loaders registered by name, in registration order.
///
/// Constructed with [`LoaderRegistry::new`]: the construction resolves the
/// hub-backed loader's model home from the environment, which can refuse.
pub struct LoaderRegistry {
    loaders: Vec<Box<dyn CheckpointLoader>>,
}

impl LoaderRegistry {
    /// A registry with the hub-backed loader registered first, so it serves
    /// by default.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::CheckpointResolve`] when the environment
    /// resolves no model home for the hub-backed loader: the loader never
    /// caches under a world-writable directory.
    pub fn new() -> Result<Self, ExecutorError> {
        let loader = HubCheckpointLoader::from_env()
            .map_err(|source| ExecutorError::CheckpointResolve { source })?;
        Ok(Self {
            loaders: vec![Box::new(loader)],
        })
    }

    /// Register `loader` under its open name, after the existing entries.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::DuplicateLoader`] when the name is already
    /// carried by a registered loader; the duplicate is refused before any
    /// registration changes.
    pub fn register(
        &mut self,
        loader: impl CheckpointLoader + 'static,
    ) -> Result<(), ExecutorError> {
        if self
            .loaders
            .iter()
            .any(|registered| registered.name() == loader.name())
        {
            return Err(ExecutorError::DuplicateLoader {
                name: loader.name().to_string(),
            });
        }
        self.loaders.push(Box::new(loader));
        Ok(())
    }

    /// Select the loader registered under `name`; `None` selects the first
    /// registered — the default.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::UnknownLoader`] naming the name when no
    /// registered loader carries it — the executor's own refusal, raised
    /// before any fetch or load.
    pub fn select(&self, name: Option<&str>) -> Result<&dyn CheckpointLoader, ExecutorError> {
        match name {
            Some(name) => self
                .loaders
                .iter()
                .map(|loader| &**loader)
                .find(|loader| loader.name() == name)
                .ok_or_else(|| ExecutorError::UnknownLoader {
                    name: name.to_string(),
                }),
            None => self.loaders.first().map(|loader| &**loader).ok_or_else(|| {
                ExecutorError::UnknownLoader {
                    name: "default".to_string(),
                }
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::LoaderRegistry;
    use crate::checkpoints::hub::HUB_LOADER_NAME;
    use crate::checkpoints::loader::CheckpointLoader;
    use crate::error::{CheckpointResolveError, ExecutorError};
    use crate::{CheckpointSource, Revision};

    struct FakeLoader {
        name: &'static str,
    }

    impl CheckpointLoader for FakeLoader {
        fn name(&self) -> &str {
            self.name
        }

        fn settle(
            &self,
            _source: &CheckpointSource,
            _files: &[&str],
        ) -> Result<PathBuf, CheckpointResolveError> {
            Ok(PathBuf::from("settled"))
        }
    }

    #[test]
    fn the_default_loader_is_the_hub_backed_one() {
        let registry = LoaderRegistry::new().expect("the environment resolves a model home");
        assert_eq!(
            registry.select(None).expect("a default loader").name(),
            HUB_LOADER_NAME
        );
    }

    #[test]
    fn an_unregistered_name_is_refused_by_name_before_any_fetch() {
        let registry = LoaderRegistry::new().expect("the environment resolves a model home");
        match registry.select(Some("s3")) {
            Err(ExecutorError::UnknownLoader { name }) => {
                assert_eq!(name, "s3", "the refusal names the name");
            }
            Ok(_) | Err(_) => panic!("no loader carries the name"),
        }
    }

    #[test]
    fn a_second_loader_registers_under_its_name_and_refuses_a_duplicate() {
        let mut registry = LoaderRegistry::new().expect("the environment resolves a model home");
        registry
            .register(FakeLoader { name: "fixture" })
            .expect("the first registration succeeds");
        assert_eq!(
            registry
                .select(Some("fixture"))
                .expect("the registered loader")
                .name(),
            "fixture"
        );
        // The hub default is untouched and still first.
        assert_eq!(
            registry.select(None).expect("the default loader").name(),
            HUB_LOADER_NAME
        );

        let duplicate = registry
            .register(FakeLoader { name: "fixture" })
            .expect_err("a duplicate name is refused");
        assert!(matches!(
            duplicate,
            ExecutorError::DuplicateLoader { name } if name == "fixture"
        ));
    }

    #[test]
    fn registered_loaders_share_one_source_type() {
        // A second loader serves a remote source through the same trait
        // contract — the source type is not the loader's to change.
        let mut registry = LoaderRegistry::new().expect("the environment resolves a model home");
        registry
            .register(FakeLoader { name: "fixture" })
            .expect("registration succeeds");
        let loader = registry.select(Some("fixture")).expect("the loader");
        let source = CheckpointSource::Remote {
            reference: "org/model".to_string(),
            revision: Revision::Latest,
        };
        assert_eq!(
            loader.settle(&source, &[]).expect("the trait contract"),
            PathBuf::from("settled")
        );
    }
}
