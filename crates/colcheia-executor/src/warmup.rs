//! Warm-up shapes enumerated from the self-attention cache's position bucket
//! table.

use colcheia_layers::cache::position_bucket_ends;

use crate::WarmupShape;

/// The warm-up shapes of a component whose cache serves a prompt prefix and
/// then one position per step: for every bucket end in the cache's position
/// bucket table, the prefix-attention shape at that end and the
/// single-position step shape at that end's depth.
///
/// The ends are read from [`position_bucket_ends`] — the table
/// [`KVCache::bucket_ends`](colcheia_layers::cache::KVCache::bucket_ends)
/// returns for an allocated cache — never typed as literals. `component`
/// names the shapes: `<component>:prefix:<end>` for a prefix bucket end and
/// `<component>:decode:<end>` for a decode bucket end, in the order the
/// served path meets them.
pub fn prefix_step_shapes(component: &str, capacity: usize) -> Vec<WarmupShape> {
    let ends = position_bucket_ends(capacity);
    let mut shapes = Vec::with_capacity(ends.len() * 2);
    for end in ends {
        shapes.push(WarmupShape::new(format!("{component}:prefix:{end}")));
        shapes.push(WarmupShape::new(format!("{component}:decode:{end}")));
    }
    shapes
}

#[cfg(test)]
mod tests {
    use super::prefix_step_shapes;
    use colcheia_layers::cache::position_bucket_ends;

    /// The talker's warm-up shapes are every bucket end in the cache's
    /// position bucket table times the prefix-attention shape and the step
    /// shape. The design's warm-up paragraph
    /// (`openspec/changes/speech-synthesis/design.md`, "Warm-up") names
    /// `talker:prefix:<N>` per prefix bucket and `talker:decode:<N>` per
    /// decode bucket and gives the 448-position capacity six bucket ends
    /// (`position_bucket_ends(448)`): twelve shapes. The count derives from
    /// the cache's position bucket table
    /// (`crates/colcheia-layers/src/cache.rs`), never from a typed literal.
    #[test]
    fn the_talker_warm_up_shapes_are_every_bucket_end_times_the_prefix_and_step_shape() {
        let ends = position_bucket_ends(448);
        let shapes = prefix_step_shapes("talker", 448);

        assert_eq!(ends, [16, 32, 64, 128, 256, 448]);
        assert_eq!(ends.len(), 6, "the table gives six ends at this capacity");
        assert_eq!(
            shapes.len(),
            2 * ends.len(),
            "one prefix shape and one step shape per bucket end"
        );
        assert_eq!(
            shapes.len(),
            12,
            "the design's count: six bucket ends times the prefix and step shape"
        );
        let expected: Vec<String> = ends
            .iter()
            .flat_map(|end| {
                [
                    format!("talker:prefix:{end}"),
                    format!("talker:decode:{end}"),
                ]
            })
            .collect();
        let names: Vec<String> = shapes
            .iter()
            .map(|shape| shape.as_str().to_string())
            .collect();
        assert_eq!(names, expected);
    }

    #[test]
    fn the_prefix_and_step_shapes_follow_the_bucket_table_at_any_capacity() {
        for capacity in [48, 100, 256, 448] {
            let ends = position_bucket_ends(capacity);
            let shapes = prefix_step_shapes("talker", capacity);
            assert_eq!(
                shapes.len(),
                2 * ends.len(),
                "capacity {capacity}: one prefix and one step shape per bucket end"
            );
            assert_eq!(shapes[0].as_str(), format!("talker:prefix:{}", ends[0]));
            assert_eq!(shapes[1].as_str(), format!("talker:decode:{}", ends[0]));
            let last = shapes.len() - 1;
            assert_eq!(
                shapes[last].as_str(),
                format!("talker:decode:{}", ends[ends.len() - 1])
            );
        }
    }
}
