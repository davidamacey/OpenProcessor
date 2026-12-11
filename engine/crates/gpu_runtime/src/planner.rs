//! The memory planner: packs the activations of one forward pass into one arena by liveness.
//!
//! Every tensor of a forward pass has a size and a lifetime, the first and last step that touch it.
//! Two tensors whose lifetimes do not overlap may share bytes. The planner places them with the
//! "greedy by size" heuristic that TensorFlow Lite's arena planner and ONNX Runtime's memory
//! planner use: largest first, each at the lowest offset that no live neighbour occupies, taking the
//! smallest gap that fits. Sizes are rounded up to [`ALIGNMENT`] (the alignment of `cuMemAlloc`
//! results and of the vector loads the kernels issue), so every offset is a multiple of it.
//!
//! The plan is exact: the arena a model needs for a batch shape is `total_bytes`, no more, which is
//! what the governor leases (plan 6.3).

/// Every planned tensor starts at a multiple of this many bytes.
pub const ALIGNMENT: u64 = 256;

/// The scratch range of a `TensorRT` execution context starts at a multiple of this many bytes.
///
/// `IExecutionContext::setDeviceMemoryV2` (`TensorRT` 11.5 `NvInferRuntime.h`): "The memory must be
/// aligned with CUDA memory alignment property (using `cudaGetDeviceProperties()`)". That property is
/// `cudaDeviceProp::textureAlignment` (`CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT`), 512 on every
/// card the engine runs on; the session refuses a card that reports another value. It is larger
/// than [`ALIGNMENT`], the 256 bytes `setTensorAddress` asks of an IO tensor, so a scratch range cut
/// from an arena at a multiple of 256 is not enough.
pub const CONTEXT_MEMORY_ALIGNMENT: u64 = 512;

/// One tensor of a forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorLife {
    /// Size in bytes; zero is allowed and takes no space.
    pub bytes: u64,
    /// The first step that writes or reads it.
    pub first: u32,
    /// The last step that reads it, inclusive.
    pub last: u32,
}

/// A plan that cannot be made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PlanError {
    /// A tensor's last step is before its first.
    #[error("tensor {index} lives from step {first} to step {last}")]
    BadLifetime {
        /// Which tensor.
        index: usize,
        /// Its first step.
        first: u32,
        /// Its last step.
        last: u32,
    },
    /// The sizes add up to more than a `u64` can count.
    #[error("tensor {index} of {bytes} bytes overflows the arena size")]
    TooLarge {
        /// Which tensor.
        index: usize,
        /// Its size.
        bytes: u64,
    },
}

/// Where each tensor goes, and how big the arena is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryPlan {
    /// Byte offset of each input tensor, in input order.
    pub offsets: Vec<u64>,
    /// Bytes the arena needs: the end of the highest tensor.
    pub total_bytes: u64,
}

#[derive(Clone, Copy)]
struct Placed {
    offset: u64,
    end: u64,
    first: u32,
    last: u32,
}

impl Placed {
    fn overlaps_in_time(self, first: u32, last: u32) -> bool {
        self.first <= last && first <= self.last
    }
}

fn align_up(bytes: u64) -> Option<u64> {
    bytes
        .checked_add(ALIGNMENT - 1)
        .map(|b| b / ALIGNMENT * ALIGNMENT)
}

/// The lowest offset for a tensor of `size` bytes among the `live` neighbours (sorted by offset):
/// the smallest gap that fits, else the end of the highest one.
fn best_offset(live: &[Placed], size: u64) -> u64 {
    let mut cursor = 0u64;
    let mut best: Option<(u64, u64)> = None;
    for p in live {
        if p.offset > cursor {
            let gap = p.offset - cursor;
            if gap >= size && best.is_none_or(|(_, g)| gap < g) {
                best = Some((cursor, gap));
            }
        }
        cursor = cursor.max(p.end);
    }
    best.map_or(cursor, |(offset, _)| offset)
}

/// Plan the arena for `tensors`.
///
/// # Errors
///
/// [`PlanError::BadLifetime`] for a tensor whose last step precedes its first;
/// [`PlanError::TooLarge`] when sizes overflow.
pub fn plan(tensors: &[TensorLife]) -> Result<MemoryPlan, PlanError> {
    let mut sizes = Vec::with_capacity(tensors.len());
    for (index, t) in tensors.iter().enumerate() {
        if t.last < t.first {
            return Err(PlanError::BadLifetime {
                index,
                first: t.first,
                last: t.last,
            });
        }
        sizes.push(align_up(t.bytes).ok_or(PlanError::TooLarge {
            index,
            bytes: t.bytes,
        })?);
    }
    let mut order: Vec<usize> = (0..tensors.len()).filter(|&i| sizes[i] > 0).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(sizes[i]), tensors[i].first, i));

    let mut offsets = vec![0u64; tensors.len()];
    let mut placed: Vec<Placed> = Vec::with_capacity(order.len());
    let mut total = 0u64;
    for i in order {
        let t = tensors[i];
        let mut live: Vec<Placed> = placed
            .iter()
            .copied()
            .filter(|p| p.overlaps_in_time(t.first, t.last))
            .collect();
        live.sort_by_key(|p| p.offset);
        let offset = best_offset(&live, sizes[i]);
        let end = offset.checked_add(sizes[i]).ok_or(PlanError::TooLarge {
            index: i,
            bytes: t.bytes,
        })?;
        offsets[i] = offset;
        total = total.max(end);
        placed.push(Placed {
            offset,
            end,
            first: t.first,
            last: t.last,
        });
    }
    Ok(MemoryPlan {
        offsets,
        total_bytes: total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn t(bytes: u64, first: u32, last: u32) -> TensorLife {
        TensorLife { bytes, first, last }
    }

    #[test]
    fn a_chain_reuses_the_bytes_of_a_dead_tensor() {
        // x0 -> op0 -> x1 -> op1 -> x2 -> op2 -> x3. Each tensor is live from the step that
        // writes it to the step that reads it, so x0 and x2 never coexist, nor x1 and x3.
        let plan = plan(&[t(1000, 0, 1), t(1000, 1, 2), t(1000, 2, 3), t(1000, 3, 4)]).unwrap();
        // 1000 rounds up to 1024: two tensors live at a time, so 2048 bytes.
        assert_eq!(plan.total_bytes, 2048);
        assert_eq!(plan.offsets[0], plan.offsets[2]);
        assert_eq!(plan.offsets[1], plan.offsets[3]);
        assert_ne!(plan.offsets[0], plan.offsets[1]);
    }

    #[test]
    fn a_small_tensor_fills_a_gap_beside_a_big_one() {
        // big lives the whole pass; the two smalls never coexist, so they share one slot.
        let plan = plan(&[t(4096, 0, 9), t(300, 1, 2), t(300, 3, 4)]).unwrap();
        assert_eq!(plan.offsets[0], 0);
        assert_eq!(plan.offsets[1], plan.offsets[2]);
        assert_eq!(plan.total_bytes, 4096 + 512);
    }

    #[test]
    fn overlapping_lifetimes_never_share_bytes() {
        let plan = plan(&[t(256, 0, 5), t(256, 5, 6), t(256, 6, 7)]).unwrap();
        // Tensors 0 and 1 meet at step 5, tensors 1 and 2 at step 6.
        assert_ne!(plan.offsets[0], plan.offsets[1]);
        assert_ne!(plan.offsets[1], plan.offsets[2]);
        assert_eq!(plan.total_bytes, 512);
    }

    #[test]
    fn zero_sized_tensors_take_no_space() {
        let plan = plan(&[t(0, 0, 1), t(256, 0, 1)]).unwrap();
        assert_eq!(plan.total_bytes, 256);
        assert_eq!(plan.offsets[1], 0);
    }

    #[test]
    fn an_empty_graph_needs_no_arena() {
        assert_eq!(plan(&[]).unwrap().total_bytes, 0);
    }

    #[test]
    fn a_reversed_lifetime_is_refused() {
        assert_eq!(
            plan(&[t(8, 3, 2)]),
            Err(PlanError::BadLifetime {
                index: 0,
                first: 3,
                last: 2
            })
        );
    }

    #[test]
    fn a_size_that_overflows_is_refused() {
        assert!(matches!(
            plan(&[t(u64::MAX, 0, 0)]),
            Err(PlanError::TooLarge { index: 0, .. })
        ));
    }

    fn lives() -> impl Strategy<Value = Vec<TensorLife>> {
        prop::collection::vec(
            (0u64..5000, 0u32..12, 0u32..6).prop_map(|(bytes, first, len)| TensorLife {
                bytes,
                first,
                last: first + len,
            }),
            0..24,
        )
    }

    proptest! {
        #[test]
        fn no_two_live_tensors_overlap_and_the_arena_is_bounded(ts in lives()) {
            let p = plan(&ts).unwrap();
            let size = |i: usize| align_up(ts[i].bytes).unwrap();
            for i in 0..ts.len() {
                prop_assert_eq!(p.offsets[i] % ALIGNMENT, 0);
                prop_assert!(p.offsets[i] + size(i) <= p.total_bytes || size(i) == 0);
                for j in (i + 1)..ts.len() {
                    let time = ts[i].first <= ts[j].last && ts[j].first <= ts[i].last;
                    let space = p.offsets[i] < p.offsets[j] + size(j)
                        && p.offsets[j] < p.offsets[i] + size(i);
                    prop_assert!(!(time && space && size(i) > 0 && size(j) > 0),
                        "tensors {} and {} share bytes while both live", i, j);
                }
            }
            // No plan can beat the busiest step, and none needs more than every tensor apart.
            let steps = ts.iter().map(|t| t.last).max().map_or(0, |m| m + 1);
            let busiest = (0..steps)
                .map(|s| (0..ts.len())
                    .filter(|&i| ts[i].first <= s && s <= ts[i].last)
                    .map(size)
                    .sum::<u64>())
                .max()
                .unwrap_or(0);
            let apart: u64 = (0..ts.len()).map(size).sum();
            prop_assert!(p.total_bytes >= busiest);
            prop_assert!(p.total_bytes <= apart);
        }
    }
}
