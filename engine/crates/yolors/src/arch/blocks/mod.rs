//! One lowering per module of the YOLO yaml. Each takes the input map and the map to write, emits
//! launches on a [`Lowering`] and names its tensors after the Ultralytics state dict
//! (`<name>.cv1.conv.weight`, ...). Every block that ends in a convolution writes straight into
//! `out`, so a concatenation costs no copy.
//!
//! `C3k2` is the C2f structure with a choice of inner block ([`c3k2`]): a bottleneck, a [`c3k`],
//! or a bottleneck followed by a [`psa_block`] (`attn`).

pub mod attention;
pub mod bottleneck;
pub mod c2f;
pub mod c2psa;
pub mod c3k;
pub mod c3k2;
pub mod conv;
pub mod psa_block;
pub mod sppf;

use crate::SpecError;
use crate::arch::graph::{Lowering, Map, Params};
use crate::arch::spec::Module;
use gpu_nn::shape::Activation;

/// Lowers one layer's module. `input` is `None` for the network input (layer 0).
pub(crate) fn lower(
    lw: &mut Lowering,
    module: &Module,
    name: &str,
    input: Option<Map>,
    out: Map,
) -> Result<(), SpecError> {
    if let (Module::Conv { k, s, .. }, None) = (module, input) {
        lw.first(Params::Folded(name), out, (*k, *s), Activation::Silu);
        return Ok(());
    }
    let x = input
        .ok_or_else(|| SpecError::NotBuilt(format!("{name}: a module reads the network input")))?;
    match module {
        Module::Conv { k, s, .. } => {
            conv::conv_to(lw, name, x, out, (*k, *s), Activation::Silu, None);
        }
        Module::C3k2 {
            n,
            c3k,
            hidden,
            attn,
            ..
        } => c3k2::lower(
            lw,
            name,
            x,
            out,
            &c3k2::Shape {
                n: *n,
                c3k: *c3k,
                hidden: *hidden,
                attn: *attn,
            },
        )?,
        Module::Sppf {
            k, n, add, silu, ..
        } => {
            sppf::lower(lw, name, x, out, (*k, *n, *add, *silu))?;
        }
        Module::C2psa { n, .. } => c2psa::lower(lw, name, x, out, *n)?,
        Module::Upsample { factor } => {
            if *factor != 2 {
                return Err(SpecError::NotBuilt(format!("{name}: upsample by {factor}")));
            }
            lw.upsample2(x, out);
        }
        Module::Concat
        | Module::Detect
        | Module::Obb { .. }
        | Module::Segment { .. }
        | Module::Pose { .. }
        | Module::Classify => {}
    }
    Ok(())
}
