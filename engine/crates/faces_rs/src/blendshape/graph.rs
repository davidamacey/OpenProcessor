//! The lowering of the blendshape model to a `gpu_nn` program (see the module docs of [`super`] for the
//! input and the padded tokens).
//!
//! ```text
//! LoadValues  [8][152]                      the input, x row and y row
//! Conv 1x1    [8][152] -> [8][96]           the 146 points into the embedding's 96 tokens (factor 1/2 folded)
//! Transpose   [8][96] -> [96][8]
//! Conv 1x1    [96][8] -> rows 1.. of [104][64]   x and y into the channels of each token
//! SetRows     row 0 = the learned token, rows 97.. = zeros
//! per block:  LayerNorm -> Transpose -> Conv(ReLU) -> Conv + Transpose(stream) as residual -> Transpose
//!             LayerNorm -> Conv(ReLU) -> Conv + stream as residual
//! Conv 1x1    token 0 [1][64] -> [1][56]    the head, sigmoid in the epilogue
//! ```

use gpu_nn::net::vit::{LayerNorm, Rows, Transpose};
use gpu_nn::net::{Conv, ConvKind, LoadValues, ProgramInput, Step, View, WeightId};
use gpu_nn::shape::Activation;

use super::points::{INPUT_CHANNELS, INPUT_ROWS};
use super::spec::{BlendshapeSpec, Block, INPUT_SCALE, LAYER_NORM_EPS, Product};
use crate::SpecError;
use crate::builder::{Builder, Lowered, padded};
use crate::recipe::{Factor, Recipe};

struct Lower<'a> {
    spec: &'a BlendshapeSpec,
    b: Builder,
    /// Tokens the program holds: the model's, padded.
    tokens: usize,
}

/// Lowers the blendshape model.
///
/// # Errors
///
/// [`SpecError::Spec`] for a spec whose dimensions are not the ones its structure implies.
pub fn lower(spec: &BlendshapeSpec) -> Result<Lowered, SpecError> {
    let mut l = Lower {
        spec,
        b: Builder::default(),
        tokens: padded(spec.tokens()),
    };
    let x = l.embed();
    let x = spec.blocks.iter().fold(x, |x, block| l.block(block, x));
    let out = l.head(x);
    let input = ProgramInput::Values {
        rows: INPUT_ROWS,
        c: INPUT_CHANNELS,
    };
    Ok(l.b.finish_as(input, out.buf))
}

impl Lower<'_> {
    fn recipe(
        &mut self,
        product: &Product,
        padded: (usize, usize),
        scale: Factor,
    ) -> (WeightId, WeightId) {
        let weight = self.b.weight(
            Recipe::Matrix {
                name: product.weight.clone(),
                shape: product.shape,
                padded,
                scale,
            },
            padded.0 * padded.1,
        );
        let bias = self.b.weight(
            Recipe::Slice {
                name: product.bias.clone(),
                first: 0,
                len: product.shape.0,
                rows: padded.0,
            },
            padded.0,
        );
        (weight, bias)
    }

    /// A 1 x 1 convolution of `src` (whole rows of `rows` pixels) into `dst`: the product `product`
    /// padded to `(dst.c, src.c)`, with the activation and the residual of the step.
    fn product(
        &mut self,
        product: &Product,
        (src, dst): (View, View),
        rows: usize,
        (act, residual, scale): (Activation, Option<View>, Factor),
    ) {
        let (weight, bias) = self.recipe(product, (dst.c, src.c), scale);
        self.b.push(Step::Conv(Conv {
            kind: ConvKind::Dense,
            src,
            dst,
            residual,
            weight,
            bias,
            wc: src.c,
            k: 1,
            stride: 1,
            pad: 0,
            act,
            in_hw: (rows, 1),
        }));
    }

    fn transpose(&mut self, src: View, rows: usize) -> View {
        let dst = self.b.buffer(src.c, rows);
        self.b.push(Step::Transpose(Transpose { src, dst, rows }));
        dst
    }

    fn layer_norm(&mut self, gain: &str, src: View) -> View {
        let c = src.c;
        let dst = self.b.buffer(self.tokens, c);
        let weight = self.b.plain(gain, c);
        let bias = self.b.weight(Recipe::Zeros(c), c);
        self.b.push(Step::LayerNorm(LayerNorm {
            src,
            dst,
            weight,
            bias,
            rows: self.tokens,
            eps: LAYER_NORM_EPS,
        }));
        dst
    }

    /// The embedding: the input, the two products over its transposes and the token buffer.
    fn embed(&mut self) -> View {
        let spec = self.spec;
        let input = self.b.buffer(INPUT_ROWS, INPUT_CHANNELS);
        self.b.push(Step::LoadValues(LoadValues { dst: input }));
        let d1 = spec.points.shape.0;
        let mixed = self.b.buffer(INPUT_ROWS, d1);
        self.product(
            &spec.points,
            (input, mixed),
            INPUT_ROWS,
            (Activation::None, None, Factor::new(f64::from(INPUT_SCALE))),
        );
        let flipped = self.transpose(mixed, INPUT_ROWS);
        let c = spec.channels();
        let tokens = self.b.buffer(self.tokens, c);
        let embedded = View {
            row_off: 1,
            ..tokens
        };
        self.product(
            &spec.xy,
            (flipped, View { c, ..embedded }),
            d1,
            (Activation::None, None, Factor::ONE),
        );
        let first = self.b.plain(&spec.token, c);
        self.b.push(Step::SetRows(Rows {
            x: tokens,
            rows: 1,
            table: first,
        }));
        let pad = self.tokens - spec.tokens();
        if pad > 0 {
            let table = self.b.weight(Recipe::Zeros(pad * c), pad * c);
            self.b.push(Step::SetRows(Rows {
                x: View {
                    row_off: spec.tokens(),
                    ..tokens
                },
                rows: pad,
                table,
            }));
        }
        tokens
    }

    fn block(&mut self, block: &Block, stream: View) -> View {
        let t = self.tokens;
        let c = stream.c;
        let ht = padded(block.tokens[0].shape.0);
        // token mixing, in the transposed domain, where the stream is the residual
        let normed = self.layer_norm(&block.norm_tokens, stream);
        let flipped = self.transpose(normed, t);
        let hidden = self.b.buffer(c, ht);
        self.product(
            &block.tokens[0],
            (flipped, hidden),
            c,
            (Activation::Relu, None, Factor::ONE),
        );
        let stream_t = self.transpose(stream, t);
        let mixed = self.b.buffer(c, t);
        self.product(
            &block.tokens[1],
            (hidden, mixed),
            c,
            (Activation::None, Some(stream_t), Factor::ONE),
        );
        let stream = self.transpose(mixed, c);
        // channel mixing
        let normed = self.layer_norm(&block.norm_channels, stream);
        let hidden = self.b.buffer(t, padded(block.channels[0].shape.0));
        self.product(
            &block.channels[0],
            (normed, hidden),
            t,
            (Activation::Relu, None, Factor::ONE),
        );
        let out = self.b.buffer(t, c);
        self.product(
            &block.channels[1],
            (hidden, out),
            t,
            (Activation::None, Some(stream), Factor::ONE),
        );
        out
    }

    /// The head on the learned token, one pixel of the stream.
    fn head(&mut self, stream: View) -> View {
        let n = self.spec.head.shape.0;
        let out = self.b.buffer(1, padded(n));
        let head = &self.spec.head;
        self.product(
            head,
            (stream, out),
            1,
            (Activation::Sigmoid, None, Factor::ONE),
        );
        out
    }
}
