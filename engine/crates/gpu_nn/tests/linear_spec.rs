//! The cuBLASLt product of a linear layer (`kernels::linear::product`): the geometry cudakit's
//! `Matmul` is asked for, on any machine. A device run is `tests/gpu/linear.rs`.

use cudakit::{Epilogue, Math, Operands, Output};
use gpu_nn::kernels::linear::{
    fold_refusal, folded_product, gelu_bias_product, images_are_contiguous, product,
};
use gpu_nn::shape::{Layout, LinearShape};

fn shape(batch: usize) -> LinearShape {
    LinearShape {
        batch,
        rows: 577,
        k: 1024,
        n: 3072,
    }
}

#[test]
fn a_linear_layer_is_a_transposed_weight_product_with_the_bias_epilogue() {
    let spec = product(&shape(1), 1024, 3072, Math::Fp32);
    assert_eq!((spec.m, spec.n, spec.k), (577, 3072, 1024));
    assert!(
        !spec.a_transposed,
        "the input tokens are stored as they are"
    );
    assert!(spec.b_transposed, "the weight is stored [outputs][inputs]");
    assert_eq!(spec.epilogue, Epilogue::Bias);
    assert_eq!(spec.operands, Operands::F32(Math::Fp32), "no TF32 rounding");
    assert_eq!(spec.output, Output::F32);
}

#[test]
fn the_gelu_product_is_the_fp16_product_with_the_bias_then_gelu_epilogue() {
    let spec = gelu_bias_product(&shape(1), 1024, 4096);
    assert_eq!((spec.m, spec.n, spec.k), (577, 3072, 1024));
    assert_eq!(spec.epilogue, Epilogue::GeluBias);
    assert_eq!(spec.operands, Operands::F16);
    assert_eq!(spec.output, Output::F16);
    assert!(spec.b_transposed && !spec.a_transposed);
    assert_eq!((spec.a_stride, spec.c_stride), (Some(1024), Some(4096)));
}

#[test]
fn the_row_strides_of_the_views_are_the_strides_of_the_product() {
    // The query and key channels of a fused `qkv` buffer: 2 * 1024 of 3 * 1024 channels.
    let spec = product(&shape(1), 1024, 3072, Math::Fp32);
    assert_eq!(spec.a_stride, Some(1024));
    assert_eq!(spec.b_stride, None, "the weight is dense");
    assert_eq!(spec.c_stride, Some(3072));
}

#[test]
fn the_plan_key_is_one_images_product_whatever_the_batch() {
    // One algorithm per product key, independent of the row count (plan section 9.2): a batch is
    // the same product run once per image.
    assert_eq!(
        product(&shape(1), 1024, 3072, Math::Fp32),
        product(&shape(32), 1024, 3072, Math::Fp32)
    );
}

#[test]
fn a_tf32_product_keeps_fp32_storage_and_only_its_multiply_differs() {
    let exact = product(&shape(1), 1024, 3072, Math::Fp32);
    let tf32 = product(&shape(1), 1024, 3072, Math::Tf32);
    assert_eq!(tf32.operands, Operands::F32(Math::Tf32));
    assert_eq!(tf32.output, Output::F32, "FP32 out, FP32 accumulate");
    // A different product, so the plan cache keys it apart from the exact one.
    assert_ne!(tf32, exact);
    assert_eq!(
        (
            tf32.m,
            tf32.n,
            tf32.k,
            tf32.epilogue,
            tf32.a_stride,
            tf32.c_stride
        ),
        (
            exact.m,
            exact.n,
            exact.k,
            exact.epilogue,
            exact.a_stride,
            exact.c_stride
        )
    );
}

// ---------------------------------------------------------------------- one product over the batch

fn layout(rows: usize, pix: usize) -> Layout {
    Layout {
        pix,
        img: rows * pix,
    }
}

#[test]
fn images_whose_rows_follow_each_other_form_one_matrix() {
    let s = shape(32);
    assert!(images_are_contiguous(
        &s,
        layout(577, 1024),
        layout(577, 3072)
    ));
}

#[test]
fn a_view_into_a_wider_buffer_folds_when_its_images_still_follow_each_other() {
    // The query and key channels of a fused `qkv` buffer: the row stride is the buffer's, the
    // image stride is `rows` of them.
    let s = LinearShape {
        batch: 8,
        rows: 577,
        k: 2048,
        n: 1024,
    };
    assert!(images_are_contiguous(
        &s,
        layout(577, 3072),
        layout(577, 1024)
    ));
}

#[test]
fn a_gap_between_images_keeps_the_per_image_launches() {
    let s = shape(32);
    let padded = Layout {
        pix: 1024,
        img: 577 * 1024 + 8,
    };
    assert!(!images_are_contiguous(&s, padded, layout(577, 3072)));
    assert!(!images_are_contiguous(&s, layout(577, 1024), padded));
}

#[test]
fn a_one_row_image_folds_into_a_matrix_of_one_row_per_image() {
    // The classifier of a network that flattens its map, the pooling head: one token per image.
    let s = LinearShape {
        batch: 32,
        rows: 1,
        k: 25_088,
        n: 512,
    };
    assert!(images_are_contiguous(&s, layout(1, 25_088), layout(1, 512)));
}

#[test]
fn the_folded_product_is_the_per_image_one_with_the_images_rows_stacked() {
    let one = product(&shape(1), 1024, 3072, Math::Fp32);
    let folded = folded_product(&one, 32);
    assert_eq!(folded.m, 577 * 32);
    let same = |m: &cudakit::Matmul| {
        (
            m.n,
            m.k,
            m.a_transposed,
            m.b_transposed,
            m.operands,
            m.output,
            m.epilogue,
            m.a_stride,
            m.b_stride,
            m.c_stride,
        )
    };
    assert_eq!(same(&folded), same(&one), "only the row count changes");
}

#[test]
fn a_batch_of_one_is_its_own_per_image_product() {
    let one = product(&shape(1), 1024, 3072, Math::Fp32);
    assert_eq!(folded_product(&one, 1), one);
}

#[test]
fn only_an_algorithm_without_split_k_is_run_over_the_stacked_rows() {
    assert_eq!(fold_refusal(1), None);
    for split in [0, 2, 3, 8] {
        assert!(fold_refusal(split).is_some(), "split-K {split}");
    }
}
