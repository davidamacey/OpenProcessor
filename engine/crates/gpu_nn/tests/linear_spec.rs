//! The cuBLASLt product of a linear layer (`kernels::linear::product`): the geometry cudakit's
//! `Matmul` is asked for, on any machine. A device run is `tests/gpu/linear.rs`.

use cudakit::{Epilogue, Math, Operands, Output};
use gpu_nn::kernels::linear::product;
use gpu_nn::shape::LinearShape;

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
