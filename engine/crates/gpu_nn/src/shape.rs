//! Shapes shared by the launchers and the host references.

use thiserror::Error;

/// A shape that no kernel launch or reference can make sense of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ShapeError {
    /// A dimension that must be positive is zero.
    #[error("{0} must be positive")]
    Zero(&'static str),
    /// The (dilated) kernel does not fit the padded input, so the output would be empty.
    #[error("the {0} of the kernel does not fit the padded input")]
    KernelTooLarge(&'static str),
}

/// A 2-D convolution's operand: an NHWC input of `batch` images of `h * w` pixels and `c` channels
/// read through a `kh * kw` kernel.
///
/// The output of `elementwise_im2col_*` is `batch * oh * ow` rows of `kh * kw * c` columns, tap-major.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Im2colShape {
    /// Images in the batch.
    pub batch: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Input channels.
    pub c: usize,
    /// Kernel height and width.
    pub kernel: (usize, usize),
    /// Stride along height and width.
    pub stride: (usize, usize),
    /// Zero padding on each side along height and width.
    pub pad: (usize, usize),
    /// Dilation along height and width.
    pub dilation: (usize, usize),
}

impl Im2colShape {
    /// The output height and width: `floor((size + 2 * pad - dilation * (kernel - 1) - 1) / stride) + 1`.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] for a zero dimension, stride or dilation, or a kernel larger than the padded input.
    pub fn out_size(&self) -> Result<(usize, usize), ShapeError> {
        for (name, value) in [
            ("batch", self.batch),
            ("height", self.h),
            ("width", self.w),
            ("channels", self.c),
            ("kernel height", self.kernel.0),
            ("kernel width", self.kernel.1),
        ] {
            if value == 0 {
                return Err(ShapeError::Zero(name));
            }
        }
        for (name, (along_h, along_w)) in [("stride", self.stride), ("dilation", self.dilation)] {
            if along_h == 0 || along_w == 0 {
                return Err(ShapeError::Zero(name));
            }
        }
        let along =
            |name, size: usize, kernel: usize, pad: usize, stride: usize, dilation: usize| {
                let reach = dilation * (kernel - 1) + 1;
                let padded = size + 2 * pad;
                if reach > padded {
                    return Err(ShapeError::KernelTooLarge(name));
                }
                Ok((padded - reach) / stride + 1)
            };
        Ok((
            along(
                "height",
                self.h,
                self.kernel.0,
                self.pad.0,
                self.stride.0,
                self.dilation.0,
            )?,
            along(
                "width",
                self.w,
                self.kernel.1,
                self.pad.1,
                self.stride.1,
                self.dilation.1,
            )?,
        ))
    }

    /// Elements of the input.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] as [`Self::out_size`].
    pub fn input_len(&self) -> Result<usize, ShapeError> {
        self.out_size()?;
        Ok(self.batch * self.h * self.w * self.c)
    }

    /// Elements of the im2col matrix.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] as [`Self::out_size`].
    pub fn output_len(&self) -> Result<usize, ShapeError> {
        let (oh, ow) = self.out_size()?;
        Ok(self.batch * oh * ow * self.kernel.0 * self.kernel.1 * self.c)
    }
}
