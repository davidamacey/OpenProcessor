//! Launchers of the `track` area: the visual tracker's feature extraction, 2-D transform, filter
//! update, response, channel weights and peak search. Host references and emulations:
//! [`crate::reference::track`]; device code: `engine/kernels/op-nn-kernels/src/track/`.
//!
//! Every method queues launches on `stream` after checking each buffer against the shape, because
//! the kernels index unchecked. All FP32; complex data is interleaved `[re, im]`; a feature
//! batch is `[target][channel][n * n]` and the filter state is `[slot][channel][n * n]` (the
//! `FilterState` layout of the reference), `n` a power of two the transform supports.

use cudakit::cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchArgs, LaunchConfig, PushKernelArg,
};
use cudakit::{Error, check_len, element_count};

mod spans;
pub use spans::{Span, SpanMut};

use super::conv::scalars_of;
use super::launch::{elements, u32_of, unsupported};
use super::{NnKernels, NnRuntime};
use crate::reference::track::{CONSTS_LEN, FeatureShape};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "track_features_f32",
    "track_fft2_f32",
    "track_train_f32",
    "track_respond_f32",
    "track_weights_f32",
    "track_peak_f32",
];

/// The side lengths the transform kernel supports (a power of two a shared-memory tile holds, with
/// a twiddle table; the largest is `fft::MAX_SIDE` of the device crate).
pub const SIDES: [usize; 2] = [16, 32];

/// Threads per block of `track_train_f32`, one block per `(target, channel)`: `filter::TRAIN_THREADS`
/// of the device crate and [`crate::reference::track::TRAIN_THREADS`] on the host
/// (`tests/kernel_abi.rs` keeps the three equal).
pub const TRAIN_THREADS: u32 = 256;

/// Threads per block of `track_peak_f32`, one block per target: `peak::PEAK_THREADS` of the device
/// crate (`tests/kernel_abi.rs` keeps the two equal).
pub const PEAK_THREADS: u32 = 256;

/// Floats a target's peak takes in `track_peak_f32`'s output: `[dx, dy, peak, 0]`.
const PEAK_ONLY: usize = 4;

/// Most channels `track_weights_f32` serves, one warp each: `filter::MAX_CHANNELS` of the device
/// crate (`tests/kernel_abi.rs` keeps the two equal). The shipped configuration has 10 to 28.
pub const MAX_CHANNELS: usize = 32;

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[
    (
        "track_features_f32",
        "frame: &[u8], boxes: &[f32], consts: &[f32], window: &[f32], out: DisjointSlice<f32>, \
         targets: u32, n: u32, width: u32, height: u32, pitch: u32, use_cn: u32, use_hog: u32",
    ),
    (
        "track_fft2_f32",
        "data: DisjointSlice<f32>, tw: &[f32], items: u32, n: u32, log2n: u32, inverse: u32",
    ),
    (
        "track_train_f32",
        "x: &[f32], y: &[f32], slots: &[u32], rates: &[f32], a: DisjointSlice<f32>, \
         b: DisjointSlice<f32>, lambda: DisjointSlice<f32>, targets: u32, channels: u32, n: u32, \
         reg: f32",
    ),
    (
        "track_respond_f32",
        "x: &[f32], a: &[f32], b: &[f32], lambda: &[f32], weights: &[f32], slots: &[u32], \
         out: DisjointSlice<f32>, targets: u32, channels: u32, n: u32",
    ),
    (
        "track_weights_f32",
        "x: &[f32], a: &[f32], b: &[f32], lambda: &[f32], slots: &[u32], rates: &[f32], \
         weights: DisjointSlice<f32>, targets: u32, channels: u32, n: u32",
    ),
    (
        "track_peak_f32",
        "resp: &[f32], out: DisjointSlice<f32>, targets: u32, n: u32, stride: u32",
    ),
];

/// An interleaved RGB frame on the device.
#[derive(Debug, Clone, Copy)]
pub struct DeviceFrame<'a> {
    /// `height * pitch` bytes.
    pub data: &'a CudaView<'a, u8>,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Bytes per row.
    pub pitch: usize,
}

/// An interleaved RGB frame named by address ([`Span`]).
#[derive(Debug, Clone, Copy)]
pub struct FrameSpan<'a> {
    /// `height * pitch` bytes.
    pub data: Span<'a, u8>,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Bytes per row.
    pub pitch: usize,
}

/// The filter state, all slots, named by address and read.
#[derive(Debug, Clone, Copy)]
pub struct StateSpans<'a> {
    /// `A`.
    pub a: Span<'a, f32>,
    /// `B`.
    pub b: Span<'a, f32>,
    /// `lambda`.
    pub lambda: Span<'a, f32>,
}

/// The filter state, all slots, named by address and written.
#[derive(Debug)]
pub struct StateSpansMut<'a> {
    /// `A`.
    pub a: SpanMut<'a, f32>,
    /// `B`.
    pub b: SpanMut<'a, f32>,
    /// `lambda`.
    pub lambda: SpanMut<'a, f32>,
}

/// The filter state of the device, all slots (the layout of `reference::track::FilterState`).
#[derive(Debug)]
pub struct StateMut<'a, 'b> {
    /// `A`, `[slot][channel][n * n]` complex.
    pub a: &'b mut CudaViewMut<'a, f32>,
    /// `B`, `[slot][channel][n * n]`.
    pub b: &'b mut CudaViewMut<'a, f32>,
    /// `lambda`, `[slot][channel]`.
    pub lambda: &'b mut CudaViewMut<'a, f32>,
}

/// The filter state, read.
#[derive(Debug, Clone, Copy)]
pub struct StateRef<'a> {
    /// `A`.
    pub a: &'a CudaView<'a, f32>,
    /// `B`.
    pub b: &'a CudaView<'a, f32>,
    /// `lambda`.
    pub lambda: &'a CudaView<'a, f32>,
}

/// The batch a filter kernel runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Batch {
    /// Targets in the batch.
    pub targets: usize,
    /// Channels per target.
    pub channels: usize,
    /// Feature image side.
    pub n: usize,
}

impl Batch {
    fn plane(&self) -> usize {
        self.n * self.n
    }

    fn check(&self, context: &'static str) -> Result<(), Error> {
        if self.targets == 0 || self.channels == 0 {
            return Err(unsupported(context, "empty batch"));
        }
        if !SIDES.contains(&self.n) {
            return Err(unsupported(
                context,
                format!("feature side {} is not one of {SIDES:?}", self.n),
            ));
        }
        Ok(())
    }

    /// Complex elements of a spectrum batch.
    fn spectra(&self, context: &'static str) -> Result<usize, Error> {
        Ok(2 * element_count(context, &[self.targets, self.channels, self.plane()])?)
    }
}

/// The `track` kernels, loaded for one device.
#[derive(Debug)]
pub struct Track {
    features: CudaFunction,
    fft: CudaFunction,
    train: CudaFunction,
    respond: CudaFunction,
    weights: CudaFunction,
    peak: CudaFunction,
}

impl Track {
    /// Loads the `track` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Track)?;
        Ok(Self {
            features: kernels.function("track_features_f32")?,
            fft: kernels.function("track_fft2_f32")?,
            train: kernels.function("track_train_f32")?,
            respond: kernels.function("track_respond_f32")?,
            weights: kernels.function("track_weights_f32")?,
            peak: kernels.function("track_peak_f32")?,
        })
    }

    /// [`Self::features_at`] over views: the launch waits on and records the views' events, as
    /// cudarc tracks them.
    ///
    /// # Errors
    ///
    /// As [`Self::features_at`].
    pub fn features(
        &self,
        stream: &CudaStream,
        frame: DeviceFrame<'_>,
        (boxes, tables): (&CudaView<'_, f32>, (&CudaView<'_, f32>, &CudaView<'_, f32>)),
        shape: &FeatureShape,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let (data, _data) = spans::read(frame.data, stream);
        let (boxes, _boxes) = spans::read(boxes, stream);
        let (consts, _consts) = spans::read(tables.0, stream);
        let (window, _window) = spans::read(tables.1, stream);
        let (out, _out) = spans::write(out, stream);
        let frame = FrameSpan {
            data,
            width: frame.width,
            height: frame.height,
            pitch: frame.pitch,
        };
        self.features_at(stream, frame, (boxes, (consts, window)), shape, out)
    }

    /// Writes the windowed feature channels of `shape.targets` regions (`boxes`: four floats each)
    /// into `out`, `[target][channel][n * n]` complex. The buffers are named by address, and no
    /// event is created, recorded or waited on: the caller keeps the launch in order with every
    /// other use of the memory (one stream, or work it has already waited for).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape, a side the transform does not support or no
    /// feature on; [`Error::BufferLength`] when a buffer does not cover the shape; a launch error.
    pub fn features_at(
        &self,
        stream: &CudaStream,
        frame: FrameSpan<'_>,
        (boxes, tables): (Span<'_, f32>, (Span<'_, f32>, Span<'_, f32>)),
        shape: &FeatureShape,
        out: SpanMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "track_features";
        let batch = Batch {
            targets: shape.targets,
            channels: shape.channels(),
            n: shape.n,
        };
        batch.check(context)?;
        let (consts, window) = tables;
        if frame.width == 0 || frame.height == 0 || frame.pitch < 3 * frame.width {
            return Err(unsupported(
                context,
                "an empty frame or a pitch under 3 * width",
            ));
        }
        check_len(context, frame.pitch * frame.height, frame.data.len())?;
        check_len(context, 4 * shape.targets, boxes.len())?;
        check_len(context, CONSTS_LEN, consts.len())?;
        check_len(context, batch.plane(), window.len())?;
        check_len(context, batch.spectra(context)?, out.len())?;
        let words = scalars_of(
            context,
            &[
                shape.targets,
                shape.n,
                frame.width,
                frame.height,
                frame.pitch,
                usize::from(shape.use_cn),
                usize::from(shape.use_hog),
            ],
        )?;
        let grid = elements(context, shape.targets * batch.plane())?;
        let lens = [
            frame.data.len() as u64,
            boxes.len() as u64,
            consts.len() as u64,
            window.len() as u64,
            out.len() as u64,
        ];
        let ptrs = [
            frame.data.address(),
            boxes.address(),
            consts.address(),
            window.address(),
            out.address(),
        ];
        let mut launch = stream.launch_builder(&self.features);
        push_slices(&mut launch, &ptrs, &lens);

        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `track_features_f32` of `ABI`: five slices (pointer, `u64` length)
        // then seven `u32` in the order of `words`; the frame, boxes, tables and output were
        // checked against the shape, and the kernel clamps every frame coordinate into the
        // checked frame; one thread per (target, feature pixel), each writing only its own samples.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// [`Self::fft2_at`] over views, tracked as cudarc does.
    ///
    /// # Errors
    ///
    /// As [`Self::fft2_at`].
    pub fn fft2(
        &self,
        stream: &CudaStream,
        data: &mut CudaViewMut<'_, f32>,
        tw: &CudaView<'_, f32>,
        dims: (usize, usize),
        inverse: bool,
    ) -> Result<(), Error> {
        let (data, _data) = spans::write(data, stream);
        let (tw, _tw) = spans::read(tw, stream);
        self.fft2_at(stream, data, tw, dims, inverse)
    }

    /// The 2-D transform in place of `items` images of `n x n` complex samples: every row, then
    /// every column. The inverse scales by `1 / n^2`.
    ///
    /// # Errors
    ///
    /// As [`Self::features_at`], for the images and the twiddle table (`n` floats,
    /// `reference::track::twiddles`).
    pub fn fft2_at(
        &self,
        stream: &CudaStream,
        data: SpanMut<'_, f32>,
        tw: Span<'_, f32>,
        (items, n): (usize, usize),
        inverse: bool,
    ) -> Result<(), Error> {
        let context = "track_fft";
        Batch {
            targets: items,
            channels: 1,
            n,
        }
        .check(context)?;
        check_len(
            context,
            2 * element_count(context, &[items, n, n])?,
            data.len(),
        )?;
        check_len(context, n, tw.len())?;
        let log2n = n.trailing_zeros() as usize;
        let lens = [data.len() as u64, tw.len() as u64];
        let ptrs = [data.address(), tw.address()];
        let grid = LaunchConfig {
            grid_dim: (u32_of(context, items)?, 1, 1),
            block_dim: (u32_of(context, n * n / 2)?, 1, 1),
            shared_mem_bytes: 0,
        };
        let words = scalars_of(context, &[items, n, log2n, usize::from(inverse)])?;
        let mut launch = stream.launch_builder(&self.fft);
        push_slices(&mut launch, &ptrs, &lens);

        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `track_fft2_f32` of `ABI`: two slices (pointer, `u64` length) then
        // four `u32` in the order of `words`; `data` holds `items` images of `n x n` complex
        // samples and `tw` the `n` floats the side needs (both checked); one block per image, each
        // touching only its own image, and `n` is a side the kernel's shared tiles hold.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// [`Self::train_at`] over views, tracked as cudarc does.
    ///
    /// # Errors
    ///
    /// As [`Self::train_at`].
    pub fn train(
        &self,
        stream: &CudaStream,
        batch: Batch,
        (x, y): (&CudaView<'_, f32>, &CudaView<'_, f32>),
        (slots, rates): (&CudaView<'_, u32>, &CudaView<'_, f32>),
        state: StateMut<'_, '_>,
        reg: f32,
    ) -> Result<(), Error> {
        let (x, _x) = spans::read(x, stream);
        let (y, _y) = spans::read(y, stream);
        let (slots, _slots) = spans::read(slots, stream);
        let (rates, _rates) = spans::read(rates, stream);
        let (a, _a) = spans::write(state.a, stream);
        let (b, _b) = spans::write(state.b, stream);
        let (lambda, _lambda) = spans::write(state.lambda, stream);
        let state = StateSpansMut { a, b, lambda };
        self.train_at(stream, batch, (x, y), (slots, rates), state, reg)
    }

    /// Moves the slots' filters toward the batch's spectra `x` (`[target][channel][n * n]`
    /// complex) against the desired spectrum `y` (`n * n` complex). `slots` is `[target]` and
    /// `rates` `[target][2]` (filter rate, weights rate; 1 replaces). Buffers by address, as
    /// [`Self::features_at`].
    ///
    /// # Errors
    ///
    /// As [`Self::features_at`]; the slot count is the state's, and the kernel writes nothing for
    /// a slot outside it.
    pub fn train_at(
        &self,
        stream: &CudaStream,
        batch: Batch,
        (x, y): (Span<'_, f32>, Span<'_, f32>),
        (slots, rates): (Span<'_, u32>, Span<'_, f32>),
        state: StateSpansMut<'_>,
        reg: f32,
    ) -> Result<(), Error> {
        let context = "track_train";
        batch.check(context)?;
        check_len(context, batch.spectra(context)?, x.len())?;
        check_len(context, 2 * batch.plane(), y.len())?;
        check_len(context, batch.targets, slots.len())?;
        check_len(context, 2 * batch.targets, rates.len())?;
        check_state_len(
            context,
            &batch,
            state.a.len(),
            state.b.len(),
            state.lambda.len(),
        )?;
        let words = scalars_of(context, &[batch.targets, batch.channels, batch.n])?;
        let grid = LaunchConfig {
            grid_dim: (u32_of(context, batch.targets * batch.channels)?, 1, 1),
            block_dim: (TRAIN_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let lens = [
            x.len() as u64,
            y.len() as u64,
            slots.len() as u64,
            rates.len() as u64,
            state.a.len() as u64,
            state.b.len() as u64,
            state.lambda.len() as u64,
        ];
        let ptrs = [
            x.address(),
            y.address(),
            slots.address(),
            rates.address(),
            state.a.address(),
            state.b.address(),
            state.lambda.address(),
        ];
        let mut launch = stream.launch_builder(&self.train);
        push_slices(&mut launch, &ptrs, &lens);

        for word in &words {
            launch.arg(word);
        }
        launch.arg(&reg);
        // SAFETY: the kernel is `track_train_f32` of `ABI`: seven slices (pointer, `u64` length),
        // three `u32` in the order of `words`, then `reg` (`f32`); the buffers are the sizes
        // checked above, the kernel writes nothing for a slot beyond the state, and one thread
        // owns each (target, channel), whose slot rows are its own while a slot appears once.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// [`Self::respond_at`] over views, tracked as cudarc does.
    ///
    /// # Errors
    ///
    /// As [`Self::respond_at`].
    pub fn respond(
        &self,
        stream: &CudaStream,
        batch: Batch,
        (x, slots): (&CudaView<'_, f32>, &CudaView<'_, u32>),
        (state, weights): (StateRef<'_>, &CudaView<'_, f32>),
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let (x, _x) = spans::read(x, stream);
        let (slots, _slots) = spans::read(slots, stream);
        let (state, _state) = state_spans(state, stream);
        let (weights, _weights) = spans::read(weights, stream);
        let (out, _out) = spans::write(out, stream);
        self.respond_at(stream, batch, (x, slots), (state, weights), out)
    }

    /// The weighted response spectra `out` (`[target][n * n]` complex) of the batch's spectra
    /// `x` against the slots' filters. Buffers by address, as [`Self::features_at`].
    ///
    /// # Errors
    ///
    /// As [`Self::train_at`].
    pub fn respond_at(
        &self,
        stream: &CudaStream,
        batch: Batch,
        (x, slots): (Span<'_, f32>, Span<'_, u32>),
        (state, weights): (StateSpans<'_>, Span<'_, f32>),
        out: SpanMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "track_respond";
        batch.check(context)?;
        check_len(context, batch.spectra(context)?, x.len())?;
        check_len(context, batch.targets, slots.len())?;
        check_state_len(
            context,
            &batch,
            state.a.len(),
            state.b.len(),
            state.lambda.len(),
        )?;
        check_len(context, state.lambda.len(), weights.len())?;
        check_len(context, 2 * batch.targets * batch.plane(), out.len())?;
        let words = scalars_of(context, &[batch.targets, batch.channels, batch.n])?;
        let grid = elements(context, batch.targets * batch.plane())?;
        let lens = [
            x.len() as u64,
            state.a.len() as u64,
            state.b.len() as u64,
            state.lambda.len() as u64,
            weights.len() as u64,
            slots.len() as u64,
            out.len() as u64,
        ];
        let ptrs = [
            x.address(),
            state.a.address(),
            state.b.address(),
            state.lambda.address(),
            weights.address(),
            slots.address(),
            out.address(),
        ];
        let mut launch = stream.launch_builder(&self.respond);
        push_slices(&mut launch, &ptrs, &lens);

        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `track_respond_f32` of `ABI`: seven slices (pointer, `u64`
        // length) then three `u32` in the order of `words`; the buffers are the sizes checked
        // above and the kernel's reads of the state are bounds-checked; one thread per (target,
        // frequency), each writing only its own sample.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// [`Self::weights_at`] over views, tracked as cudarc does.
    ///
    /// # Errors
    ///
    /// As [`Self::weights_at`].
    pub fn weights(
        &self,
        stream: &CudaStream,
        batch: Batch,
        (x, state): (&CudaView<'_, f32>, StateRef<'_>),
        (slots, rates): (&CudaView<'_, u32>, &CudaView<'_, f32>),
        weights: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let (x, _x) = spans::read(x, stream);
        let (state, _state) = state_spans(state, stream);
        let (slots, _slots) = spans::read(slots, stream);
        let (rates, _rates) = spans::read(rates, stream);
        let (weights, _weights) = spans::write(weights, stream);
        self.weights_at(stream, batch, (x, state), (slots, rates), weights)
    }

    /// Moves the slots' channel weights toward the reliabilities of the batch's spectra `x` (after
    /// [`Self::train_at`] on the same batch). Buffers by address, as [`Self::features_at`].
    ///
    /// # Errors
    ///
    /// As [`Self::train_at`].
    pub fn weights_at(
        &self,
        stream: &CudaStream,
        batch: Batch,
        (x, state): (Span<'_, f32>, StateSpans<'_>),
        (slots, rates): (Span<'_, u32>, Span<'_, f32>),
        weights: SpanMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "track_weights";
        batch.check(context)?;
        if batch.channels > MAX_CHANNELS {
            return Err(unsupported(
                context,
                format!("{} channels, at most {MAX_CHANNELS}", batch.channels),
            ));
        }
        check_len(context, batch.spectra(context)?, x.len())?;
        check_len(context, batch.targets, slots.len())?;
        check_len(context, 2 * batch.targets, rates.len())?;
        check_state_len(
            context,
            &batch,
            state.a.len(),
            state.b.len(),
            state.lambda.len(),
        )?;
        check_len(context, state.lambda.len(), weights.len())?;
        let words = scalars_of(context, &[batch.targets, batch.channels, batch.n])?;
        let grid = LaunchConfig {
            grid_dim: (u32_of(context, batch.targets)?, 1, 1),
            block_dim: (u32_of(context, 32 * batch.channels)?, 1, 1),
            shared_mem_bytes: 0,
        };
        let lens = [
            x.len() as u64,
            state.a.len() as u64,
            state.b.len() as u64,
            state.lambda.len() as u64,
            slots.len() as u64,
            rates.len() as u64,
            weights.len() as u64,
        ];
        let ptrs = [
            x.address(),
            state.a.address(),
            state.b.address(),
            state.lambda.address(),
            slots.address(),
            rates.address(),
            weights.address(),
        ];
        let mut launch = stream.launch_builder(&self.weights);
        push_slices(&mut launch, &ptrs, &lens);

        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `track_weights_f32` of `ABI`: seven slices (pointer, `u64`
        // length) then three `u32` in the order of `words`; the buffers are the sizes checked
        // above, the kernel writes nothing for a slot beyond the state, and one block owns each
        // target's slot row while a slot appears once.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// [`Self::peak_at`] over views, tracked as cudarc does.
    ///
    /// # Errors
    ///
    /// As [`Self::peak_at`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn peak(
        &self,
        stream: &CudaStream,
        dims: (usize, usize),
        resp: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let (resp, _resp) = spans::read(resp, stream);
        let (out, _out) = spans::write(out, stream);
        self.peak_at(stream, dims, resp, out)
    }

    /// `[dx, dy, peak, 0]` of every target's response map (`resp`, `[target][n * n]` complex).
    /// Buffers by address, as [`Self::features_at`].
    ///
    /// # Errors
    ///
    /// As [`Self::train_at`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn peak_at(
        &self,
        stream: &CudaStream,
        dims: (usize, usize),
        resp: Span<'_, f32>,
        out: SpanMut<'_, f32>,
    ) -> Result<(), Error> {
        self.peak_stride(stream, dims, resp, out, PEAK_ONLY)
    }

    /// [`Self::peak_maps_at`] over views, tracked as cudarc does.
    ///
    /// # Errors
    ///
    /// As [`Self::peak_maps_at`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn peak_maps(
        &self,
        stream: &CudaStream,
        dims: (usize, usize),
        resp: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let (resp, _resp) = spans::read(resp, stream);
        let (out, _out) = spans::write(out, stream);
        self.peak_maps_at(stream, dims, resp, out)
    }

    /// The peak of every target's response map (`resp`, `[target][n * n]` complex) with the real
    /// half of the map behind it: `out` is `[target][4 + n * n]`, the target's `[dx, dy, peak, 0]`
    /// and then its `n * n` real samples in row-major order (the values of `resp`, bit for bit), so
    /// one read of `out` brings back what the tracker uses of a frame. Buffers by address, as
    /// [`Self::features_at`].
    ///
    /// # Errors
    ///
    /// As [`Self::train_at`].
    pub fn peak_maps_at(
        &self,
        stream: &CudaStream,
        (targets, n): (usize, usize),
        resp: Span<'_, f32>,
        out: SpanMut<'_, f32>,
    ) -> Result<(), Error> {
        self.peak_stride(stream, (targets, n), resp, out, PEAK_ONLY + n * n)
    }

    /// The one launch of `track_peak_f32`: `stride` floats of `out` per target.
    fn peak_stride(
        &self,
        stream: &CudaStream,
        (targets, n): (usize, usize),
        resp: Span<'_, f32>,
        out: SpanMut<'_, f32>,
        stride: usize,
    ) -> Result<(), Error> {
        let context = "track_peak";
        Batch {
            targets,
            channels: 1,
            n,
        }
        .check(context)?;
        check_len(
            context,
            2 * element_count(context, &[targets, n, n])?,
            resp.len(),
        )?;
        check_len(
            context,
            element_count(context, &[targets, stride])?,
            out.len(),
        )?;
        let words = scalars_of(context, &[targets, n, stride])?;
        let grid = LaunchConfig {
            grid_dim: (u32_of(context, targets)?, 1, 1),
            block_dim: (PEAK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let lens = [resp.len() as u64, out.len() as u64];
        let ptrs = [resp.address(), out.address()];
        let mut launch = stream.launch_builder(&self.peak);
        push_slices(&mut launch, &ptrs, &lens);

        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `track_peak_f32` of `ABI`: two slices (pointer, `u64` length) then
        // `targets`, `n` and `stride` (`u32`); the buffers are the sizes checked above, `stride`
        // is 4 or `4 + n * n`; one block per target, whose thread 0 alone writes the target's four
        // peak floats and whose threads write only the map samples they scan.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}

/// Pushes the slice parameters of a kernel, each as its device address and its length.
fn push_slices<'a>(launch: &mut LaunchArgs<'a>, ptrs: &'a [u64], lens: &'a [u64]) {
    for (ptr, len) in ptrs.iter().zip(lens) {
        launch.arg(ptr).arg(len);
    }
}

/// The state views as spans for one launch; the guards record the views' read events on drop.
fn state_spans<'a>(
    state: StateRef<'a>,
    stream: &'a CudaStream,
) -> (StateSpans<'a>, [cudakit::cudarc::driver::SyncOnDrop<'a>; 3]) {
    let (a, ga) = spans::read(state.a, stream);
    let (b, gb) = spans::read(state.b, stream);
    let (lambda, gl) = spans::read(state.lambda, stream);
    (StateSpans { a, b, lambda }, [ga, gb, gl])
}

/// The three state buffers agree: `A` is complex `B`, and `lambda` has one entry per channel row.
fn check_state_len(
    context: &'static str,
    batch: &Batch,
    a: usize,
    b: usize,
    lambda: usize,
) -> Result<(), Error> {
    let row = batch.channels * batch.plane();
    if b == 0 || !b.is_multiple_of(row) {
        return Err(unsupported(
            context,
            format!(
                "a state of {b} B entries is not whole slots of {} channels",
                batch.channels
            ),
        ));
    }
    check_len(context, 2 * b, a)?;
    check_len(context, b / batch.plane(), lambda)
}
