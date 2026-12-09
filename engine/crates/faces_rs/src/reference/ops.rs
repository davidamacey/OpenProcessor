//! The reference's operators on `[c][h][w]` maps. Sums are accumulated in `f64` and rounded once.

/// A feature map of one image, channel first.
#[derive(Debug, Clone, PartialEq)]
pub struct Map {
    /// Channels.
    pub c: usize,
    /// Height.
    pub h: usize,
    /// Width.
    pub w: usize,
    /// `[c][h][w]` values.
    pub data: Vec<f32>,
}

impl Map {
    /// A map of zeros.
    #[must_use]
    pub fn zeros(c: usize, h: usize, w: usize) -> Self {
        Self {
            c,
            h,
            w,
            data: vec![0.0; c * h * w],
        }
    }

    fn at(&self, c: usize, y: usize, x: usize) -> f32 {
        self.data[(c * self.h + y) * self.w + x]
    }
}

/// Planar `uint8` pixels `[3][h][w]` as the first layer reads them: `(v - 127.5) / 255`.
#[must_use]
pub fn centred(image: &[u8], h: usize, w: usize) -> Map {
    Map {
        c: 3,
        h,
        w,
        data: image
            .iter()
            .map(|v| ((f64::from(*v) - 127.5) / 255.0) as f32)
            .collect(),
    }
}

/// A convolution with zero padding: `w` is `[oc][ic][k][k]`.
///
/// # Panics
///
/// When `w` or `b` is shorter than the shapes say.
#[must_use]
pub fn conv(
    x: &Map,
    (w, b): (&[f32], &[f32]),
    oc: usize,
    (k, stride, pad): (usize, usize, usize),
) -> Map {
    let oh = (x.h + 2 * pad - k) / stride + 1;
    let ow = (x.w + 2 * pad - k) / stride + 1;
    let mut out = Map::zeros(oc, oh, ow);
    for o in 0..oc {
        for y in 0..oh {
            for xx in 0..ow {
                let mut acc = f64::from(b[o]);
                for ky in 0..k {
                    let Some(iy) = (y * stride + ky).checked_sub(pad).filter(|v| *v < x.h) else {
                        continue;
                    };
                    for kx in 0..k {
                        let Some(ix) = (xx * stride + kx).checked_sub(pad).filter(|v| *v < x.w)
                        else {
                            continue;
                        };
                        for c in 0..x.c {
                            acc += f64::from(x.at(c, iy, ix))
                                * f64::from(w[((o * x.c + c) * k + ky) * k + kx]);
                        }
                    }
                }
                out.data[(o * oh + y) * ow + xx] = acc as f32;
            }
        }
    }
    out
}

/// `max(x, 0)`.
#[must_use]
pub fn relu(mut x: Map) -> Map {
    x.data.iter_mut().for_each(|v| *v = v.max(0.0));
    x
}

/// `x` where it is not negative, `x * slope[c]` where it is.
#[must_use]
pub fn prelu(mut x: Map, slope: &[f32]) -> Map {
    let plane = x.h * x.w;
    for (i, v) in x.data.iter_mut().enumerate() {
        if *v < 0.0 {
            *v *= slope[i / plane];
        }
    }
    x
}

/// `1 / (1 + e^-x)`.
#[must_use]
pub fn sigmoid(mut x: Map) -> Map {
    x.data
        .iter_mut()
        .for_each(|v| *v = (1.0 / (1.0 + (-f64::from(*v)).exp())) as f32);
    x
}

/// `a + b`.
///
/// # Panics
///
/// When the maps differ in shape.
#[must_use]
pub fn add(mut a: Map, b: &Map) -> Map {
    assert_eq!(
        (a.c, a.h, a.w),
        (b.c, b.h, b.w),
        "a sum of maps of one shape"
    );
    a.data.iter_mut().zip(&b.data).for_each(|(x, y)| *x += y);
    a
}

/// `x * scale[c] + shift[c]`.
#[must_use]
pub fn affine(mut x: Map, scale: &[f32], shift: &[f32]) -> Map {
    let plane = x.h * x.w;
    for (i, v) in x.data.iter_mut().enumerate() {
        let c = i / plane;
        *v = *v * scale[c] + shift[c];
    }
    x
}

/// `MaxPool(2, stride 2)`; the sides are even.
///
/// # Panics
///
/// On an odd side.
#[must_use]
pub fn max_pool2(x: &Map) -> Map {
    assert!(
        x.h.is_multiple_of(2) && x.w.is_multiple_of(2),
        "a 2 x 2 pool of even sides"
    );
    let mut out = Map::zeros(x.c, x.h / 2, x.w / 2);
    for c in 0..x.c {
        for y in 0..out.h {
            for xx in 0..out.w {
                let m = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    .iter()
                    .map(|(dy, dx)| x.at(c, 2 * y + dy, 2 * xx + dx))
                    .fold(f32::NEG_INFINITY, f32::max);
                out.data[(c * out.h + y) * out.w + xx] = m;
            }
        }
    }
    out
}

/// `AveragePool(2, stride 2)`; the sides are even.
///
/// # Panics
///
/// On an odd side.
#[must_use]
pub fn avg_pool2(x: &Map) -> Map {
    assert!(
        x.h.is_multiple_of(2) && x.w.is_multiple_of(2),
        "a 2 x 2 pool of even sides"
    );
    let mut out = Map::zeros(x.c, x.h / 2, x.w / 2);
    for c in 0..x.c {
        for y in 0..out.h {
            for xx in 0..out.w {
                let sum: f64 = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    .iter()
                    .map(|(dy, dx)| f64::from(x.at(c, 2 * y + dy, 2 * xx + dx)))
                    .sum();
                out.data[(c * out.h + y) * out.w + xx] = (sum / 4.0) as f32;
            }
        }
    }
    out
}

/// Nearest-neighbour resize to `(h, w)` (asymmetric, floor).
#[must_use]
pub fn upsample_to(x: &Map, (h, w): (usize, usize)) -> Map {
    let mut out = Map::zeros(x.c, h, w);
    for c in 0..x.c {
        for y in 0..h {
            for xx in 0..w {
                out.data[(c * h + y) * w + xx] = x.at(c, y * x.h / h, xx * x.w / w);
            }
        }
    }
    out
}

/// A fully connected layer over the flattened map (channel, row, column): `w` is `[n][c * h * w]`.
///
/// # Panics
///
/// When `w` or `b` is shorter than the shapes say.
#[must_use]
pub fn fc(x: &Map, (w, b): (&[f32], &[f32]), n: usize) -> Vec<f32> {
    let k = x.data.len();
    (0..n)
        .map(|o| {
            let sum: f64 = x
                .data
                .iter()
                .zip(&w[o * k..(o + 1) * k])
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            (sum + f64::from(b[o])) as f32
        })
        .collect()
}
