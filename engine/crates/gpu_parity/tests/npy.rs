//! The `.npy` reader against files numpy 2.5.5 wrote (`tests/fixtures/*.npy`, saved with
//! `numpy.save`) and against hand-built headers for the cases numpy does not write.

use gpu_parity::{MAX_NPY_BYTES, NpyArray, NpyData, NpyError};
use half::f16;

fn fixture(name: &str) -> NpyArray {
    NpyArray::load(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    )
    .expect("fixture reads")
}

/// A version 1.0 file with this header dict text, padded to a multiple of 64 as numpy does.
fn v1(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut header = dict.as_bytes().to_vec();
    while !(10 + header.len() + 1).is_multiple_of(64) {
        header.push(b' ');
    }
    header.push(b'\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header);
    out.extend(data);
    out
}

fn f4_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn reads_what_numpy_wrote() {
    let a = fixture("f4_2x3.npy");
    assert_eq!(a.shape(), [2, 3]);
    assert_eq!(a.f32s().unwrap(), [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]);
    assert_eq!(a.len(), 6);

    let b = fixture("f2_5.npy");
    assert_eq!(b.shape(), [5]);
    let want = [1.0, -2.5, 65504.0, 2f64.powi(-24), 0.0].map(f16::from_f64);
    assert_eq!(b.f16s().unwrap(), want);

    let c = fixture("u1_2x2x2.npy");
    assert_eq!(c.shape(), [2, 2, 2]);
    assert_eq!(c.u8s().unwrap(), [0, 1, 2, 3, 4, 5, 6, 7]);

    let d = fixture("i8_scalar.npy");
    assert!(d.shape().is_empty());
    assert_eq!(d.i64s().unwrap(), [-5]);
}

#[test]
fn an_empty_array_has_a_zero_in_its_shape() {
    let a = fixture("f4_empty.npy");
    assert_eq!(a.shape(), [0, 3]);
    assert!(a.is_empty());
    assert!(a.f32s().unwrap().is_empty());
}

#[test]
fn an_accessor_of_the_wrong_type_names_both() {
    let err = fixture("f4_2x3.npy").f16s().unwrap_err();
    assert!(matches!(
        err,
        NpyError::WrongDtype {
            wanted: "f16",
            actual: "f32"
        }
    ));
}

#[test]
fn fortran_order_is_refused() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/f4_fortran.npy");
    assert!(matches!(NpyArray::load(&path), Err(NpyError::FortranOrder)));
}

#[test]
fn reads_every_supported_dtype_from_a_handbuilt_file() {
    let cases: [(&str, Vec<u8>, NpyData); 4] = [
        (
            "<f8",
            1.5f64.to_le_bytes().to_vec(),
            NpyData::F64(vec![1.5]),
        ),
        (
            "<i4",
            (-7i32).to_le_bytes().to_vec(),
            NpyData::I32(vec![-7]),
        ),
        ("|u1", vec![200], NpyData::U8(vec![200])),
        (
            "<f4",
            2.5f32.to_le_bytes().to_vec(),
            NpyData::F32(vec![2.5]),
        ),
    ];
    for (descr, data, want) in cases {
        let file = v1(
            &format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (1,), }}"),
            &data,
        );
        assert_eq!(*NpyArray::parse(&file).unwrap().data(), want, "{descr}");
    }
}

#[test]
fn reads_versions_two_and_three() {
    let dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }\n";
    for version in [2u8, 3] {
        let mut file = vec![0x93, b'N', b'U', b'M', b'P', b'Y', version, 0];
        file.extend((dict.len() as u32).to_le_bytes());
        file.extend(dict.as_bytes());
        file.extend(f4_bytes(&[1.0, 2.0]));
        assert_eq!(
            NpyArray::parse(&file).unwrap().f32s().unwrap(),
            [1.0, 2.0],
            "v{version}"
        );
    }
}

#[test]
fn the_header_may_use_double_quotes_and_any_key_order() {
    let file = v1(
        "{\"shape\": (2,), \"fortran_order\": False, \"descr\": \"<f4\"}",
        &f4_bytes(&[3.0, 4.0]),
    );
    assert_eq!(NpyArray::parse(&file).unwrap().f32s().unwrap(), [3.0, 4.0]);
}

#[test]
fn refuses_what_it_does_not_read() {
    let data = f4_bytes(&[1.0]);
    let header =
        |descr: &str| format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (1,), }}");
    for descr in [">f4", "<c8", "<U3", "<u8", "<f16", "|b1", "O"] {
        let err = NpyArray::parse(&v1(&header(descr), &data)).unwrap_err();
        assert!(
            matches!(err, NpyError::UnsupportedDtype(ref d) if d == descr),
            "{descr}: {err:?}"
        );
    }
}

fn two_floats() -> Vec<u8> {
    v1(
        "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }",
        &f4_bytes(&[1.0, 2.0]),
    )
}

#[test]
fn refuses_files_that_end_early_or_are_not_numpy() {
    let good = two_floats();
    assert!(NpyArray::parse(&good).is_ok());
    assert!(matches!(
        NpyArray::parse(b"not numpy at all"),
        Err(NpyError::BadMagic)
    ));
    for end in [7, 20] {
        assert!(
            matches!(NpyArray::parse(&good[..end]), Err(NpyError::Truncated)),
            "{end}"
        );
    }
}

#[test]
fn refuses_data_of_the_wrong_size() {
    let good = two_floats();
    let short = &good[..good.len() - 4];
    assert!(matches!(
        NpyArray::parse(short),
        Err(NpyError::SizeMismatch {
            expected: 8,
            actual: 4
        })
    ));
    let mut long = good;
    long.push(0);
    assert!(matches!(
        NpyArray::parse(&long),
        Err(NpyError::SizeMismatch {
            expected: 8,
            actual: 9
        })
    ));
}

#[test]
fn refuses_versions_it_does_not_know() {
    for (major, minor) in [(4, 0), (1, 1)] {
        let mut file = two_floats();
        file[6] = major;
        file[7] = minor;
        assert!(
            matches!(
                NpyArray::parse(&file),
                Err(NpyError::UnsupportedVersion { .. })
            ),
            "{major}.{minor}"
        );
    }
}

#[test]
fn refuses_malformed_headers() {
    for dict in [
        "[1, 2]",
        "{'descr': '<f4', 'shape': (1,), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (1,), 'extra': 1, }",
        "{'descr': '<f4', 'descr': '<f4', 'fortran_order': False, 'shape': (1,), }",
        "{'descr': '<f4', 'fortran_order': maybe, 'shape': (1,), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (-1,), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': 3, }",
        "{descr: '<f4'}",
    ] {
        let err = NpyArray::parse(&v1(dict, &f4_bytes(&[1.0]))).unwrap_err();
        assert!(matches!(err, NpyError::BadHeader(_)), "{dict}: {err:?}");
    }
}

#[test]
fn a_shape_that_overflows_or_exceeds_the_bound_is_refused_before_any_allocation() {
    let huge = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': ({}, 4), }}",
        usize::MAX / 2
    );
    assert!(matches!(
        NpyArray::parse(&v1(&huge, &[])),
        Err(NpyError::TooLarge)
    ));
    let over = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': ({},), }}",
        MAX_NPY_BYTES / 8 + 1
    );
    assert!(matches!(
        NpyArray::parse(&v1(&over, &[])),
        Err(NpyError::TooLarge)
    ));
}

#[test]
fn an_oversized_header_is_refused() {
    let mut file = b"\x93NUMPY\x02\x00".to_vec();
    file.extend(u32::MAX.to_le_bytes());
    assert!(matches!(
        NpyArray::parse(&file),
        Err(NpyError::HeaderTooLong(_))
    ));
}

#[test]
fn a_missing_file_is_an_io_error_with_its_path() {
    let err = NpyArray::load(std::path::Path::new("/nonexistent/golden.npy")).unwrap_err();
    assert!(matches!(err, NpyError::Io { ref path, .. } if path.ends_with("golden.npy")));
}
