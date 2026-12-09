use super::*;

fn avc_record(sps: &[&[u8]], pps: &[&[u8]], length_size: u8) -> Vec<u8> {
    let mut r = vec![
        1,
        0x64,
        0,
        0x1f,
        0xFC | (length_size - 1),
        0xE0 | sps.len() as u8,
    ];
    for s in sps {
        r.extend((s.len() as u16).to_be_bytes());
        r.extend(*s);
    }
    r.push(pps.len() as u8);
    for p in pps {
        r.extend((p.len() as u16).to_be_bytes());
        r.extend(*p);
    }
    r
}

#[test]
fn an_avcc_record_gives_its_length_size_and_parameter_sets_in_order() {
    let record = avc_record(&[&[0x67, 1, 2], &[0x67, 9]], &[&[0x68, 7]], 4);
    let Wire::Nal {
        length_size,
        parameter_sets,
    } = avcc(&record).expect("parses")
    else {
        panic!("NAL wire");
    };
    assert_eq!(length_size, 4);
    assert_eq!(
        parameter_sets,
        [
            0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x67, 9, 0, 0, 0, 1, 0x68, 7
        ]
    );
}

#[test]
fn a_two_byte_length_size_is_read_from_the_low_bits() {
    let record = avc_record(&[&[0x67]], &[&[0x68]], 2);
    let Wire::Nal { length_size, .. } = avcc(&record).expect("parses") else {
        panic!("NAL wire");
    };
    assert_eq!(length_size, 2);
}

#[test]
fn a_cut_avcc_record_is_a_container_error() {
    let record = avc_record(&[&[0x67, 1, 2, 3]], &[&[0x68, 7]], 4);
    for keep in [0, 5, 7, 9, record.len() - 1] {
        assert!(
            matches!(avcc(&record[..keep]), Err(VideoError::Container(_))),
            "{keep}"
        );
    }
}

fn hevc_record(arrays: &[(u8, &[&[u8]])], length_size: u8) -> Vec<u8> {
    let mut r = vec![0u8; 23];
    r[0] = 1;
    r[21] = 0xFC | (length_size - 1);
    r[22] = arrays.len() as u8;
    for (kind, nals) in arrays {
        r.push(0x80 | kind);
        r.extend((nals.len() as u16).to_be_bytes());
        for n in *nals {
            r.extend((n.len() as u16).to_be_bytes());
            r.extend(*n);
        }
    }
    r
}

#[test]
fn an_hvcc_record_gives_every_array_in_order() {
    let record = hevc_record(
        &[
            (32, &[&[0x40, 1]]),
            (33, &[&[0x42, 2]]),
            (34, &[&[0x44, 3], &[0x44, 4]]),
        ],
        4,
    );
    let Wire::Nal {
        length_size,
        parameter_sets,
    } = hvcc(&record).expect("parses")
    else {
        panic!("NAL wire");
    };
    assert_eq!(length_size, 4);
    assert_eq!(
        parameter_sets,
        [
            0, 0, 0, 1, 0x40, 1, 0, 0, 0, 1, 0x42, 2, 0, 0, 0, 1, 0x44, 3, 0, 0, 0, 1, 0x44, 4
        ]
    );
}

#[test]
fn a_cut_hvcc_record_is_a_container_error() {
    let record = hevc_record(&[(32, &[&[0x40, 1, 2]])], 4);
    for keep in [0, 22, 24, record.len() - 1] {
        assert!(
            matches!(hvcc(&record[..keep]), Err(VideoError::Container(_))),
            "{keep}"
        );
    }
}

#[test]
fn only_the_codecs_nvdec_decodes_are_taken() {
    for ok in ["V_VP9", "V_AV1"] {
        assert!(codec_of(ok, None).is_ok(), "{ok}");
    }
    assert!(matches!(
        codec_of("V_MPEG4/ISO/AVC", None),
        Err(VideoError::Container(_))
    ));
    for no in ["V_VP8", "V_MPEG2", "V_THEORA", "V_PRORES"] {
        assert!(
            matches!(codec_of(no, None), Err(VideoError::Unsupported(_))),
            "{no}"
        );
    }
}

#[test]
fn an_av1c_record_gives_its_config_obus_after_the_four_byte_header() {
    let (codec, wire) = codec_of("V_AV1", Some(&[0x81, 0, 0, 0, 0x0A, 0x0B, 1, 2])).expect("av1");
    assert_eq!(codec, VideoCodec::Av1);
    assert_eq!(
        wire,
        Wire::Raw {
            header: vec![0x0A, 0x0B, 1, 2]
        }
    );
}
