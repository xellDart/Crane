//! The JPEG decoder and the bicubic resize must reproduce Pillow byte for byte. The fixtures
//! are a small synthetic image, its JPEG encodings, and what Pillow returns for each.

use crane_core::utils::{jpeg, resample};

fn check_jpeg(file: &[u8], expected: &[u8]) {
    let img = jpeg::decode_rgb(file).unwrap().expect("supported JPEG");
    assert_eq!((img.width, img.height), (37, 29));
    assert!(img.rgb == expected, "decoded pixels differ from Pillow");
}

#[test]
fn jpeg_matches_pillow() {
    check_jpeg(include_bytes!("data/baseline_420.jpg"), include_bytes!("data/baseline_420.rgb"));
    check_jpeg(include_bytes!("data/progressive_422.jpg"), include_bytes!("data/progressive_422.rgb"));
    check_jpeg(include_bytes!("data/gray.jpg"), include_bytes!("data/gray.rgb"));
}

#[test]
fn resize_matches_pillow() {
    let src = include_bytes!("data/synthetic_37x29.rgb");
    for threads in [1, 3] {
        let mut out = Vec::new();
        resample::resize_bicubic_rgb_into(src, 37, 29, 64, 32, threads, &mut out);
        assert!(out == include_bytes!("data/synthetic_64x32.rgb"), "enlarged pixels differ from Pillow");
        resample::resize_bicubic_rgb_into(src, 37, 29, 11, 7, threads, &mut out);
        assert!(out == include_bytes!("data/synthetic_11x7.rgb"), "reduced pixels differ from Pillow");
    }
}
