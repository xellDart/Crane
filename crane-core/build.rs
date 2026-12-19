fn main() {
    println!("cargo::rerun-if-changed=kernels/");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=csrc/");

    #[cfg(feature = "libjpeg")]
    {
        cc::Build::new().file("csrc/jpeg_shim.c").opt_level(2).compile("crane_jpeg_shim");
        println!("cargo::rustc-link-lib=jpeg");
    }

    // Only compile CUDA kernels when the cuda feature is enabled.
    #[cfg(feature = "cuda")]
    {
        use std::env;
        use std::path::PathBuf;

        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

        let builder = bindgen_cuda::Builder::default()
            .kernel_paths_glob("kernels/**/*.cu")
            .arg("--expt-relaxed-constexpr")
            .arg("-std=c++17")
            .arg("-O3");

        let bindings = builder
            .build_ptx()
            .expect("Failed to compile CUDA kernels");
        bindings
            .write(out_dir.join("crane_kernels_ptx.rs"))
            .expect("Failed to write PTX bindings");
    }
}
