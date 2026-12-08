use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap();

    // Locate installed MuJoCo C headers & dylib inside workspace .venv (or MUJOCO_DIR override)
    let mujoco_dir = env::var("MUJOCO_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let py_site = repo_root
                .join(".venv")
                .join("lib")
                .join("python3.12")
                .join("site-packages")
                .join("mujoco");
            if py_site.is_dir() {
                py_site
            } else {
                panic!(
                    "Could not locate MuJoCo directory at {:?}. Set MUJOCO_DIR env var.",
                    py_site
                );
            }
        });

    let include_dir = mujoco_dir.join("include");
    assert!(
        include_dir.join("mujoco").join("mujoco.h").is_file(),
        "Missing mujoco.h under {:?}",
        include_dir
    );

    // Find exact libmujoco*.dylib name dynamically
    let mut dylib_fname: Option<String> = None;
    for entry in std::fs::read_dir(&mujoco_dir).expect("read mujoco_dir") {
        let entry = entry.unwrap();
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.starts_with("libmujoco") && fname.ends_with(".dylib") {
            dylib_fname = Some(fname);
            break;
        }
    }
    let dylib_fname = dylib_fname.expect("No libmujoco*.dylib found in mujoco_dir");
    let lib_name = dylib_fname
        .trim_start_matches("lib")
        .trim_end_matches(".dylib")
        .to_string();

    // macOS MuJoCo wheel dylib has LC_ID_DYLIB = @rpath/mujoco.framework/Versions/A/<dylib_fname>.
    // Mirror that framework layout inside OUT_DIR via a symlink and add OUT_DIR to rpath so the
    // binary launches directly with zero DYLD_LIBRARY_PATH hacks.
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let fw_dir = out_dir.join("mujoco.framework").join("Versions").join("A");
    std::fs::create_dir_all(&fw_dir).expect("create mujoco.framework/Versions/A");
    let link_path = fw_dir.join(&dylib_fname);
    let _ = std::fs::remove_file(&link_path);
    #[cfg(unix)]
    std::os::unix::fs::symlink(mujoco_dir.join(&dylib_fname), &link_path)
        .expect("symlink libmujoco dylib");

    println!("cargo:rerun-if-changed=csrc/mujoco_shim.c");
    println!("cargo:rerun-if-env-changed=MUJOCO_DIR");

    cc::Build::new()
        .file("csrc/mujoco_shim.c")
        .include(&include_dir)
        .flag_if_supported("-O3")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("mujoco_shim");

    println!("cargo:rustc-link-search=native={}", mujoco_dir.display());
    println!("cargo:rustc-link-lib=dylib={}", lib_name);
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", mujoco_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
}
