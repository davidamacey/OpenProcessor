//! NVRTC through cudarc's raw layer, as `gpu_frame` called it when the engine compiled its kernels
//! at start: `nvrtcCreateProgram`, `nvrtcCompileProgram`, `nvrtcGetCUBINSize`, `nvrtcGetCUBIN`.
//! The library is loaded at run time (cudakit's cudarc, `dynamic-loading`), so the xtask builds
//! on a machine without a toolkit and `build` fails with a message there.
//!
//! Source: `compile_program`, `nvrtc_compile` and `nvrtc_version` of `engine/crates/gpu_frame/src/cuda.rs`
//! of this repository at commit `e8de1cdcff`, moved here when NVRTC left the engine.
//! NVRTC: <https://docs.nvidia.com/cuda/nvrtc/index.html>; cudarc 0.19.10 reached as
//! `cudakit::cudarc` (cudakit 0.3.0 README, "cudarc").

use std::ffi::{CString, c_char, c_int};

use cudakit::cudarc::nvrtc::{result, sys};

use super::Compiler;

/// The NVRTC library found on the library path.
pub(crate) struct Nvrtc;

fn status(call: &str, rc: sys::nvrtcResult) -> Result<(), String> {
    match rc {
        sys::nvrtcResult::NVRTC_SUCCESS => Ok(()),
        other => Err(format!("{call} answered {}", other as i32)),
    }
}

impl Compiler for Nvrtc {
    fn version(&self) -> Result<(i32, i32), String> {
        // SAFETY: probing the loader has no precondition.
        if !unsafe { sys::is_culib_present() } {
            return Err("libnvrtc could not be loaded; put it on LD_LIBRARY_PATH".to_owned());
        }
        let (mut major, mut minor) = (0 as c_int, 0 as c_int);
        // SAFETY: both out-parameters are valid for a write of their type.
        let rc = unsafe { sys::nvrtcVersion(&raw mut major, &raw mut minor) };
        status("nvrtcVersion", rc)?;
        Ok((major, minor))
    }

    fn compile(&self, name: &str, source: &str, options: &[String]) -> Result<Vec<u8>, String> {
        self.version()?;
        let src = CString::new(source).map_err(|_| "NUL byte in kernel source".to_owned())?;
        let cname = CString::new(name).map_err(|_| "NUL byte in program name".to_owned())?;
        let prog = result::create_program(&src, Some(&cname))
            .map_err(|e| format!("nvrtcCreateProgram answered {}", e.0 as i32))?;
        let out = compile_program(prog, options);
        // SAFETY: `prog` was created above and is destroyed once, after its last use.
        let _ = unsafe { result::destroy_program(prog) };
        out
    }
}

fn compile_program(prog: sys::nvrtcProgram, options: &[String]) -> Result<Vec<u8>, String> {
    // SAFETY: `prog` is a live program; the options are owned strings converted to C strings by
    // cudarc for the duration of the call.
    if let Err(e) = unsafe { result::compile_program(prog, options) } {
        // SAFETY: the program is live; the log exists after a failed compile.
        let log = unsafe { result::get_program_log(prog) }.unwrap_or_default();
        let log: Vec<u8> = log
            .iter()
            .take_while(|c| **c != 0)
            .map(|c| *c as u8)
            .collect();
        return Err(format!(
            "nvrtcCompileProgram answered {}: {}",
            e.0 as i32,
            String::from_utf8_lossy(&log)
        ));
    }
    let mut size = 0usize;
    // SAFETY: the program compiled; `size` is a valid out-parameter.
    let rc = unsafe { sys::nvrtcGetCUBINSize(prog, &raw mut size) };
    status("nvrtcGetCUBINSize", rc)?;
    let mut cubin = vec![0u8; size];
    // SAFETY: `cubin` holds exactly the size NVRTC reported for this program's cubin.
    let rc = unsafe { sys::nvrtcGetCUBIN(prog, cubin.as_mut_ptr().cast::<c_char>()) };
    status("nvrtcGetCUBIN", rc)?;
    Ok(cubin)
}
