# Linux packages

Use `lm-blaze-linux-x86_64.tar.gz` on an x86-64 Linux host. Use `lm-blaze-linux-aarch64.tar.gz` for an Arm64 host such as Grace. The host architecture determines the package. Each CUDA library includes the same NVIDIA GPU targets.

Extract the appropriate archive and work from the extracted directory. The example below uses the Arm64 package.

```sh
tar xzf lm-blaze-linux-aarch64.tar.gz
cd lm-blaze-linux-aarch64
sha256sum --check SHA256SUMS
bin/check-cpu
bin/blaze-llama --help
bin/blaze-plan --help
```

The executables and shared libraries use glibc symbols up to GLIBC_2.34 and libstdc++ symbols up to GLIBCXX_3.4.21. Additional CUDA dependencies have their own requirements. Build from source on the destination if these binaries do not match its runtime.

| Path | Contents |
|---|---|
| `include/lm_blaze.h` | C and C++ interface |
| `lib/cpu/liblm_blaze.so` | Portable CPU library without CUDA dependencies |
| `lib/cuda/liblm_blaze.so` | CPU and CUDA library with SM 90, 100, 103, 120, 121 and compute 90 PTX |
| `bin/check-cpu` | Native C++ CPU training smoke test |
| `bin/check-gpu` | Device 0 diagnostic with CPU reference, FP32 and BF16 GPU paths |
| `bin/blaze-plan` | Offline Rust planner |
| `bin/blaze-llama` | Standalone Rust CPU trainer for compatible local decoders |
| `examples/` | Task configs, raw C++ examples, toy browser menus and token ID fixtures |

## CUDA setup

Install a compatible NVIDIA driver and CUDA 13 user-space runtime including cuBLAS. The binaries link against `libcudart.so.13` and `libcublas.so.13`. NVIDIA libraries, model weights and Python dependencies are separate. Run both checks on the target machine.

```sh
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bin/check-gpu
BLAZE_CUDA_FUSION=0 bin/check-gpu
```

The default optimizer groups compatible sites. The second command exercises the per-site fallback. A nonzero exit indicates an unavailable device, library error or failed numerical check. Both host builds were inspected and ran the CPU side of the CUDA library. There was no NVIDIA device for these GPU tests during development.

## Use with the Python bridge

Set `BLAZE_LIB` before importing `lm_blaze`. Use the source archive for `python/train.py`, the bridge and its dependency list. From the extracted binary directory, set one of the following paths.

```sh
export BLAZE_LIB="$PWD/lib/cuda/liblm_blaze.so"
# For CPU only
# export BLAZE_LIB="$PWD/lib/cpu/liblm_blaze.so"
```

Use the Python CLI's matching `--device` option. The binaries and native CLI do not bundle a model. The source README describes the tokenized SmolLM2 example and the host integration contract.
