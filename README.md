# TensorFlow RTX 5090 Wheel Builder

Build an unofficial TensorFlow `v2.21.0` wheel with native NVIDIA GeForce RTX
5090 support. The default build targets Python 3.12.

The default build targets CUDA compute capability `sm_120` and also embeds
`compute_120` PTX as a compatibility fallback. The final wheel is exported to
`dist/` and is repaired so downstream projects can use the `nvidia-*` CUDA pip
packages without manually setting `LD_LIBRARY_PATH`.

## What This Builds

Default configuration:

- TensorFlow ref: `v2.21.0`
- TensorFlow commit pin: `a481b10260dfdf833a1b16007eead49c1d7febf3`
- Python: Ubuntu CPython `3.12`
- CUDA image: `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`
- Hermetic CUDA/cuDNN: `12.8.1` / `9.8.0`
- CUDA architectures: `sm_120,compute_120`
- Bazel CUDA config: `cuda_nvcc`
- Wheel suffix: `+selfbuild`
- Wheel output: `dist/`

`sm_120` gives native RTX 5090 cubins. `compute_120` embeds PTX so the driver
has a fallback path if needed.

## Requirements

- Linux x86_64 host
- Docker with Buildx
- Python 3 to run `main.py`
- A recent NVIDIA driver for RTX 5090 runtime testing
- Plenty of disk space, memory, and time for a TensorFlow source build

TensorFlow source is cloned and compiled inside Docker. The host Python
environment is only used to run the build driver.

## Quick Start

Review the resolved defaults:

```sh
python3 main.py --show-config
```

Generate the Dockerfile and TensorFlow Bazel config:

```sh
python3 main.py --generate
```

Build the wheel:

```sh
python3 main.py --build
```

Successful default builds write the wheel to:

```text
dist/tensorflow-2.21.0+selfbuild-cp312-cp312-linux_x86_64.whl
```

Build logs are written to `logs/`.

You can also run the interactive menu:

```sh
python3 main.py
```

## Python Versions

The default build uses Ubuntu's packaged Python 3.12. For other Python ABIs,
the interactive menu can switch the Python distribution to one of:

- `ubuntu`: Ubuntu package CPython, recommended for the default Python 3.12
  build
- `deadsnakes`: Deadsnakes PPA CPython, useful for quick experiments
- `source`: CPython built from python.org sources inside Docker

The source-built path currently supports Python `3.10`, `3.11`, and `3.13`.
It avoids relying on Launchpad during unattended build queues, at the cost of
building CPython before TensorFlow. Wheel filenames and virtualenv commands
will use the matching Python ABI tag, such as `cp311` or `cp313`.

## Installing

Install with the CUDA extras so the required NVIDIA CUDA libraries are pulled
in as pip packages. For the default Python 3.12 wheel:

```sh
python3.12 -m venv /tmp/tf-5090
. /tmp/tf-5090/bin/activate
python -m pip install --upgrade pip
python -m pip install 'dist/tensorflow-2.21.0+selfbuild-cp312-cp312-linux_x86_64.whl[and-cuda]'
```

If reinstalling into an environment that already has the same wheel version,
force pip to replace the installed files:

```sh
python -m pip install --force-reinstall \
  'dist/tensorflow-2.21.0+selfbuild-cp312-cp312-linux_x86_64.whl[and-cuda]'
```

## Verifying

Run a small import and GPU check:

```sh
python - <<'PY'
import json
import tensorflow as tf

print(tf.__version__)
print(json.dumps(tf.sysconfig.get_build_info(), indent=2, sort_keys=True))
print(tf.config.list_physical_devices("GPU"))
PY
```

Expected highlights:

- Version: `2.21.0+selfbuild`
- `cuda_compute_capabilities`: `["sm_120", "compute_120"]`
- One or more RTX 5090 GPUs listed

The wheel repair step adds relative ELF RUNPATHs into TensorFlow shared objects.
That lets TensorFlow find CUDA libraries installed by the `nvidia-*` pip
packages under `site-packages/nvidia/*/lib` without requiring
`LD_LIBRARY_PATH`.

## Why `cuda_nvcc`

TensorFlow `v2.21.0` has a `cuda_clang` build path, but its hermetic LLVM 18
toolchain rejects `sm_120`. The default here uses TensorFlow's `cuda_nvcc`
Bazel config so CUDA 12.8 `nvcc` compiles the RTX 5090 kernels.

## Project Layout

- `main.py`: interactive and non-interactive Docker build driver
- `Dockerfile`: generated BuildKit recipe
- `.tf_configure.bazelrc`: generated TensorFlow Bazel config
- `dist/`: wheel output
- `logs/`: Docker build logs
- `.tf5090-build.json`: optional local saved build settings

`dist/`, `logs/`, and `.tf5090-build.json` are ignored by git.

## Publishing Notes

This is an unofficial downstream TensorFlow build, not an official TensorFlow
release. For GitHub releases, keep the wheel filename and release notes clear
about the target:

- TensorFlow `v2.21.0`
- Python ABI, for example `cp312` for the default build
- Linux x86_64
- CUDA 12.8 / cuDNN 9
- RTX 5090 `sm_120`

The local version suffix (`+selfbuild`) is intentional for a downstream wheel.
If you publish multiple variants, use distinct local suffixes such as
`+rtx5090.cuda128.sm120`.

## Notes

- TensorFlow source builds are large. Docker image and BuildKit caches can use
  tens of gigabytes.
- The generated wheel depends on NVIDIA CUDA pip packages when installed with
  `[and-cuda]`; it does not vendor those libraries directly.
- Non-default Python builds should be installed and smoke-tested in a matching
  Python environment.
- Arbitrary TensorFlow tags may require matching changes to Python, CUDA,
  cuDNN, Bazel, or TensorFlow build flags.
