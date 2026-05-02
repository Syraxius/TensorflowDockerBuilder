#!/usr/bin/env python3
"""Interactive Docker builder for TensorFlow wheels with RTX 5090 support."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / ".tf5090-build.json"
DOCKERFILE_PATH = ROOT / "Dockerfile"
BAZELRC_PATH = ROOT / ".tf_configure.bazelrc"
DIST_DIR = ROOT / "dist"
LOGS_DIR = ROOT / "logs"

DEFAULT_TF_COMMIT = "a481b10260dfdf833a1b16007eead49c1d7febf3"

PYTHON_DISTRIBUTIONS = {
    "ubuntu": "Ubuntu package CPython (recommended for Python 3.12)",
    "deadsnakes": "Deadsnakes PPA CPython (experimental for other versions)",
    "source": "Source-built CPython from python.org (reliable for queued builds)",
}

CPYTHON_SOURCE_VERSIONS = {
    "3.10": "3.10.19",
    "3.11": "3.11.15",
    "3.13": "3.13.9",
}


@dataclass
class BuildConfig:
    tensorflow_ref: str = "v2.21.0"
    tensorflow_commit: str = DEFAULT_TF_COMMIT
    python_version: str = "3.12"
    python_distribution: str = "ubuntu"
    cuda_image: str = "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04"
    cuda_version: str = "12.8.1"
    cudnn_version: str = "9.8.0"
    compute_capabilities: str = "sm_120,compute_120"
    cuda_bazel_config: str = "cuda_nvcc"
    repair_cuda_rpaths: bool = True
    bazelisk_version: str = "v1.26.0"
    bazel_jobs: int = os.cpu_count() or 1
    wheel_suffix: str = "+selfbuild"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate and run a Docker build for TensorFlow RTX 5090 wheels."
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="generate Dockerfile and .tf_configure.bazelrc, then exit",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="generate files and start the Docker build without opening the menu",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="print the resolved build configuration, then exit",
    )
    args = parser.parse_args()

    config = load_config()

    if args.show_config:
        print_config(config)
        return 0

    if args.generate:
        generate_files(config)
        return 0

    if args.build:
        generate_files(config)
        return build_wheel(config)

    return interactive_menu(config)


def load_config() -> BuildConfig:
    if not CONFIG_PATH.exists():
        return BuildConfig()

    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read {CONFIG_PATH.name}: {exc}")
        print("Using built-in defaults for this run.")
        return BuildConfig()

    allowed = {field.name for field in fields(BuildConfig)}
    values = {key: value for key, value in raw.items() if key in allowed}
    try:
        if "bazel_jobs" in values:
            values["bazel_jobs"] = int(values["bazel_jobs"])
        config = BuildConfig(**values)
        validate_config(config)
    except (TypeError, ValueError) as exc:
        print(f"Saved config is invalid: {exc}")
        print("Using built-in defaults for this run.")
        return BuildConfig()

    return config


def save_config(config: BuildConfig) -> None:
    CONFIG_PATH.write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def interactive_menu(config: BuildConfig) -> int:
    while True:
        print()
        print("TensorFlow RTX 5090 Docker Builder")
        print("1. Review current configuration")
        print("2. Change build options")
        print("3. Generate Dockerfile and Bazel config")
        print("4. Generate files and start Docker build")
        print("5. Save configuration")
        print("6. Quit")
        choice = prompt("Select an option", "1")

        if choice == "1":
            print_config(config)
        elif choice == "2":
            edit_config(config)
            save_config(config)
        elif choice == "3":
            generate_files(config)
        elif choice == "4":
            generate_files(config)
            return build_wheel(config)
        elif choice == "5":
            validate_config(config)
            save_config(config)
            print(f"Saved {CONFIG_PATH.name}")
        elif choice == "6":
            return 0
        else:
            print("Choose a menu number from 1 to 6.")


def edit_config(config: BuildConfig) -> None:
    while True:
        print_config(config)
        print()
        print("Build options")
        print("1. TensorFlow tag/ref")
        print("2. TensorFlow commit pin")
        print("3. Python version")
        print("4. Python distribution")
        print("5. CUDA Docker image")
        print("6. CUDA and cuDNN versions")
        print("7. GPU compute capabilities")
        print("8. Bazel jobs")
        print("9. Wheel version suffix")
        print("10. Back")
        choice = prompt("Select an option", "10")

        try:
            if choice == "1":
                config.tensorflow_ref = prompt_token(
                    "TensorFlow tag, branch, or ref", config.tensorflow_ref
                )
                if config.tensorflow_ref == "v2.21.0" and not config.tensorflow_commit:
                    config.tensorflow_commit = DEFAULT_TF_COMMIT
            elif choice == "2":
                print("Leave empty to skip the commit verification step.")
                config.tensorflow_commit = prompt_commit(
                    "Expected TensorFlow commit", config.tensorflow_commit
                )
            elif choice == "3":
                config.python_version = prompt_python_version(
                    "Python version", config.python_version
                )
            elif choice == "4":
                config.python_distribution = choose_python_distribution(
                    config.python_distribution
                )
            elif choice == "5":
                config.cuda_image = prompt_token("CUDA Docker image", config.cuda_image)
            elif choice == "6":
                config.cuda_version = prompt_version("CUDA version", config.cuda_version)
                config.cudnn_version = prompt_version(
                    "cuDNN version", config.cudnn_version
                )
            elif choice == "7":
                config.compute_capabilities = prompt_compute_capabilities(
                    "Compute capabilities", config.compute_capabilities
                )
            elif choice == "8":
                config.bazel_jobs = prompt_positive_int("Bazel jobs", config.bazel_jobs)
            elif choice == "9":
                config.wheel_suffix = prompt_optional_token(
                    "Wheel local version suffix", config.wheel_suffix
                )
            elif choice == "10":
                validate_config(config)
                return
            else:
                print("Choose a menu number from 1 to 10.")
                continue

            validate_config(config)
        except ValueError as exc:
            print(f"Invalid value: {exc}")


def print_config(config: BuildConfig) -> None:
    rows = [
        ("TensorFlow ref", config.tensorflow_ref),
        ("TensorFlow commit", config.tensorflow_commit or "(not pinned)"),
        ("Python", f"{config.python_distribution} {config.python_version}"),
        ("CUDA image", config.cuda_image),
        ("CUDA/cuDNN", f"{config.cuda_version} / {config.cudnn_version}"),
        ("Compute capabilities", config.compute_capabilities),
        ("CUDA Bazel config", config.cuda_bazel_config),
        ("Repair CUDA RPATHs", "yes" if config.repair_cuda_rpaths else "no"),
        ("Bazelisk", config.bazelisk_version),
        ("Bazel jobs", str(config.bazel_jobs)),
        ("Wheel suffix", config.wheel_suffix or "(none)"),
        ("Wheel output", str(DIST_DIR.relative_to(ROOT))),
        ("Logs", str(LOGS_DIR.relative_to(ROOT))),
    ]

    print()
    print("Current configuration")
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"  {label:<{width}} : {value}")


def prompt(label: str, default: str) -> str:
    value = input(f"{label} [{default}]: ").strip()
    return value or default


def prompt_token(label: str, current: str) -> str:
    value = prompt(label, current)
    require_no_whitespace(label, value)
    return value


def prompt_optional_token(label: str, current: str) -> str:
    value = input(f"{label} [{current or 'none'}]: ").strip()
    if value.lower() in {"none", "no", "empty"}:
        return ""
    if not value:
        return current
    require_no_whitespace(label, value)
    return value


def prompt_commit(label: str, current: str) -> str:
    value = input(f"{label} [{current or 'none'}]: ").strip()
    if value.lower() in {"none", "no", "empty"}:
        return ""
    if not value:
        return current
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", value):
        raise ValueError("commit pins must be 7 to 40 hexadecimal characters")
    return value


def prompt_version(label: str, current: str) -> str:
    value = prompt(label, current)
    if not re.fullmatch(r"\d+(?:\.\d+){1,3}", value):
        raise ValueError(f"{label} should look like 12.8.1")
    return value


def prompt_python_version(label: str, current: str) -> str:
    value = prompt(label, current)
    if not re.fullmatch(r"\d+\.\d+", value):
        raise ValueError("Python version should look like 3.12")
    return value


def prompt_compute_capabilities(label: str, current: str) -> str:
    value = prompt(label, current)
    validate_compute_capabilities(value)
    return value


def prompt_positive_int(label: str, current: int) -> int:
    value = prompt(label, str(current))
    try:
        number = int(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a whole number") from exc
    if number < 1:
        raise ValueError(f"{label} must be at least 1")
    return number


def choose_python_distribution(current: str) -> str:
    print()
    for index, (key, description) in enumerate(PYTHON_DISTRIBUTIONS.items(), start=1):
        marker = " current" if key == current else ""
        print(f"{index}. {description} [{key}]{marker}")

    selected = prompt("Python distribution", current)
    if selected in PYTHON_DISTRIBUTIONS:
        return selected

    keys = list(PYTHON_DISTRIBUTIONS)
    try:
        index = int(selected) - 1
    except ValueError as exc:
        raise ValueError("choose a distribution key or menu number") from exc

    if index < 0 or index >= len(keys):
        raise ValueError("choose a valid distribution menu number")
    return keys[index]


def validate_config(config: BuildConfig) -> None:
    for label, value in [
        ("TensorFlow ref", config.tensorflow_ref),
        ("Python version", config.python_version),
        ("Python distribution", config.python_distribution),
        ("CUDA Docker image", config.cuda_image),
        ("CUDA version", config.cuda_version),
        ("cuDNN version", config.cudnn_version),
        ("CUDA Bazel config", config.cuda_bazel_config),
        ("Bazelisk version", config.bazelisk_version),
    ]:
        require_no_whitespace(label, value)

    if config.tensorflow_commit and not re.fullmatch(
        r"[0-9a-fA-F]{7,40}", config.tensorflow_commit
    ):
        raise ValueError("TensorFlow commit must be blank or a hexadecimal commit")

    if config.python_distribution not in PYTHON_DISTRIBUTIONS:
        raise ValueError(
            "Python distribution must be one of "
            + ", ".join(PYTHON_DISTRIBUTIONS)
        )

    if (
        config.python_distribution == "source"
        and config.python_version not in CPYTHON_SOURCE_VERSIONS
    ):
        raise ValueError(
            "source Python distribution requires one of "
            + ", ".join(sorted(CPYTHON_SOURCE_VERSIONS))
        )

    if not re.fullmatch(r"\d+\.\d+", config.python_version):
        raise ValueError("Python version should look like 3.12")

    for label, value in [
        ("CUDA version", config.cuda_version),
        ("cuDNN version", config.cudnn_version),
    ]:
        if not re.fullmatch(r"\d+(?:\.\d+){1,3}", value):
            raise ValueError(f"{label} should look like 12.8.1")

    validate_compute_capabilities(config.compute_capabilities)

    if config.bazel_jobs < 1:
        raise ValueError("Bazel jobs must be at least 1")

    if config.wheel_suffix:
        require_no_whitespace("Wheel suffix", config.wheel_suffix)


def require_no_whitespace(label: str, value: str) -> None:
    if not value:
        raise ValueError(f"{label} cannot be empty")
    if any(character.isspace() for character in value):
        raise ValueError(f"{label} cannot contain whitespace")


def validate_compute_capabilities(value: str) -> None:
    if not re.fullmatch(
        r"(?:sm|compute)_\d{2,3}a?(?:,(?:sm|compute)_\d{2,3}a?)*",
        value,
    ):
        raise ValueError("compute capabilities should look like sm_120,compute_120")


def generate_files(config: BuildConfig) -> None:
    validate_config(config)
    DIST_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    DOCKERFILE_PATH.write_text(render_dockerfile(config), encoding="utf-8")
    BAZELRC_PATH.write_text(render_bazelrc(config), encoding="utf-8")
    save_config(config)
    print(f"Wrote {DOCKERFILE_PATH.name}")
    print(f"Wrote {BAZELRC_PATH.name}")
    print(f"Build output will be exported to {DIST_DIR.relative_to(ROOT)}/")
    print(f"Build logs will be written to {LOGS_DIR.relative_to(ROOT)}/")


def render_dockerfile(config: BuildConfig) -> str:
    return f"""# syntax=docker/dockerfile:1.7
# Generated by main.py. Regenerate it after changing build options.
FROM {config.cuda_image} AS builder

ARG TF_REF={config.tensorflow_ref}
ARG TF_COMMIT={config.tensorflow_commit}
ARG TF_PYTHON_VERSION={config.python_version}
ARG TF_WHEEL_SUFFIX={config.wheel_suffix}
ARG BAZELISK_VERSION={config.bazelisk_version}
ARG BAZEL_JOBS={config.bazel_jobs}

ENV DEBIAN_FRONTEND=noninteractive \\
    PIP_DISABLE_PIP_VERSION_CHECK=1 \\
    PYTHONUNBUFFERED=1

RUN mkdir /workspace
WORKDIR /workspace

{render_python_install(config)}

# Install LLVM/Clang 20.
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt-lists \\
    --mount=target=/var/cache/apt,type=cache,id=apt-cache \\
    wget -O llvm.sh https://apt.llvm.org/llvm.sh && \\
    chmod +x llvm.sh && \\
    ./llvm.sh 20 all && \\
    update-alternatives --install /usr/bin/clang clang /usr/bin/clang-20 100 && \\
    update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-20 100 && \\
    rm llvm.sh

# Clone the requested TensorFlow ref. Commit verification is skipped when
# TF_COMMIT is empty.
RUN git clone --depth 1 --branch "${{TF_REF}}" https://github.com/tensorflow/tensorflow.git tensorflow && \\
    cd tensorflow && \\
    if [ -n "${{TF_COMMIT}}" ]; then \\
      test "$(git rev-parse HEAD)" = "${{TF_COMMIT}}"; \\
    fi
WORKDIR /workspace/tensorflow

# Install Bazelisk as the bazel entry point.
RUN wget "https://github.com/bazelbuild/bazelisk/releases/download/${{BAZELISK_VERSION}}/bazelisk-linux-amd64" -O /usr/bin/bazel && \\
    chmod +x /usr/bin/bazel && \\
    bazel version

COPY .tf_configure.bazelrc .

RUN --mount=type=cache,target=/root/.cache/bazel,id=bazel-cache \\
    --mount=target=/root/.cache/pip,type=cache,id=pip-global-cache \\
    bazel build //tensorflow/tools/pip_package:wheel \\
      --repo_env=USE_PYWRAP_RULES=1 \\
      --repo_env=WHEEL_NAME=tensorflow \\
      --repo_env=TF_PYTHON_VERSION="${{TF_PYTHON_VERSION}}" \\
      --repo_env=HERMETIC_PYTHON_VERSION="${{TF_PYTHON_VERSION}}" \\
      --repo_env=ML_WHEEL_TYPE=release \\
      --repo_env=ML_WHEEL_VERSION_SUFFIX="${{TF_WHEEL_SUFFIX}}" \\
      --config={config.cuda_bazel_config} \\
      --config=cuda_wheel \\
      --config=opt \\
      -c opt \\
      --repo_env=HERMETIC_CUDA_VERSION="{config.cuda_version}" \\
      --repo_env=HERMETIC_CUDNN_VERSION="{config.cudnn_version}" \\
      --repo_env=HERMETIC_CUDA_COMPUTE_CAPABILITIES="{config.compute_capabilities}" \\
      --jobs="${{BAZEL_JOBS}}" \\
      '--local_ram_resources=HOST_RAM*.80' \\
      --verbose_failures && \\
    mkdir -p /workspace/wheelhouse && \\
    cp bazel-bin/tensorflow/tools/pip_package/wheel_house/*.whl /workspace/wheelhouse/

{render_wheel_repair_step(config)}

FROM scratch AS wheel-export
COPY --from=builder /workspace/wheelhouse/ /
"""


def render_wheel_repair_step(config: BuildConfig) -> str:
    if not config.repair_cuda_rpaths:
        return ""

    return r"""# Add relative RUNPATHs so TensorFlow can find CUDA libraries from
# the nvidia-* pip packages without requiring LD_LIBRARY_PATH.
RUN python3 - <<'PY'
import base64
import csv
import hashlib
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

wheelhouse = Path("/workspace/wheelhouse")
nvidia_lib_dirs = [
    Path("nvidia/cublas/lib"),
    Path("nvidia/cuda_cupti/lib"),
    Path("nvidia/cuda_nvrtc/lib"),
    Path("nvidia/cuda_runtime/lib"),
    Path("nvidia/cudnn/lib"),
    Path("nvidia/cufft/lib"),
    Path("nvidia/curand/lib"),
    Path("nvidia/cusolver/lib"),
    Path("nvidia/cusparse/lib"),
    Path("nvidia/nccl/lib"),
    Path("nvidia/nvjitlink/lib"),
]


def wheel_hash(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def refresh_record(root: Path) -> None:
    record = next(root.glob("*.dist-info/RECORD"))
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if path == record:
            rows.append([rel, "", ""])
        else:
            rows.append([rel, wheel_hash(path), str(path.stat().st_size)])
    with record.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)


def patch_rpaths(root: Path) -> None:
    tf_root = root / "tensorflow"
    so_files = sorted(tf_root.rglob("*.so")) + sorted(tf_root.rglob("*.so.*"))
    for so_file in so_files:
        entries = [
            "$ORIGIN",
            "$ORIGIN/..",
            "$ORIGIN/" + os.path.relpath(tf_root, so_file.parent),
        ]
        for lib_dir in nvidia_lib_dirs:
            entries.append("$ORIGIN/" + os.path.relpath(root / lib_dir, so_file.parent))
        entries = list(dict.fromkeys(entries))
        subprocess.run(
            ["patchelf", "--set-rpath", ":".join(entries), str(so_file)],
            check=True,
        )


def repack(root: Path, wheel: Path) -> None:
    with zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(root).as_posix()
            info = zipfile.ZipInfo.from_file(path, arcname=rel)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())


for wheel in wheelhouse.glob("*.whl"):
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir) / "wheel"
        root.mkdir()
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(root)
        patch_rpaths(root)
        refresh_record(root)
        repaired = wheel.with_suffix(".repaired.whl")
        repack(root, repaired)
        shutil.move(repaired, wheel)
        print(f"Repaired CUDA RUNPATHs in {wheel.name}")
PY
"""


def render_python_install(config: BuildConfig) -> str:
    base_packages = """# Install build dependencies.
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt-lists \\
    --mount=target=/var/cache/apt,type=cache,id=apt-cache \\
    rm -f /etc/apt/apt.conf.d/docker-clean && \\
    apt update && \\
    apt install -y --no-install-recommends \\
      build-essential \\
      ca-certificates \\
      curl \\
      git \\
      gnupg \\
      libbz2-dev \\
      libffi-dev \\
      liblzma-dev \\
      libreadline-dev \\
      libsqlite3-dev \\
      libssl-dev \\
      lsb-release \\
      make \\
      patchelf \\
      pkg-config \\
      python3 \\
      python3-dev \\
      python3-pip \\
      python3-venv \\
      software-properties-common \\
      unzip \\
      wget \\
      xxd \\
      zip \\
      zlib1g-dev"""

    if config.python_distribution == "ubuntu":
        return base_packages

    if config.python_distribution == "source":
        source_version = CPYTHON_SOURCE_VERSIONS[config.python_version]
        return (
            base_packages
            + f"""

# Build the selected CPython from source. This avoids relying on Launchpad's
# add-apt-repository API during unattended multi-wheel queues.
RUN --mount=target=/root/.cache/python-src,type=cache,id=python-src-cache \\
    curl -fsSLO "https://www.python.org/ftp/python/{source_version}/Python-{source_version}.tgz" && \\
    tar -xzf "Python-{source_version}.tgz" && \\
    cd "Python-{source_version}" && \\
    ./configure \\
      --prefix=/opt/python/{config.python_version} \\
      --enable-shared \\
      --with-ensurepip=install && \\
    make -j"$(nproc)" && \\
    make install && \\
    echo "/opt/python/{config.python_version}/lib" > /etc/ld.so.conf.d/python-{config.python_version}.conf && \\
    ldconfig && \\
    /opt/python/{config.python_version}/bin/python{config.python_version} -m pip install --upgrade pip setuptools wheel && \\
    cd /workspace && \\
    rm -rf "Python-{source_version}" Python-{source_version}.tgz"""
        )

    return (
        base_packages
        + f"""

# Install the selected CPython from deadsnakes.
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt-lists \\
    --mount=target=/var/cache/apt,type=cache,id=apt-cache \\
    add-apt-repository -y ppa:deadsnakes/ppa && \\
    apt update && \\
    apt install -y --no-install-recommends \\
      python{config.python_version} \\
      python{config.python_version}-dev \\
      python{config.python_version}-venv"""
    )


def render_bazelrc(config: BuildConfig) -> str:
    python_bin, python_lib = python_paths(config)
    return f"""# Generated by main.py. Regenerate it after changing build options.
build --action_env=PYTHON_BIN_PATH="{python_bin}"
build --action_env=PYTHON_LIB_PATH="{python_lib}"
build --python_path="{python_bin}"

build --repo_env=TF_PYTHON_VERSION="{config.python_version}"
build --repo_env=HERMETIC_PYTHON_VERSION="{config.python_version}"
build --repo_env=WHEEL_NAME="tensorflow"
build --repo_env=ML_WHEEL_TYPE="release"
build --repo_env=ML_WHEEL_VERSION_SUFFIX="{config.wheel_suffix}"

build --repo_env=HERMETIC_CUDA_VERSION="{config.cuda_version}"
build --repo_env=HERMETIC_CUDNN_VERSION="{config.cudnn_version}"
build --repo_env=HERMETIC_CUDA_COMPUTE_CAPABILITIES="{config.compute_capabilities}"
build --action_env=LD_LIBRARY_PATH="/usr/local/cuda/lib64"
build --action_env=CLANG_CUDA_COMPILER_PATH="/usr/lib/llvm-20/bin/clang"
build:opt --copt=-Wno-sign-compare
build:opt --host_copt=-Wno-sign-compare
test --test_size_filters=small,medium
test --test_env=LD_LIBRARY_PATH
test:v1 --test_tag_filters=-benchmark-test,-no_oss,-oss_excluded,-no_gpu,-oss_serial
test:v1 --build_tag_filters=-benchmark-test,-no_oss,-oss_excluded,-no_gpu
test:v2 --test_tag_filters=-benchmark-test,-no_oss,-oss_excluded,-no_gpu,-oss_serial,-v1only
test:v2 --build_tag_filters=-benchmark-test,-no_oss,-oss_excluded,-no_gpu,-v1only
"""


def python_paths(config: BuildConfig) -> tuple[str, str]:
    if config.python_distribution == "source":
        return (
            f"/opt/python/{config.python_version}/bin/python{config.python_version}",
            f"/opt/python/{config.python_version}/lib/python{config.python_version}/site-packages",
        )

    if config.python_distribution == "deadsnakes":
        return (
            f"/usr/bin/python{config.python_version}",
            f"/usr/lib/python{config.python_version}/dist-packages",
        )

    return "/usr/bin/python3", "/usr/lib/python3/dist-packages"


def build_wheel(config: BuildConfig) -> int:
    docker = shutil.which("docker")
    if not docker:
        print("Docker was not found on PATH.")
        print("Install Docker with buildx support, then run this script again.")
        return 127

    DIST_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    safe_ref = safe_filename(config.tensorflow_ref)
    log_path = LOGS_DIR / f"tf-{safe_ref}-py{config.python_version}-{timestamp}.log"

    command = [
        docker,
        "buildx",
        "build",
        "--progress=plain",
        "--target",
        "wheel-export",
        "--output",
        f"type=local,dest={DIST_DIR}",
        "-f",
        str(DOCKERFILE_PATH),
        str(ROOT),
    ]

    env = os.environ.copy()
    env["DOCKER_BUILDKIT"] = "1"

    print()
    print("Starting Docker build")
    print(f"Command: {shlex.join(command)}")
    print(f"Log: {log_path.relative_to(ROOT)}")

    with log_path.open("w", encoding="utf-8") as log:
        log.write("Command: " + shlex.join(command) + "\n")
        log.write("Configuration:\n")
        log.write(json.dumps(asdict(config), indent=2, sort_keys=True) + "\n\n")
        log.flush()

        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        return_code = process.wait()

    if return_code == 0:
        wheels = sorted(DIST_DIR.glob("*.whl"), key=lambda path: path.stat().st_mtime)
        print()
        if wheels:
            print("Build finished successfully.")
            print("Wheel output:")
            for wheel in wheels:
                print(f"  {wheel.relative_to(ROOT)}")
        else:
            print("Build finished, but no .whl files were found in dist/.")
    else:
        print()
        print(f"Build failed with exit code {return_code}.")
        print(f"See {log_path.relative_to(ROOT)} for the full log.")

    return return_code


def safe_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return safe or "build"


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        print("Interrupted.")
        raise SystemExit(130)
