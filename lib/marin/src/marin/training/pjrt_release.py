# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install Marin's promoted patched PJRT runtime on GPU training tasks.

Marin's XLA fork carries a ragged all-to-all device-kernel delta that only the GPU PJRT plugin
embeds, so a promoted release replaces ``jax-cuda13-pjrt`` alone. Its siblings (``jax``, ``jaxlib``,
``jax-cuda13-plugin``) come stock from the jax nightly index at the same generation.

The workspace ``gpu`` extra stays on a stable jax; this overlay is opt-in for the expert-parallel
runs that need the device kernel, so the blast radius is those jobs rather than every GPU consumer.
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass

from iris.cluster.setup_scripts import cuda_toolchain_setup_script, default_setup_script, wants_gpu_extra

from marin.external_dependencies import XLA_PJRT_RELEASE, XlaPjrtRelease, XlaPjrtWheel

PJRT_WHEEL_TAG = "cp312-cp312-manylinux_2_27_aarch64"
PJRT_PURE_TAG = "py3-none-manylinux_2_27_aarch64"


@dataclass(frozen=True)
class PjrtRuntimeProvenance:
    """Expected runtime identity verified on the task after install."""

    release_tag: str
    source_commit: str
    upstream_base: str
    jax_version: str
    version: str
    wheel_sha256: str
    wheel_url: str


def pjrt_wheel_for_architecture(release: XlaPjrtRelease, architecture: str) -> XlaPjrtWheel:
    """Return the promoted wheel for a worker architecture."""
    for wheel in release.wheels:
        if wheel.architecture == architecture:
            return wheel
    raise ValueError(f"No promoted Marin PJRT wheel for architecture {architecture}")


def pjrt_runtime_provenance(release: XlaPjrtRelease, wheel: XlaPjrtWheel) -> PjrtRuntimeProvenance:
    """Return the expected runtime identity for a promoted release wheel."""
    return PjrtRuntimeProvenance(
        release_tag=release.release_tag,
        source_commit=release.source_commit,
        upstream_base=release.upstream_base,
        jax_version=release.jax_version,
        version=release.version,
        wheel_sha256=wheel.sha256,
        wheel_url=wheel.url,
    )


def sibling_requirements(release: XlaPjrtRelease) -> tuple[str, ...]:
    """Return the stock nightly siblings the promoted wheel shares an ABI with."""
    index = release.nightly_index
    version = release.jax_version
    return (
        f"jax @ {index}/jax/jax-{version}-py3-none-any.whl",
        f"jaxlib @ {index}/jaxlib/jaxlib-{version}-{PJRT_WHEEL_TAG}.whl",
        f"jax-cuda13-plugin[with-cuda] @ {index}/jax-cuda13-plugin/jax_cuda13_plugin-{version}-{PJRT_WHEEL_TAG}.whl",
        f"jax-cuda13-pjrt @ {index}/jax-cuda13-pjrt/jax_cuda13_pjrt-{version}-{PJRT_PURE_TAG}.whl",
    )


def _install_script(release: XlaPjrtRelease, wheel: XlaPjrtWheel) -> str:
    """Render the task-side install of the stock siblings plus the promoted PJRT overlay.

    The siblings install with full dependency resolution. Installing them ``--no-deps`` leaves the
    venv's baseline ``nvidia-*`` runtime in place, and with those the ragged all-to-all LSA path
    never engages: ``LsaSize()`` comes back empty and the thunk falls back with ``INVALID_ARGUMENT``.
    """
    siblings = " ".join(f'"{requirement}"' for requirement in sibling_requirements(release))
    return f"""set -e
: "${{IRIS_WORKDIR:?}}"
: "${{IRIS_VENV:?}}"
wheel_dir="$IRIS_WORKDIR/.marin-pjrt"
rm -rf "$wheel_dir"
mkdir -p "$wheel_dir"

echo 'installing the stock sibling generation ({release.jax_version})'
uv pip install --python "$IRIS_VENV/bin/python" --reinstall {siblings}

echo 'overlaying promoted PJRT {release.release_tag}'
curl --fail --location --silent --show-error \\
  --output "$wheel_dir/pjrt.whl" "{wheel.url}"
echo "{wheel.sha256}  $wheel_dir/pjrt.whl" | sha256sum --check --strict
uv pip install --python "$IRIS_VENV/bin/python" --no-deps --reinstall "$wheel_dir/pjrt.whl"

"$IRIS_VENV/bin/python" - <<'PY'
from importlib.metadata import version

expected = "{release.version}"
installed = version("jax-cuda13-pjrt")
if installed != expected:
    raise SystemExit(f"expected jax-cuda13-pjrt {{expected}}, found {{installed}}")
for package in ("jax", "jaxlib", "jax-cuda13-plugin", "nvidia-nccl-cu13", "nvidia-nvshmem-cu13"):
    print(package, version(package))
print("pjrt", installed)
PY
"""


def pjrt_release_setup_scripts(
    *,
    extras: Sequence[str],
    architecture: str,
    release: XlaPjrtRelease = XLA_PJRT_RELEASE,
) -> tuple[str, ...]:
    """Return the full setup script list ending in the promoted PJRT install.

    ``architecture`` is the *worker's* machine type, which the launcher cannot infer from itself:
    an x86_64 launch host routinely drives aarch64 GB200 workers.

    Passing ``setup_scripts`` replaces iris's default setup rather than adding to it, so the default
    uv sync and the CUDA toolchain staging are rebuilt here in the order ``EnvironmentSpec.to_proto``
    would have used. Getting this wrong leaves no venv at all and every rank dies on a missing
    ``$IRIS_VENV/bin/python``. The wheel install goes last, after the toolchain staging, matching
    the ordering these wheels are validated under.
    """
    extras = list(extras)
    scripts = [
        default_setup_script(
            extras=extras,
            python_version=f"{sys.version_info.major}.{sys.version_info.minor}",
        )
    ]
    if wants_gpu_extra(extras):
        scripts.append(cuda_toolchain_setup_script())
    scripts.append(_install_script(release, pjrt_wheel_for_architecture(release, architecture)))
    return tuple(scripts)
