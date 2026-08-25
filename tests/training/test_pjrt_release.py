# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The promoted PJRT pin must stay consistent with the ABI rules that make it installable."""

import dataclasses

import pytest
from marin.external_dependencies import XLA_PJRT_RELEASE, XlaPjrtRelease, XlaPjrtWheel
from marin.training.pjrt_release import (
    pjrt_release_setup_scripts,
    pjrt_wheel_for_architecture,
    sibling_requirements,
)


def test_wheel_version_carries_the_fork_commit_as_a_local_segment():
    """PEP 440 ignores a local segment when the specifier has none.

    That is the whole reason a patched wheel can satisfy the stock plugin's exact
    ``jax-cuda13-pjrt==<jax_version>`` pin. Drop the coupling and the wheel stops installing.
    """
    assert XLA_PJRT_RELEASE.version.startswith(f"{XLA_PJRT_RELEASE.jax_version}+")
    assert XLA_PJRT_RELEASE.version == f"{XLA_PJRT_RELEASE.jax_version}+marin.{XLA_PJRT_RELEASE.source_commit[:12]}"


def test_siblings_track_the_generation_the_wheel_was_built_from():
    """A sibling pinned to a different generation is an ABI mismatch, not a version preference."""
    for requirement in sibling_requirements(XLA_PJRT_RELEASE):
        assert XLA_PJRT_RELEASE.jax_version in requirement
        assert requirement.startswith(("jax @", "jaxlib @", "jax-cuda13-plugin[with-cuda] @", "jax-cuda13-pjrt @"))


def test_promoted_wheels_are_assets_of_their_own_release():
    for wheel in XLA_PJRT_RELEASE.wheels:
        assert wheel.url.startswith(
            f"https://github.com/marin-community/xla/releases/download/{XLA_PJRT_RELEASE.release_tag}/"
        )
        assert wheel.url.endswith(f"_{wheel.architecture}.whl")


def test_unknown_architecture_is_rejected_rather_than_silently_substituted():
    with pytest.raises(ValueError, match="No promoted Marin PJRT wheel"):
        pjrt_wheel_for_architecture(XLA_PJRT_RELEASE, "riscv64")


def test_setup_scripts_verify_the_digest_and_end_with_the_overlay():
    """The overlay must check the wheel it downloaded and must run after the toolchain staging."""
    scripts = pjrt_release_setup_scripts(extras=["gpu"], architecture="aarch64")
    wheel = pjrt_wheel_for_architecture(XLA_PJRT_RELEASE, "aarch64")
    overlay = scripts[-1]
    assert wheel.sha256 in overlay
    assert "sha256sum --check --strict" in overlay
    assert "--no-deps" in overlay
    assert XLA_PJRT_RELEASE.version in overlay


def test_siblings_install_with_dependencies_so_the_lsa_path_engages():
    """Installing the siblings --no-deps leaves the baseline nvidia-* runtime in place.

    With those, ``LsaSize()`` comes back empty and the ragged all-to-all thunk falls back with
    INVALID_ARGUMENT, so the device kernel never engages and the wheel's delta is inert.
    """
    overlay = pjrt_release_setup_scripts(extras=["gpu"], architecture="aarch64")[-1]
    sibling_install, _, pjrt_install = overlay.partition("overlaying promoted PJRT")
    assert "--no-deps" not in sibling_install
    assert "--no-deps" in pjrt_install


def test_architecture_without_a_promoted_wheel_fails_the_launch():
    """An x86_64 worker must fail loudly rather than fall through to a stock runtime."""
    aarch64_only = dataclasses.replace(
        XLA_PJRT_RELEASE,
        wheels=(XlaPjrtWheel(architecture="aarch64", sm_targets=("10.0",), url="https://x/y_aarch64.whl", sha256="0"),),
    )
    assert isinstance(aarch64_only, XlaPjrtRelease)
    with pytest.raises(ValueError):
        pjrt_wheel_for_architecture(aarch64_only, "x86_64")
