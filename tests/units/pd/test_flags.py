"""``deploy/rsinfer.py serve``'s ``--disaggregation-*`` flags: without ``--disaggregation-mode`` the others mean
nothing, so giving them alone is an error rather than settings silently unused; the transfer backend
defaults to the Transfer Engine on CUDA and to host streams on the CPU, and an RDMA device means rdma."""

from __future__ import annotations

import argparse
from typing import Any

import pytest

FLAGS = ("disaggregation_mode", "disaggregation_bootstrap_port", "disaggregation_bootstrap_host",
         "disaggregation_transfer_backend", "disaggregation_ib_device", "disaggregation_transfer_port",
         "disaggregation_transfer_host", "disaggregation_timeout")


def flags(**given: Any) -> argparse.Namespace:
    return argparse.Namespace(**{**dict.fromkeys(FLAGS), "device": "cuda", "disable_radix_cache": False, **given})


def test_the_flags_become_the_pd_config_or_a_clear_error() -> None:
    from deploy.rsinfer import pd_config

    assert pd_config(flags()) == {"pd.mode": ""}
    decode = pd_config(flags(disaggregation_mode="decode"))
    assert decode["pd.transfer_backend"] == "mooncake" and decode["pd.transfer_protocol"] == "tcp"
    assert decode["pd.bootstrap_port"] == 8998 and decode["pd.transfer_port"] == 9100 and decode["pd.timeout_s"] == 30.0
    assert pd_config(flags(disaggregation_mode="prefill", device="cpu"))["pd.transfer_backend"] == "stream"
    rdma = pd_config(flags(disaggregation_mode="prefill", disaggregation_ib_device="mlx5_0"))
    assert rdma["pd.transfer_protocol"] == "rdma" and rdma["pd.ib_device"] == "mlx5_0"
    with pytest.raises(SystemExit, match="need --disaggregation-mode"):
        pd_config(flags(disaggregation_transfer_backend="mooncake"))
    with pytest.raises(SystemExit, match="--disable-radix-cache"):
        pd_config(flags(disaggregation_mode="decode", disable_radix_cache=True))
    with pytest.raises(SystemExit, match="--disaggregation-ib-device"):
        pd_config(flags(disaggregation_mode="decode", disaggregation_transfer_backend="stream",
                        disaggregation_ib_device="mlx5_0"))
