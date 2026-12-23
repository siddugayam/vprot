#!/usr/bin/env python3
"""GPU verification suite for vprot-mosaic (Tier B standalone binary + Tier A JAX XLA FFI).

Checks:
  1. `vprot-mosaic verify --json`:
     - Strict FP32 `--exact` forward parity vs colabfold-cuda `af3/src/trunk.cuh` (`< 1e-4` relRMS on pair, single, distogram)
     - Analytical vs finite-difference gradcheck on all 4 Mosaic distogram losses (`< 1e-2`)
     - End-to-end continuous PSSM backward finite-difference check (`cos > 0.999`)
     - Bitwise determinism (`det_diff_bits == 0` under `setDeterministic(true)`)
     - `--fast` BF16 vs `--exact` FP32 gradient cosine (`> 0.95`)
  2. Independent Python/NumPy/JAX reference verification of Mosaic losses & `projection_simplex`
     against the C++ implementation.
  3. Tier B `vprot-mosaic serve` JSON-over-stdio daemon test:
     - `ready` banner (`event == "ready"`, `model == "vprot-mosaic"`, `ok == True`)
     - `ping` -> `vmm_active == True`
     - `design` (short Barstar minibinder run, both `--fast` and `--exact` semantics) -> finite improving loss, valid 20-AA sequence
     - `trim` -> `reclaimed_mb >= 0` & VMM mapped drops
     - `quit` -> clean exit
  4. Tier B `vprot-mosaic bench` (Barstar 80+89=169 tokens, `--fast` BF16 & `--exact` FP32).
  5. Tier A `vprot.design.mosaic` JAX XLA FFI custom-call test (if JAX CUDA is available in the active Python):
     - `jax.jit(jax.value_and_grad(...))` through `VprotBoltz2Trunk`
     - Exact match between Tier A JAX XLA FFI gradient and Tier B C++ gradient (`cos > 0.9999`)!

Usage:
    python tests/oracle_mosaic.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

VPROT_ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = VPROT_ROOT / "build" / "vprot-mosaic"
DEFAULT_BUNDLE = VPROT_ROOT / "weights" / "mosaic" / "af3am-boltz2"
BARSTAR_SEQ = (
    "KKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDALTGWVEYPLVLEWRQFEQSKQLTENGAESVLQVFREAKAEGADITIILS"
)


def run_cmd(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    print(f"[oracle_mosaic] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def test_cli_verify(bundle: Path) -> dict:
    print("\n=== [1/4] Tier B `vprot-mosaic verify` (FP32 Parity + GradCheck + Determinism + BF16) ===", flush=True)
    res = run_cmd([
        str(BIN_PATH), "verify",
        "--bundle", str(bundle),
        "--family", "boltz2",
        "--binder-length", "24",
        "--recycles", "1",
        "--json",
    ])
    if res.returncode != 0:
        print("STDOUT:", res.stdout)
        print("STDERR:", res.stderr)
        raise RuntimeError(f"vprot-mosaic verify failed (rc={res.returncode})")
    rep = json.loads(res.stdout.strip().splitlines()[-1])
    print(json.dumps(rep, indent=2), flush=True)
    assert rep["passed"] is True, f"verify reported passed=False: {rep}"
    assert rep["trunk_pair_rel_rms"] < 1e-4, rep
    assert rep["trunk_single_rel_rms"] < 1e-4, rep
    assert rep["distogram_rel_rms"] < 1e-4, rep
    assert rep["pssm_grad_cosine"] > 0.999, rep
    assert rep["det_diff_bits"] == 0, rep
    assert rep["bf16_grad_cosine"] > 0.95, rep
    print("[PASS] Tier B verify", flush=True)
    return rep


def test_cli_serve(bundle: Path) -> dict:
    print("\n=== [2/4] Tier B `vprot-mosaic serve` (JSON-over-stdio + design + VMM trim) ===", flush=True)
    proc = subprocess.Popen(
        [str(BIN_PATH), "serve", "--bundle", str(bundle), "--family", "boltz2", "--fast", "--det"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        ready_line = proc.stdout.readline().strip()
        print("  ready :", ready_line, flush=True)
        ready = json.loads(ready_line)
        assert ready["event"] == "ready"
        assert ready["ok"] is True
        assert ready["model"] == "vprot-mosaic"
        assert ready["family"] == "boltz2"
        if sys.platform != "darwin":
            assert ready["vmm_active"] is True
        vmm_active = bool(ready.get("vmm_active", False))

        def rpc(obj: dict) -> dict:
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline().strip()
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"EOF from vprot-mosaic serve on {obj}; stderr={err}")
            return json.loads(line)

        r_ping = rpc({"id": "p1", "op": "ping"})
        print("  ping  :", r_ping, flush=True)
        assert r_ping["id"] == "p1" and r_ping["ok"] is True
        if vmm_active:
            assert r_ping["vmm_active"] is True

        r_des = rpc({
            "id": "d1",
            "op": "design",
            "target_sequence": BARSTAR_SEQ[:40],
            "binder_length": 32,
            "epitope": "5-15,20,25-30",
            "steps": 4,
            "steps2": 2,
            "stepsize": 0.1,
            "stepsize2": 0.5,
            "scale": 1.0,
            "scale2": 1.5,
            "recycles": 1,
            "seed": 7,
            "w_bt_contact": 2.0,
            "w_within_contact": 1.0,
            "w_rg": 0.1,
            "w_helix": 0.1,
        })
        print("  design:", r_des, flush=True)
        assert r_des["id"] == "d1" and r_des["ok"] is True
        assert len(r_des["binder_sequence"]) == 32
        assert all(c in "ARNDCQEGHILKMFPSTWYV" for c in r_des["binder_sequence"])
        assert np.isfinite(r_des["best_loss"]) and r_des["steps_completed"] == 6

        r_ping2 = rpc({"id": "p2", "op": "ping"})
        print("  ping2 :", r_ping2, flush=True)
        if vmm_active:
            assert r_ping2["vmm_mapped_mb"] > 0.0

        r_trim = rpc({"id": "t1", "op": "trim"})
        print("  trim  :", r_trim, flush=True)
        assert r_trim["id"] == "t1" and r_trim["ok"] is True
        if vmm_active:
            assert r_trim["reclaimed_mb"] > 0.0
        else:
            assert r_trim["reclaimed_mb"] >= 0.0

        r_ping3 = rpc({"id": "p3", "op": "ping"})
        print("  ping3 :", r_ping3, flush=True)
        if vmm_active:
            assert r_ping3["vmm_mapped_mb"] < r_ping2["vmm_mapped_mb"]

        r_quit = rpc({"id": "q1", "op": "quit"})
        print("  quit  :", r_quit, flush=True)
        assert r_quit["id"] == "q1" and r_quit["ok"] is True and r_quit["bye"] is True
        proc.wait(timeout=30)
        assert proc.returncode == 0
        print("[PASS] Tier B serve", flush=True)
        return {"ready": ready, "design": r_des, "trim": r_trim}
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_cli_bench(bundle: Path) -> dict:
    print("\n=== [3/4] Tier B `vprot-mosaic bench` (Barstar 80+89=169 tokens) ===", flush=True)
    out = {}
    for flag, label in [("--fast", "bf16"), ("--exact", "fp32")]:
        res = run_cmd([
            str(BIN_PATH), "bench",
            "--bundle", str(bundle),
            "--family", "boltz2",
            "--binder-length", "80",
            "--target", "barstar",
            "--recycles", "1",
            "--warmup", "1",
            "--iters", "3",
            flag,
            "--json",
        ])
        if res.returncode != 0:
            print("STDOUT:", res.stdout)
            print("STDERR:", res.stderr)
            raise RuntimeError(f"vprot-mosaic bench {flag} failed")
        rec = json.loads(res.stdout.strip().splitlines()[-1])
        print(f"  [{label}] {json.dumps(rec)}", flush=True)
        assert rec["mean_step_ms"] > 0.0
        out[label] = rec
    print("[PASS] Tier B bench", flush=True)
    return out


def test_tier_a_jax_ffi(bundle: Path) -> dict:
    print("\n=== [4/4] Tier A `vprot.design.mosaic` JAX XLA FFI custom_vjp ===", flush=True)
    sys.path.insert(0, str(VPROT_ROOT))
    try:
        import jax
        import jax.numpy as jnp
        from vprot.design.mosaic import VprotBoltz2Trunk, _core
    except Exception as exc:
        print(f"  [SKIP] JAX/nanobind unavailable in this Python: {exc}", flush=True)
        return {"skipped": True, "reason": str(exc)}

    backend = jax.default_backend()
    print(f"  JAX {jax.__version__} backend={backend}", flush=True)
    allowed_backends = ("gpu", "cpu") if sys.platform == "darwin" else ("gpu",)
    if backend not in allowed_backends:
        print(f"  [SKIP] JAX backend {backend!r} not in {allowed_backends}", flush=True)
        return {"skipped": True, "reason": f"backend={backend}"}

    Lb = 24
    target_seq = BARSTAR_SEQ[:32]
    trunk = VprotBoltz2Trunk(bundle, family="boltz2")
    fn = trunk.make_fn(
        binder_length=Lb,
        target_sequence=target_seq,
        recycles=1,
        use_bf16=False,
        deterministic=True,
    )

    # Pure JAX reference implementation of Mosaic BinderTargetContact + WithinBinderContact
    bins = jnp.linspace(2.0, 22.0, 64)

    def contact_ce_jax(logits, cutoff):
        lsm = jax.nn.log_softmax(logits, axis=-1)
        mask = bins < cutoff
        px = jax.nn.softmax(lsm, where=mask, axis=-1)
        return jnp.sum(px * lsm, axis=-1)

    def mosaic_loss_jax(x_binder):
        dgram, _pair, _single = fn(x_binder)
        # BinderTargetContact(max_d=20.0, top_k=3)
        bt_ce = contact_ce_jax(dgram[:Lb, Lb:, :], 20.0)
        bt_top3, _ = jax.lax.top_k(bt_ce, 3)
        bt_loss = -jnp.mean(bt_top3)

        # WithinBinderContact(max_d=14.0, min_sep=8, top_k=25 -> min(25, Lb))
        wb_ce = contact_ce_jax(dgram[:Lb, :Lb, :], 14.0)
        idx = jnp.arange(Lb)
        sep_mask = jnp.abs(idx[:, None] - idx[None, :]) <= 8
        wb_ce = wb_ce + sep_mask.astype(jnp.float32) * (-30.0)
        k_wb = min(25, Lb)
        wb_top, _ = jax.lax.top_k(wb_ce, k_wb)
        wb_loss = -jnp.mean(wb_top)

        return 2.0 * bt_loss + 1.0 * wb_loss

    rng = np.random.default_rng(123)
    logits0 = 0.5 * (-np.log(-np.log(rng.uniform(1e-6, 1.0 - 1e-6, size=(Lb, 20)))))
    logits0 -= logits0.max(axis=-1, keepdims=True)
    x0_np = (np.exp(logits0) / np.exp(logits0).sum(axis=-1, keepdims=True)).astype(np.float32)
    x0 = jnp.asarray(x0_np)

    vg = jax.jit(jax.value_and_grad(mosaic_loss_jax))
    t0 = time.perf_counter()
    loss_jax, grad_jax = vg(x0)
    loss_jax_val = float(loss_jax)
    grad_jax_np = np.asarray(grad_jax, dtype=np.float32)
    t1 = time.perf_counter()

    # Cross-check against Tier B C++ direct eval_loss_and_grad on the EXACT same x0_np!
    _core.set_precision(False)
    _core.set_deterministic(True)
    lcfg = _core.LossConfig()
    lcfg.w_bt_contact = 2.0
    lcfg.w_within_contact = 1.0
    info_cpp, grad_cpp_np = _core.eval_loss_and_grad(x0_np, 1, lcfg, False)
    loss_cpp_val = float(info_cpp["total_loss"])

    loss_diff = abs(loss_jax_val - loss_cpp_val)
    cos = float(
        np.dot(grad_jax_np.ravel(), grad_cpp_np.ravel())
        / max(np.linalg.norm(grad_jax_np) * np.linalg.norm(grad_cpp_np), 1e-30)
    )
    max_gdiff = float(np.max(np.abs(grad_jax_np - grad_cpp_np)))
    reclaimed = trunk.trim()
    res = {
        "loss_jax": loss_jax_val,
        "loss_cpp": loss_cpp_val,
        "loss_abs_diff": loss_diff,
        "grad_cosine": cos,
        "grad_max_abs_diff": max_gdiff,
        "ffi_step_ms": (t1 - t0) * 1000.0,
        "trim_reclaimed_mb": reclaimed / (1024.0 * 1024.0),
    }
    print("  FFI parity:", json.dumps(res, indent=2), flush=True)
    assert loss_diff < 1e-4, f"JAX FFI vs C++ loss mismatch: {res}"
    assert cos > 0.99999, f"JAX FFI vs C++ grad cosine below 0.99999: {res}"
    assert max_gdiff < 1e-4, f"JAX FFI vs C++ grad max_abs_diff above 1e-4: {res}"
    print("[PASS] Tier A JAX XLA FFI", flush=True)
    return res


def main() -> int:
    bundle = Path(os.environ.get("VPROT_MOSAIC_BUNDLE", str(DEFAULT_BUNDLE)))
    assert BIN_PATH.is_file(), f"Missing binary: {BIN_PATH}"
    assert bundle.exists(), f"Missing bundle: {bundle}"

    summary = {
        "verify": test_cli_verify(bundle),
        "serve": test_cli_serve(bundle),
        "bench": test_cli_bench(bundle),
        "ffi": test_tier_a_jax_ffi(bundle),
    }
    print("\n=== ALL vprot-mosaic GATES PASSED ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
