#!/usr/bin/env python3
"""GPU FP32 oracle parity, --fast BF16 accuracy, and --serve stdio smoke test for vprot-atlasfold.

Run on a GPU node:
  python tests/oracle_atlasfold.py
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

VPROT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM_SRC = os.path.join(VPROT_ROOT, "tmp/wave2_research/atlasfold/src")
if UPSTREAM_SRC not in sys.path:
    sys.path.insert(0, UPSTREAM_SRC)

# Standard test targets from WAVE2_MODELS_SPEC.md:
# 6MRR (de novo 68-aa monomer, exact multiple of 4)
SEQ_6MRR = "GSQVQLQESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKG"
# 1BRS barnase (110 aa) : barstar (89 aa) -> total 199 -> padded 200
SEQ_BARNASE = (
    "AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRT"
    "WREADINYTSGFRNSDRILYSSDWLIYKTTDHYQTFTKIR"
)
SEQ_BARSTAR = (
    "KKAVINGEQIRSISDLHQTLKKELALPEYYGENLDALWDCLTGWVEYPLVLEWRQFEQSKQLTENGAESV"
    "LQVFREAKAEGCDITIILS"
)


def max_abs_and_cos(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if mask is not None:
        m = np.broadcast_to(mask, a.shape)
        a = a[m]
        b = b[m]
    else:
        a = a.ravel()
        b = b.ravel()
    diff = np.abs(a - b)
    max_abs = float(diff.max()) if diff.size else 0.0
    ref_max = float(np.abs(b).max()) if b.size else 0.0
    rel_max = max_abs / max(ref_max, 1e-8)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    cos = float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 1.0
    return max_abs, ref_max, rel_max, cos


def all_atom_rmsd(a: np.ndarray, b: np.ndarray, mask14: np.ndarray) -> float:
    m = mask14.astype(bool)
    d = a[m] - b[m]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=-1))))


def run_bin(cmd: list[str]):
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout, proc.stderr, dt


def make_synthetic_template(L_pad: int, L_unpad: int, asym_id: np.ndarray, seed: int = 123):
    rng = np.random.default_rng(seed)
    T = 1
    template_mask = np.ones((T,), dtype=np.float32)
    aatype = np.zeros((T, L_pad, 21), dtype=np.float32)
    aa_idx = rng.integers(0, 20, size=(L_unpad,))
    for i in range(L_unpad):
        aatype[0, i, aa_idx[i]] = 1.0
    aatype[0, L_unpad:, 20] = 1.0  # X for padding

    # Smooth helical-like synthetic backbone coordinates for valid non-degenerate local frames
    bb = np.zeros((T, L_pad, 3, 3), dtype=np.float32)
    pb = np.zeros((T, L_pad, 3), dtype=np.float32)
    pb_mask = np.zeros((T, L_pad), dtype=np.float32)
    bb_mask = np.zeros((T, L_pad), dtype=np.float32)
    for i in range(L_unpad):
        theta = i * 0.5
        cx, cy, cz = 2.3 * math.cos(theta), 2.3 * math.sin(theta), 1.5 * i + 20.0 * (asym_id[i] - 1)
        bb[0, i, 0] = [cx - 1.2, cy + 0.4, cz - 0.5]  # N
        bb[0, i, 1] = [cx, cy, cz]                    # CA
        bb[0, i, 2] = [cx + 1.3, cy + 0.2, cz + 0.6]  # C
        pb[0, i] = [cx + 0.2, cy - 1.4, cz + 0.1]
        pb_mask[0, i] = 1.0
        bb_mask[0, i] = 1.0

    return {
        "T": T,
        "template_mask": template_mask,
        "aatype": aatype,
        "pseudo_beta": pb,
        "pseudo_beta_mask": pb_mask,
        "backbone_coords": bb,
        "backbone_frame_mask": bb_mask,
    }


def save_template_dir(tmpl_dir: str, td: dict):
    os.makedirs(tmpl_dir, exist_ok=True)
    with open(os.path.join(tmpl_dir, "meta.txt"), "w") as f:
        f.write(f"{td['T']}\n")
    td["template_mask"].astype(np.float32).tofile(os.path.join(tmpl_dir, "template_mask.bin"))
    td["aatype"].astype(np.float32).tofile(os.path.join(tmpl_dir, "aatype.bin"))
    td["pseudo_beta"].astype(np.float32).tofile(os.path.join(tmpl_dir, "pseudo_beta.bin"))
    td["pseudo_beta_mask"].astype(np.float32).tofile(os.path.join(tmpl_dir, "pseudo_beta_mask.bin"))
    td["backbone_coords"].astype(np.float32).tofile(os.path.join(tmpl_dir, "backbone_coords.bin"))
    td["backbone_frame_mask"].astype(np.float32).tofile(os.path.join(tmpl_dir, "backbone_frame_mask.bin"))


def load_upstream_models(mode: str, downloads_dir: str, device: torch.device):
    from atlaslm.model import AtlasLM
    from atlasfold.configs.atlasfold import monomer_config
    from atlasfold.configs.atlasfold_multimer import multimer_config
    from atlasfold.model.model import AtlasFold
    from atlasfold.model.model_multimer import AtlasFold_Multimer
    from atlasfold.utils import torch_utils

    # PyTorch 2.3 compatibility shim (torch.is_autocast_enabled takes 0 args in 2.3)
    def _compat_get_context_dtype(device_type=None):
        if device_type == "cpu":
            return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else torch.float32
        return torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else torch.float32

    torch_utils.get_context_dtype = _compat_get_context_dtype
    from atlasfold.model.network import confidence_head as _ch_mod
    _ch_mod.get_context_dtype = _compat_get_context_dtype

    lm_sd = torch.load(os.path.join(downloads_dir, "atlaslm_3b_base.pth"), map_location="cpu", weights_only=True)
    lm = AtlasLM(d_model=2304, n_heads=36, n_layers=48)
    lm.load_state_dict(lm_sd, strict=True)
    lm = lm.to(device=device, dtype=torch.float32).eval()

    if mode == "monomer":
        model = AtlasFold(monomer_config, lm=lm)
        model.kernel_backend = "torch"
        sd = torch.load(os.path.join(downloads_dir, "atlasfold-260703.pth"), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
    else:
        model = AtlasFold_Multimer(multimer_config, lm=lm)
        model.kernel_backend = "torch"
        sd = torch.load(os.path.join(downloads_dir, "atlasfold-m-260725.pth"), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)

    non_lm_missing = [k for k in missing if not k.startswith("lm.")]
    if non_lm_missing or unexpected:
        raise RuntimeError(f"State dict mismatch ({mode}): missing={non_lm_missing[:5]}, unexpected={unexpected[:5]}")

    model = model.to(device=device, dtype=torch.float32).eval()
    return model


def build_batch(mode: str, seqs: list[str], device: torch.device, tmpl_dict: dict | None = None):
    from atlasfold.common import featurize as feat_mod

    if mode == "monomer":
        raw = feat_mod.featurize(seqs[0], pad_to_multiple_of=4)
    else:
        entity_ids, asym_ids, sym_ids = [], [], []
        seq_to_e, seq_to_s = {}, {}
        nxt = 1
        for i, s in enumerate(seqs):
            if s not in seq_to_e:
                seq_to_e[s] = nxt
                nxt += 1
            entity_ids.append(seq_to_e[s])
            asym_ids.append(i + 1)
            seq_to_s[s] = seq_to_s.get(s, 0) + 1
            sym_ids.append(seq_to_s[s])
        raw = feat_mod.featurize_complex(seqs, entity_ids, asym_ids, sym_ids, pad_to_multiple_of=4)

    batch = {}
    for k, v in raw.items():
        t = torch.from_numpy(v).unsqueeze(0).to(device)
        batch[k] = t

    if tmpl_dict is not None:
        batch["template.mask"] = torch.from_numpy(tmpl_dict["template_mask"] > 0.5).unsqueeze(0).to(device)
        batch["template.aatype"] = torch.from_numpy(tmpl_dict["aatype"]).unsqueeze(0).to(device)
        batch["template.pseudo_beta"] = torch.from_numpy(tmpl_dict["pseudo_beta"]).unsqueeze(0).to(device)
        batch["template.pseudo_beta_mask"] = torch.from_numpy(tmpl_dict["pseudo_beta_mask"] > 0.5).unsqueeze(0).to(device)
        batch["template.backbone_coords"] = torch.from_numpy(tmpl_dict["backbone_coords"]).unsqueeze(0).to(device)
        batch["template.backbone_frame_mask"] = torch.from_numpy(tmpl_dict["backbone_frame_mask"] > 0.5).unsqueeze(0).to(device)

    return raw, batch


def verify_mode(mode: str, seqs: list[str], binary: str, lm_cudw: str, fold_cudw: str,
                downloads_dir: str, device: torch.device, with_template: bool = False):
    print(f"\n==================== VERIFY {mode.upper()} (template={with_template}) ====================")
    seq_spec = ":".join(seqs)
    L_unpad = sum(len(s) for s in seqs)
    L_pad = ((L_unpad + 3) // 4) * 4

    model = load_upstream_models(mode, downloads_dir, device)
    raw_np, batch = build_batch(mode, seqs, device, None)
    tmpl_dict = None
    if with_template and mode == "multimer":
        tmpl_dict = make_synthetic_template(L_pad, L_unpad, raw_np["asym_id"])
        raw_np, batch = build_batch(mode, seqs, device, tmpl_dict)

    seq_mask = raw_np["seq_mask"].astype(bool)
    pair_mask = seq_mask[:, None] & seq_mask[None, :]
    atom14_mask = raw_np["atom14_mask"].astype(bool)

    import contextlib
    autocast_ctx = torch.autocast(device_type="cuda", enabled=False) if device.type == "cuda" else contextlib.nullcontext()
    with torch.no_grad(), autocast_ctx:
        model.compute_rel_pos_encoding(batch)
        # Stage 1: LM embedder (deterministic mlm_mask=0)
        ref_s_lm, ref_z_lm = model.run_lm_embedder(batch, mlm_mask=None)
        ref_s_lm_np = ref_s_lm[0].cpu().numpy()
        ref_z_lm_np = ref_z_lm[0].cpu().numpy()

        # Stage 2: Trunk (num_recycles=1 for monomer, 0 for multimer to keep test crisp & fast)
        n_rec = 1 if (mode == "monomer" and not with_template) else 0
        ref_s, ref_z = model.run_trunk(batch, num_recycles=n_rec, mlm_prob=0.0)
        ref_disto = model.distogram_head(ref_z)
        ref_s_np = ref_s[0].cpu().numpy()
        ref_z_np = ref_z[0].cpu().numpy()
        ref_disto_np = ref_disto["logits"][0].cpu().numpy()

        # Stage 3: Single EDM diffusion step with fixed x_noisy & t_hat=1.5
        rng = np.random.default_rng(2026)
        x_noisy_np = rng.normal(0.0, 3.0, size=(L_pad, 14, 3)).astype(np.float32)
        x_noisy_np[~atom14_mask] = 0.0
        t_hat = 1.5
        x_noisy_t = torch.from_numpy(x_noisy_np).to(device).view(1, 1, L_pad, 14, 3)
        pair_bias = model.diffusion_head.pair_conditioning(batch, ref_z)
        c_noise = torch.tensor(model.diffusion_head.c_noise(t_hat), device=device, dtype=torch.float32).view(1, 1)
        single_cond = model.diffusion_head.single_conditioning(batch, ref_s, c_noise)
        ref_x_den = model.diffusion_head.inference_step(batch, x_noisy_t, t_hat, single_cond, pair_bias, chunk_size=None)
        ref_x_den_np = ref_x_den[0, 0].cpu().numpy()

        # Stage 4: ConfidenceHead on ref_x_den
        from atlasfold.model.utils import confidence_metrics as cm
        conf_out = model.confidence_head(batch, ref_s, ref_z, ref_x_den, kernel_backend="torch")
        ref_plddt_l = conf_out["plddt"]["logits"][0, 0].cpu().numpy()
        ref_pae_l = conf_out["pae"]["logits"][0, 0].cpu().numpy()
        ref_plddt = cm.compute_plddt(conf_out["plddt"]["logits"], conf_out["plddt"]["bin_centers"], batch["seq_mask"].unsqueeze(1))[0, 0].cpu().numpy()
        ref_pae = cm.compute_pae(conf_out["pae"]["logits"], conf_out["pae"]["bin_centers"], batch["seq_mask"].unsqueeze(1))[0, 0].cpu().numpy()
        ref_ptm = float(cm.compute_ptm(conf_out["pae"]["logits"], conf_out["pae"]["bin_centers"], batch["seq_mask"].unsqueeze(1))[0, 0].cpu().item())
        ref_iptm = float(cm.compute_iptm(conf_out["pae"]["logits"], conf_out["pae"]["bin_centers"], batch["asym_id"], batch["seq_mask"].unsqueeze(1))[0, 0].cpu().item())
        ref_pde_l = conf_out["pde"]["logits"][0, 0].cpu().numpy() if "pde" in conf_out else None

    # Free PyTorch GPU VRAM before running native CUDA engine!
    del model, batch, ref_s_lm, ref_z_lm, ref_s, ref_z, ref_disto, x_noisy_t, pair_bias, single_cond, ref_x_den, conf_out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory(dir=os.path.join(VPROT_ROOT, "tmp")) as tmpd:
        in_dir = os.path.join(tmpd, "in")
        os.makedirs(in_dir, exist_ok=True)
        ref_s_np.astype(np.float32).tofile(os.path.join(in_dir, "s.bin"))
        ref_z_np.astype(np.float32).tofile(os.path.join(in_dir, "z.bin"))
        x_noisy_np.astype(np.float32).tofile(os.path.join(in_dir, "x_noisy.bin"))
        ref_x_den_np.astype(np.float32).tofile(os.path.join(in_dir, "coords.bin"))
        tmpl_args = []
        if tmpl_dict is not None:
            tdir = os.path.join(tmpd, "tmpl")
            save_template_dir(tdir, tmpl_dict)
            tmpl_args = ["--template-dir", tdir]

        for prec_flag in (["--exact", "--fast"] if not with_template else ["--exact"]):
            out_dir = os.path.join(tmpd, f"out_{prec_flag[2:]}")
            os.makedirs(out_dir, exist_ok=True)
            base_cmd = [binary, "verify", "--lm", lm_cudw, "--weights", fold_cudw,
                        "--seq", seq_spec, prec_flag, "--out-dir", out_dir] + tmpl_args

            # 1. LM (skip repeat if template-only test)
            if not with_template:
                run_bin(base_cmd + ["--stage", "lm"])
                c_s_lm = np.fromfile(os.path.join(out_dir, "s_lm.bin"), dtype=np.float32).reshape(L_pad, 768)
                c_z_lm = np.fromfile(os.path.join(out_dir, "z_lm.bin"), dtype=np.float32).reshape(L_pad, L_pad, 128)
                ms_abs, ms_ref, ms_rel, ms_cos = max_abs_and_cos(c_s_lm, ref_s_lm_np, seq_mask[:, None])
                mz_abs, mz_ref, mz_rel, mz_cos = max_abs_and_cos(c_z_lm, ref_z_lm_np, pair_mask[:, :, None])
                print(
                    f"  [{mode} {prec_flag}] LM:    s_lm max={ms_abs:.3e} (ref={ms_ref:.2e}, rel={ms_rel:.2e}, cos={ms_cos:.7f}) | "
                    f"z_lm max={mz_abs:.3e} (ref={mz_ref:.2e}, rel={mz_rel:.2e}, cos={mz_cos:.7f})"
                )
                if prec_flag == "--exact":
                    assert ms_rel < 2e-4 and ms_cos > 0.999999 and mz_rel < 2e-4 and mz_cos > 0.999999, (
                        f"LM --exact failed: s_rel={ms_rel} cos={ms_cos}, z_rel={mz_rel} cos={mz_cos}"
                    )
                else:
                    assert ms_cos > 0.999 and mz_cos > 0.999, f"LM --fast cos too low: {ms_cos}, {mz_cos}"

            # 2. Trunk
            run_bin(base_cmd + ["--stage", "trunk", "--num-recycles", str(n_rec), "--mlm-prob", "0.0"])
            c_s = np.fromfile(os.path.join(out_dir, "s.bin"), dtype=np.float32).reshape(L_pad, 384)
            c_z = np.fromfile(os.path.join(out_dir, "z.bin"), dtype=np.float32).reshape(L_pad, L_pad, 128)
            c_d = np.fromfile(os.path.join(out_dir, "distogram.bin"), dtype=np.float32).reshape(L_pad, L_pad, 64)
            ts_abs, ts_ref, ts_rel, ts_cos = max_abs_and_cos(c_s, ref_s_np, seq_mask[:, None])
            tz_abs, tz_ref, tz_rel, tz_cos = max_abs_and_cos(c_z, ref_z_np, pair_mask[:, :, None])
            td_abs, td_ref, td_rel, td_cos = max_abs_and_cos(c_d, ref_disto_np, pair_mask[:, :, None])
            print(
                f"  [{mode} {prec_flag}] Trunk: s max={ts_abs:.3e} (rel={ts_rel:.2e}, cos={ts_cos:.7f}) | "
                f"z max={tz_abs:.3e} (rel={tz_rel:.2e}, cos={tz_cos:.7f}) | "
                f"disto max={td_abs:.3e} (rel={td_rel:.2e}, cos={td_cos:.7f})"
            )
            if prec_flag == "--exact":
                assert ts_rel < 5e-4 and ts_cos > 0.999999 and tz_rel < 5e-4 and tz_cos > 0.999999 and td_rel < 5e-4 and td_cos > 0.999999, (
                    f"Trunk --exact failed: s_rel={ts_rel}, z_rel={tz_rel}, disto_rel={td_rel}"
                )
            else:
                assert ts_cos > 0.995 and tz_cos > 0.995 and td_cos > 0.995, (
                    f"Trunk --fast cos too low: s={ts_cos}, z={tz_cos}, d={td_cos}"
                )

            if with_template:
                continue

            # 3. Diffusion step
            run_bin(base_cmd + ["--stage", "diffusion_step", "--in-dir", in_dir, "--t-hat", str(t_hat)])
            c_x = np.fromfile(os.path.join(out_dir, "x_denoised.bin"), dtype=np.float32).reshape(L_pad, 14, 3)
            dx_abs, _, dx_rel, dx_cos = max_abs_and_cos(c_x, ref_x_den_np, atom14_mask[:, :, None])
            rmsd = all_atom_rmsd(c_x, ref_x_den_np, atom14_mask)
            print(f"  [{mode} {prec_flag}] Diff:  x_denoised max={dx_abs:.3e} (rel={dx_rel:.2e}, cos={dx_cos:.7f}) all-atom RMSD={rmsd:.6f} A")
            if prec_flag == "--exact":
                assert rmsd < 5e-3, f"Diffusion --exact RMSD failed: {rmsd}"
            else:
                assert rmsd < 0.25, f"Diffusion --fast RMSD too high: {rmsd}"

            # 4. ConfidenceHead
            run_bin(base_cmd + ["--stage", "confidence", "--in-dir", in_dir])
            c_pl_l = np.fromfile(os.path.join(out_dir, "plddt_logits.bin"), dtype=np.float32).reshape(L_pad, 50)
            c_pa_l = np.fromfile(os.path.join(out_dir, "pae_logits.bin"), dtype=np.float32).reshape(L_pad, L_pad, 64)
            c_pl = np.fromfile(os.path.join(out_dir, "plddt.bin"), dtype=np.float32).reshape(L_pad)
            c_pa = np.fromfile(os.path.join(out_dir, "pae.bin"), dtype=np.float32).reshape(L_pad, L_pad)
            with open(os.path.join(out_dir, "metrics.json")) as f:
                cm_json = json.load(f)
            pl_abs, _, _, pl_cos = max_abs_and_cos(c_pl, ref_plddt, seq_mask)
            pa_abs, _, _, pa_cos = max_abs_and_cos(c_pa, ref_pae, pair_mask)
            pll_abs, _, pll_rel, _ = max_abs_and_cos(c_pl_l, ref_plddt_l, seq_mask[:, None])
            pal_abs, _, pal_rel, _ = max_abs_and_cos(c_pa_l, ref_pae_l, pair_mask[:, :, None])
            ptm_err = abs(cm_json["ptm"] - ref_ptm)
            iptm_err = abs(cm_json["iptm"] - ref_iptm)
            pde_str = ""
            if ref_pde_l is not None:
                c_pde_l = np.fromfile(os.path.join(out_dir, "pde_logits.bin"), dtype=np.float32).reshape(L_pad, L_pad, 64)
                pde_abs, _, pde_rel, pde_cos = max_abs_and_cos(c_pde_l, ref_pde_l, pair_mask[:, :, None])
                pde_str = f" | pde_l={pde_abs:.3e}(rel={pde_rel:.2e},cos={pde_cos:.7f})"
                if prec_flag == "--exact":
                    assert pde_rel < 5e-4 and pde_cos > 0.999999, f"PDE --exact failed: rel={pde_rel}, cos={pde_cos}"
            print(
                f"  [{mode} {prec_flag}] Conf:  plddt={pl_abs:.3e}(cos={pl_cos:.7f}, l_rel={pll_rel:.2e}) | "
                f"pae={pa_abs:.3e}(cos={pa_cos:.7f}, l_rel={pal_rel:.2e}){pde_str} | "
                f"ptm_err={ptm_err:.3e} iptm_err={iptm_err:.3e}"
            )
            if prec_flag == "--exact":
                assert pl_abs < 5e-4 and pa_abs < 5e-3 and ptm_err < 5e-4 and iptm_err < 5e-4, (
                    f"Confidence --exact failed: plddt={pl_abs}, pae={pa_abs}, ptm={ptm_err}, iptm={iptm_err}"
                )
            else:
                assert pl_abs < 0.05 and ptm_err < 0.05, f"Confidence --fast failed: plddt={pl_abs}, ptm={ptm_err}"


def test_serve_and_e2e(binary: str, lm_cudw: str, mono_cudw: str, multi_cudw: str):
    print("\n==================== SERVE & E2E SMOKE TESTS ====================")
    for mode, wpath, req_payload in [
        ("monomer", mono_cudw, {"id": "f1", "op": "fold", "sequence": SEQ_6MRR, "num_recycles": 4, "num_steps": 20, "num_samples": 1, "mlm_prob": 0.0, "seed": 42, "return_pae": True}),
        ("multimer", multi_cudw, {"id": "f2", "op": "fold", "sequences": [SEQ_BARNASE, SEQ_BARSTAR], "num_recycles": 2, "num_steps": 20, "num_samples": 1, "mlm_prob": 0.0, "seed": 42, "return_pae": False}),
    ]:
        proc = subprocess.Popen(
            [binary, "serve", "--lm", lm_cudw, "--weights", wpath, "--mode", mode, "--fast"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert proc.stdin and proc.stdout
        ready_line = proc.stdout.readline()
        ready = json.loads(ready_line)
        assert ready["event"] == "ready" and ready["mode"] == mode and ready["precision"] == "fast", ready
        print(f"  [serve:{mode}] ready: vmm={ready['vmm_active']} vram_used={ready['vram_used_mb']} MiB")

        def rpc(obj):
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        r_ping = rpc({"id": "p1", "op": "ping"})
        assert r_ping["ok"] and r_ping["mode"] == mode, r_ping

        r_fold = rpc(req_payload)
        assert r_fold["ok"] and len(r_fold["best_cif"]) > 500, r_fold
        print(f"  [serve:{mode}] fold: L={r_fold['length']} plddt={r_fold['avg_plddt']:.4f} "
              f"ptm={r_fold['ptm']:.4f} iptm={r_fold['iptm']:.4f} rank={r_fold['ranking_score']:.4f} "
              f"ms={r_fold['elapsed_ms']:.1f}")
        assert r_fold["avg_plddt"] > 0.50, f"Low pLDDT in {mode}: {r_fold['avg_plddt']}"
        if req_payload.get("return_pae"):
            assert len(r_fold["pae"]) == r_fold["length"]

        r_trim = rpc({"id": "t1", "op": "trim", "keep_mb": 0})
        assert r_trim["ok"], r_trim

        r_quit = rpc({"id": "q1", "op": "quit"})
        assert r_quit["ok"], r_quit
        proc.wait(timeout=30)
        assert proc.returncode == 0, f"serve {mode} rc={proc.returncode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=os.path.join(VPROT_ROOT, "build/vprot-atlasfold"))
    ap.add_argument("--lm", default=os.path.join(VPROT_ROOT, "weights/atlasfold/atlaslm_3b.cudw"))
    ap.add_argument("--monomer-weights", default=os.path.join(VPROT_ROOT, "weights/atlasfold/atlasfold_monomer.cudw"))
    ap.add_argument("--multimer-weights", default=os.path.join(VPROT_ROOT, "weights/atlasfold/atlasfold_multimer.cudw"))
    ap.add_argument("--downloads-dir", default=os.path.join(VPROT_ROOT, "tmp/atlasfold_downloads"))
    ap.add_argument("--only", choices=["all", "monomer", "multimer", "template", "serve"], default="all")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[oracle_atlasfold] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    if args.only in ("all", "monomer"):
        verify_mode("monomer", [SEQ_6MRR], args.binary, args.lm, args.monomer_weights, args.downloads_dir, device, with_template=False)
    if args.only in ("all", "multimer"):
        verify_mode("multimer", [SEQ_BARNASE, SEQ_BARSTAR], args.binary, args.lm, args.multimer_weights, args.downloads_dir, device, with_template=False)
    if args.only in ("all", "template"):
        verify_mode("multimer", [SEQ_BARNASE[:40], SEQ_BARSTAR[:40]], args.binary, args.lm, args.multimer_weights, args.downloads_dir, device, with_template=True)
    if args.only in ("all", "serve"):
        test_serve_and_e2e(args.binary, args.lm, args.monomer_weights, args.multimer_weights)

    print("\nALL ATLASFOLD ORACLE PARITY & SERVE TESTS PASSED!")


if __name__ == "__main__":
    main()
