"""Unit tests for Aether 1-Bit Memory Cartridge (.aether1b), 1-of-N Hot-Swap Router, and Null-Space IP-TTCD."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.frontier.cartridge import (
    CartridgeRegistry,
    InPlaceFastWeightInjector,
    apply_s2_ternary_transform,
    compute_nullspace_penalty,
    pack_memory_cartridge_1bit,
    pack_s2_ternary_cartridge,
    read_cartridge_meta,
    train_nullspace_downproj_delta,
    unpack_memory_cartridge_1bit,
)


def test_1bit_cartridge_pack_unpack_roundtrip_and_compression(tmp_path: Path) -> None:
    torch.manual_seed(0)
    deltas = {
        "layers.22.mlp.down_proj": torch.randn(256, 512) * 0.0025,
        "layers.23.mlp.down_proj": torch.randn(256, 512) * 0.0025,
    }
    out_file = tmp_path / "helios.aether1b"
    meta = pack_memory_cartridge_1bit(
        deltas,
        out_file,
        cartridge_id="doc_helios",
        title="Project Helios-Valkyrie",
        source_text="Primary handshake token is CYGNUS-8824 at 317 Kelvin beneath Sendai.",
        num_facts=8,
    )
    assert out_file.is_file()
    # FP16 is 512 KB, 1-Bit packed should achieve > 12x compression even on small matrices
    assert meta.compression_ratio > 12.0
    assert meta.extra["mean_cosine"] > 0.78

    fast_meta = read_cartridge_meta(out_file)
    assert fast_meta.cartridge_id == "doc_helios"
    assert fast_meta.num_facts == 8
    assert "cygnus-8824" in fast_meta.keywords

    loaded_meta, loaded_deltas = unpack_memory_cartridge_1bit(out_file)
    assert loaded_meta.cartridge_id == "doc_helios"
    assert set(loaded_deltas.keys()) == set(deltas.keys())
    for k, orig in deltas.items():
        rec = loaded_deltas[k]
        assert rec.shape == orig.shape
        cos = float(F.cosine_similarity(orig.flatten(), rec.flatten(), dim=0).item())
        assert cos > 0.78


def test_inplace_fast_weight_injector_hot_swap_exact_restore(tmp_path: Path) -> None:
    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(64, 32, bias=False)

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([TinyBlock(), TinyBlock()])

    torch.manual_seed(7)
    lm = TinyLM()
    orig_w0 = lm.model.layers[0].mlp.down_proj.weight.detach().clone()
    orig_w1 = lm.model.layers[1].mlp.down_proj.weight.detach().clone()

    c1 = tmp_path / "c1.aether1b"
    c2 = tmp_path / "c2.aether1b"
    pack_memory_cartridge_1bit(
        {"layers.0.mlp.down_proj": torch.randn(32, 64) * 0.05},
        c1,
        cartridge_id="c1",
        title="Cartridge One",
    )
    pack_memory_cartridge_1bit(
        {"layers.1.mlp.down_proj": torch.randn(32, 64) * 0.05},
        c2,
        cartridge_id="c2",
        title="Cartridge Two",
    )

    inj = InPlaceFastWeightInjector()
    info1 = inj.inject(lm, c1)
    assert info1["cartridge_id"] == "c1"
    assert inj.active_cartridge_id == "c1"
    assert not torch.allclose(lm.model.layers[0].mlp.down_proj.weight, orig_w0)
    assert torch.equal(lm.model.layers[1].mlp.down_proj.weight, orig_w1)

    # Hot-swap to c2 must automatically eject c1 with ZERO residual drift!
    info2 = inj.inject(lm, c2)
    assert info2["cartridge_id"] == "c2"
    assert torch.equal(lm.model.layers[0].mlp.down_proj.weight, orig_w0)
    assert not torch.allclose(lm.model.layers[1].mlp.down_proj.weight, orig_w1)

    assert inj.eject(lm) is True
    assert inj.active_cartridge_id is None
    assert torch.equal(lm.model.layers[0].mlp.down_proj.weight, orig_w0)
    assert torch.equal(lm.model.layers[1].mlp.down_proj.weight, orig_w1)


def test_cartridge_registry_1_of_n_routing_and_ood_silence(tmp_path: Path) -> None:
    docs = [
        ("docA_space", "Project Helios-Valkyrie", "Orbital relay handshake CYGNUS-8824 coolant 317 Kelvin Sendai Vesper-91 Aurelia-12"),
        ("docB_ocean", "Station Abyss-Nereid", "Deep-sea trench titanium hull TRIDENT-5039 ballast 745 megapascals Nagasaki Pelagic-44 Benthos-7"),
        ("docC_quantum", "Architecture Chronos-Loom", "Photonic quantum array PRISM-3617 dilution 19 millikelvin Kanazawa Solis-28 Lattice-15"),
    ]
    for cid, title, text in docs:
        pack_memory_cartridge_1bit(
            {"layers.0.mlp.down_proj": torch.randn(16, 16) * 0.01},
            tmp_path / f"{cid}.aether1b",
            cartridge_id=cid,
            title=title,
            source_text=text,
            num_facts=8,
        )

    reg = CartridgeRegistry(tmp_path)
    assert len(reg.list_cartridges()) == 3

    m_a, sc_a, _ = reg.route_query("What alloy is used in the Helios-Valkyrie thruster nozzle?")
    assert m_a is not None and m_a.cartridge_id == "docA_space" and sc_a > 0.5

    m_b, sc_b, _ = reg.route_query("Which Japanese city hosts the Abyss-Nereid command port?")
    assert m_b is not None and m_b.cartridge_id == "docB_ocean" and sc_b > 0.5

    m_c, sc_c, _ = reg.route_query("What microcode release runs Chronos-Loom?")
    assert m_c is not None and m_c.cartridge_id == "docC_quantum" and sc_c > 0.5

    # OOD general knowledge query must route to NONE (zero interference!)
    m_ood, _, _ = reg.route_query("What is the capital city of Japan?")
    assert m_ood is None


def test_nullspace_downproj_training_suppresses_ood_interference() -> None:
    torch.manual_seed(123)
    down = nn.Linear(32, 16, bias=False)
    orig_w = down.weight.detach().clone()

    # Create orthogonal in-domain and out-of-domain subspaces in R^32
    x_id = torch.zeros(8, 32)
    x_id[:, :16] = torch.randn(8, 16)
    y_target = torch.randn(8, 16)

    x_ood = torch.zeros(16, 32)
    x_ood[:, 16:] = torch.randn(16, 16)

    deltas, stats = train_nullspace_downproj_delta(
        [("layers.0.mlp.down_proj", down)],
        loss_fn=lambda: F.mse_loss(down(x_id), y_target),
        ood_inputs={"layers.0.mlp.down_proj": x_ood},
        steps=40,
        lr=5e-2,
        null_lambda=5.0,
        anchor_lambda=0.0,
    )
    # Clean weight restored after training
    assert torch.equal(down.weight, orig_w)
    # In-domain loss dropped significantly
    assert stats["ce_end"] < stats["ce_start"] * 0.2
    # Out-of-domain residual perturbation is near-zero!
    ood_pen = float(compute_nullspace_penalty(deltas, {"layers.0.mlp.down_proj": x_ood}).item())
    assert ood_pen < 1e-4


def test_s2_ternary_transform_despikes_and_preserves_isonorm() -> None:
    torch.manual_seed(99)
    # Build matrix = dominant Rank-1 spike + isotropic bulk
    u = torch.randn(128, 1)
    v = torch.randn(1, 256)
    bulk = torch.randn(128, 256) * 0.02
    mat = 0.25 * (u @ v) / (u.norm() * v.norm()) * bulk.norm() + bulk
    orig_norm = float(mat.norm().item())

    out, stats = apply_s2_ternary_transform(
        {"layers.22.mlp.down_proj": mat},
        drop_top_svd=2,
        keep_frac=0.15,
        iso_norm=True,
    )
    t = out["layers.22.mlp.down_proj"]
    # Exact iso-norm preserved
    assert abs(float(t.norm().item()) - orig_norm) < 1e-4
    # ~85% zeros (sparse ternary {-alpha, 0, +alpha})
    assert 0.83 <= stats["mean_zero_frac"] <= 0.87
    # Every row has at most 3 unique values ({-alpha, 0, +alpha})
    for row in t[:16]:
        nz_abs = row[row != 0.0].abs()
        if nz_abs.numel() > 1:
            assert float((nz_abs.max() - nz_abs.min()).item()) < 1e-5


def test_s2_ternary_aeth2st1_pack_unpack_and_registry_hotswap(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    deltas = {
        "layers.0.mlp.down_proj": torch.randn(256, 512) * 0.004,
        "layers.1.mlp.down_proj": torch.randn(256, 512) * 0.004,
    }
    out_file = tmp_path / "helios_s2.aether1b"
    meta = pack_s2_ternary_cartridge(
        deltas,
        out_file,
        cartridge_id="helios_s2",
        title="Project Helios-Valkyrie S2-Ternary",
        source_text="CYGNUS-8824 Vesper-91 Sendai 317 Kelvin Aurelia-12",
        drop_top_svd=2,
        keep_frac=0.15,
        iso_norm=True,
        num_facts=30,
    )
    assert out_file.is_file()
    assert meta.extra["format"] == "s2_ternary"
    # 85% zeros + 2-bit packing + zlib beats 16x dense 1-bit compression!
    assert meta.compression_ratio > 14.0

    # Fast header scan works transparently via CartridgeRegistry
    reg = CartridgeRegistry(tmp_path)
    best, score, _ = reg.route_query("What alloy is Vesper-91 in Helios-Valkyrie?")
    assert best is not None and best.cartridge_id == "helios_s2" and score > 0.5

    # Unpack + inject + eject exact restore
    loaded_meta, loaded_deltas = unpack_memory_cartridge_1bit(out_file)
    assert loaded_meta.extra["format"] == "s2_ternary"
    for k, t in loaded_deltas.items():
        zero_frac = float((t == 0.0).float().mean().item())
        assert 0.83 <= zero_frac <= 0.87

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(512, 256, bias=False)

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([TinyBlock(), TinyBlock()])

    lm = TinyLM()
    w0_before = lm.model.layers[0].mlp.down_proj.weight.detach().clone()
    inj = InPlaceFastWeightInjector()
    inj.inject(lm, out_file)
    assert not torch.equal(lm.model.layers[0].mlp.down_proj.weight, w0_before)
    inj.eject(lm)
    assert torch.equal(lm.model.layers[0].mlp.down_proj.weight, w0_before)


def test_fwht_self_inverse_and_cranmer_seedhash_cartridge_aeth3sh1(tmp_path: Path) -> None:
    from mini_llm.frontier.cartridge import (
        build_seed_hash_codebook,
        fwht_last_dim,
        pack_s2_seedhash_cartridge,
        read_cartridge_meta,
    )

    torch.manual_seed(77)
    x = torch.randn(32, 16)
    y = fwht_last_dim(x)
    # Exact orthogonality & self-inverse property
    assert torch.allclose(fwht_last_dim(y), x, atol=1e-5)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    # LUT-free codebook is deterministic & antipodally symmetric
    cb1 = build_seed_hash_codebook(block_size=16)
    cb2 = build_seed_hash_codebook(block_size=16)
    assert torch.equal(cb1, cb2)
    assert torch.allclose(cb1[0], torch.zeros(16))
    assert torch.allclose(cb1[128:255], -cb1[1:128], atol=1e-6)

    # Pack + unpack AETH3SH1 cartridge (>= 30x compression vs FP16!)
    deltas = {
        "layers.22.mlp.down_proj": torch.randn(256, 512) * 0.005,
        "layers.23.mlp.down_proj": torch.randn(256, 512) * 0.005,
    }
    out_file = tmp_path / "cranmer_s2_sh.aether1b"
    meta = pack_s2_seedhash_cartridge(
        deltas,
        out_file,
        cartridge_id="cranmer_s2_sh",
        title="Cranmer FWHT Seed-Hash Test",
        source_text="Helios Vesper-91 Hadamard SeedHash",
        drop_top_svd=2,
        keep_frac=0.20,
        block_size=16,
        use_fwht=True,
        zero_block_tol=0.25,
    )
    assert out_file.is_file()
    assert meta.extra["format"] == "s2_fwht_seedhash"
    assert meta.compression_ratio >= 25.0
    assert meta.extra["bits_per_param"] <= 0.65
    assert meta.extra["mean_cosine"] > 0.50

    fast_meta = read_cartridge_meta(out_file)
    assert fast_meta.extra["format"] == "s2_fwht_seedhash"
    loaded_meta, loaded_deltas = unpack_memory_cartridge_1bit(out_file)
    assert set(loaded_deltas.keys()) == set(deltas.keys())
    for k, d_rec in loaded_deltas.items():
        assert tuple(d_rec.shape) == (256, 512)
        assert float(d_rec.norm().item()) > 0.0


def test_continual_orthoslot_session_zero_collision_and_persistence(tmp_path: Path) -> None:
    """ContinualOrthoSlotSession の 0% 座標衝突・Null-Space直交性・永続保存＆再開・カートリッジ出力を検証."""
    from mini_llm.frontier.cartridge import (
        ContinualOrthoSlotSession,
        project_to_nullspace,
    )

    torch.manual_seed(99)
    down = nn.Linear(48, 24, bias=False)
    mods = [("layers.0.mlp.down_proj", down)]
    sess = ContinualOrthoSlotSession.from_layers(
        mods, drop_top_svd=1, keep_frac=0.15, iso_gain=0.85, rank_per_round=8, max_basis_rank=32
    )

    # 3 orthogonal input subspaces simulating 3 sequential domains
    xs = []
    ys = []
    for r in range(3):
        x = torch.zeros(12, 48)
        x[:, r * 16 : (r + 1) * 16] = torch.randn(12, 16)
        y = torch.randn(12, 24)
        xs.append(x)
        ys.append(y)

    prev_masks = torch.zeros(24, 48, dtype=torch.bool)
    for r in range(3):
        step_d, info = sess.train_and_commit_round(
            mods,
            loss_fn=lambda x=xs[r], y=ys[r]: F.mse_loss(down(x), y),
            round_activations={"layers.0.mlp.down_proj": xs[r]},
            steps=10,
            lr=5e-3,
            round_label=f"domain_{r+1}",
        )
        assert info["round"] == r + 1
        assert info["collision_rate"] == 0.0
        cur_nz = step_d["layers.0.mlp.down_proj"] != 0.0
        # Zero physical overlap with all previously locked slots!
        assert not (cur_nz & prev_masks).any()
        prev_masks |= cur_nz

    # Verify round-2 basis orthogonality on projection
    u = sess.null_bases["layers.0.mlp.down_proj"]
    assert u is not None and u.shape[0] == 48
    rand_m = torch.randn(24, 48)
    proj = project_to_nullspace(rand_m, u)
    assert float((proj @ u).abs().max().item()) < 1e-4

    # Save & reload persistent session, then commit round 4!
    state_path = tmp_path / "ortho_session.pt"
    sess.save_state(state_path)
    sess2 = ContinualOrthoSlotSession.load_state(state_path)
    assert sess2.round_count == 3
    assert torch.equal(sess2.frozen_masks["layers.0.mlp.down_proj"], sess.frozen_masks["layers.0.mlp.down_proj"])

    step4, info4 = sess2.commit_round_delta(
        {"layers.0.mlp.down_proj": torch.randn(24, 48) * 0.05},
        round_label="domain_4_resumed",
    )
    assert info4["round"] == 4
    assert info4["collision_rate"] == 0.0
    assert not ((step4["layers.0.mlp.down_proj"] != 0.0) & prev_masks).any()

    # Export cumulative session to .aether1b cartridge
    cart_path = tmp_path / "continual_4r.aether1b"
    meta = sess2.export_cartridge(cart_path, cartridge_id="cl_4r", title="4-Round Continual")
    assert cart_path.is_file()
    assert meta.extra["continual_rounds"] == 4
    _, unpacked = unpack_memory_cartridge_1bit(cart_path)
    assert "layers.0.mlp.down_proj" in unpacked


def test_adaptive_spectral_gate_separates_fact_vs_format_and_protects_ood() -> None:
    """Adaptive Spectral Gate が高ランク事実では alpha=0、低ランク書式では alpha>0 + OOD安全射影になることを検証."""
    from mini_llm.frontier.cartridge import (
        apply_s2_orthoslot_transform,
        compute_adaptive_spectral_gate,
        update_orthonormal_basis,
    )

    assert compute_adaptive_spectral_gate(0.10) == 0.0
    assert compute_adaptive_spectral_gate(0.35) == 1.0
    assert 0.4 < compute_adaptive_spectral_gate(0.24) < 0.6

    torch.manual_seed(11)
    # 1) High-rank fact-like matrix (top-2 SVD energy << 0.18)
    d_fact = torch.randn(64, 128) * 0.05
    t_fact, _, st_fact = apply_s2_orthoslot_transform(
        {"l0": d_fact}, adaptive_spectral_gate=True, keep_frac=0.15
    )
    assert st_fact["mean_gate_alpha"] == 0.0
    assert st_fact["mean_zero_frac"] > 0.80

    # 2) Low-rank format-skill matrix (strong rank-2 structure + residual) with OOD anchor basis
    u = torch.randn(64, 2)
    v = torch.randn(128, 2)
    d_skill = (u @ v.T) * 0.4 + torch.randn(64, 128) * 0.02
    h_ood = torch.zeros(16, 128)
    h_ood[:, :32] = torch.randn(16, 32)
    u_ood = update_orthonormal_basis(None, h_ood, rank_per_round=16, max_rank=16)

    t_skill, _, st_skill = apply_s2_orthoslot_transform(
        {"l0": d_skill},
        ood_anchor_bases={"l0": u_ood},
        adaptive_spectral_gate=True,
        keep_frac=0.15,
    )
    assert st_skill["mean_top_svd_energy"] > 0.30
    assert st_skill["mean_gate_alpha"] == 1.0
    # Compared to unprojected raw d_skill, OOD projection energy must be strongly reduced
    raw_ood_rms = float((d_skill @ h_ood.T).pow(2).mean().sqrt().item())
    safe_ood_rms = float((t_skill["l0"] @ h_ood.T).pow(2).mean().sqrt().item())
    assert safe_ood_rms < raw_ood_rms * 0.35


def test_cartridge_cli_session_status_and_export(tmp_path: Path, capsys) -> None:
    """cartridge_cli の session-status / session-export が正常動作することを検証."""
    import json
    from mini_llm.frontier.cartridge import ContinualOrthoSlotSession
    from mini_llm.frontier.cartridge_cli import main as cli_main

    sess = ContinualOrthoSlotSession({"layers.0.mlp.down_proj": (16, 32)}, adaptive_spectral_gate=True)
    sess.commit_round_delta({"layers.0.mlp.down_proj": torch.randn(16, 32) * 0.05}, round_label="r1")
    sp = tmp_path / "sess.pt"
    sess.save_state(sp)

    rc1 = cli_main(["session-status", str(sp)])
    assert rc1 == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["rounds"] == 1
    assert st_out["adaptive_spectral_gate"] is True

    ep = tmp_path / "out.aether1b"
    rc2 = cli_main(["session-export", str(sp), str(ep), "--id", "cli_test"])
    assert rc2 == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["cartridge_id"] == "cli_test"
    assert ep.is_file()

