"""Quantum Genesis 3D (2K Native): Quantum DNA -> Bioluminescent Jellyfish -> Saturn & Cassini Rings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import time

import numpy as np
import pygame

# ---------------- SETTINGS ----------------
W, H = 1440, 1420
RW, RH = W // 2, H // 2
FPS = 60
BG = (3, 4, 12)
N_PARTICLES = 18000
FOV = 1520.0
R_SAT = 1.24
CYCLE_SEC = 21.0
# ------------------------------------------

THEMES: list[dict[str, object]] = [
    {
        "name": "Quantum Prism",
        "dna_a": (28, 240, 255),
        "dna_b": (255, 58, 192),
        "dna_rung": (255, 214, 96),
        "dna_aura": (140, 225, 255),
        "jf_bell": (30, 228, 255),
        "jf_rim": (192, 68, 255),
        "jf_rib": (225, 248, 255),
        "jf_arm": (255, 110, 210),
        "jf_tent": (82, 178, 255),
        "jf_dust": (255, 228, 148),
        "sat_light": (255, 234, 194),
        "sat_band": (224, 146, 84),
        "sat_deep": (148, 72, 108),
        "ring_in": (150, 185, 255),
        "ring_b": (255, 232, 188),
        "ring_a": (122, 226, 255),
        "sat_moon": (255, 220, 142),
        "flare": (150, 222, 255),
    },
    {
        "name": "Cyber Emerald",
        "dna_a": (44, 255, 188),
        "dna_b": (68, 152, 255),
        "dna_rung": (255, 238, 132),
        "dna_aura": (148, 255, 224),
        "jf_bell": (42, 255, 178),
        "jf_rim": (72, 168, 255),
        "jf_rib": (235, 255, 245),
        "jf_arm": (132, 248, 255),
        "jf_tent": (64, 210, 188),
        "jf_dust": (255, 236, 160),
        "sat_light": (224, 255, 242),
        "sat_band": (78, 215, 188),
        "sat_deep": (52, 98, 168),
        "ring_in": (130, 210, 255),
        "ring_b": (220, 255, 238),
        "ring_a": (88, 238, 255),
        "sat_moon": (255, 235, 148),
        "flare": (120, 245, 218),
    },
    {
        "name": "Solar Phoenix",
        "dna_a": (255, 182, 54),
        "dna_b": (255, 54, 118),
        "dna_rung": (255, 246, 178),
        "dna_aura": (255, 198, 128),
        "jf_bell": (255, 136, 62),
        "jf_rim": (255, 52, 138),
        "jf_rib": (255, 244, 205),
        "jf_arm": (255, 196, 88),
        "jf_tent": (255, 92, 112),
        "jf_dust": (255, 238, 168),
        "sat_light": (255, 238, 208),
        "sat_band": (255, 112, 72),
        "sat_deep": (142, 34, 88),
        "ring_in": (255, 162, 124),
        "ring_b": (255, 236, 188),
        "ring_a": (255, 124, 158),
        "sat_moon": (255, 244, 185),
        "flare": (255, 182, 118),
    },
]


@dataclass
class GenesisAssets:
    stars_dir: np.ndarray
    stars_col: np.ndarray
    stars_phase: np.ndarray
    # Act I: 3D Quantum DNA Double Helix
    dna_kind: np.ndarray       # 0=strandA, 1=strandB, 2=rung, 3=aura
    dna_y: np.ndarray
    dna_phi: np.ndarray
    dna_off_x: np.ndarray
    dna_off_y: np.ndarray
    dna_off_z: np.ndarray
    dna_rung_s: np.ndarray
    dna_phase: np.ndarray
    # Act II: 3D Swimming Bioluminescent Jellyfish
    jf_kind: np.ndarray        # 0=bell, 1=oral_arm, 2=tentacle, 3=plankton
    jf_u: np.ndarray           # 0..1 radial bell u or length parameter s
    jf_ang: np.ndarray
    jf_is_rib: np.ndarray
    jf_is_rim: np.ndarray
    jf_noise_r: np.ndarray
    jf_noise_y: np.ndarray
    jf_phase: np.ndarray
    # Act III: 3D Saturn & Crystal Cassini Rings
    sat_kind: np.ndarray       # 0=planet, 1=ring, 2=moon/dust
    sat_r: np.ndarray
    sat_ang: np.ndarray
    sat_y: np.ndarray
    sat_speed: np.ndarray
    sat_band_k: np.ndarray     # planet lat band or ring zone (0=C, 1=B, 2=A, 3=F)
    sat_m_off: np.ndarray      # (N, 3) local sphere offset for moons
    sat_phase: np.ndarray
    p_seed: np.ndarray


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, x))
    return u * u * (3.0 - 2.0 * u)


def _act_weights(t: float) -> tuple[float, float, float, float, float]:
    """Return (w_dna, w_jf, w_sat, m1, m2) for smooth 21s 3-act choreography."""
    if t < 6.2:
        return 1.0, 0.0, 0.0, 0.0, 0.0
    if t < 8.0:
        m1 = _smoothstep((t - 6.2) / 1.8)
        return 1.0 - m1, m1, 0.0, m1, 0.0
    if t < 13.8:
        return 0.0, 1.0, 0.0, 0.0, 0.0
    if t < 15.6:
        m2 = _smoothstep((t - 13.8) / 1.8)
        return 0.0, 1.0 - m2, m2, 0.0, m2
    return 0.0, 0.0, 1.0, 0.0, 0.0


def build_genesis_assets(seed: int = 77) -> GenesisAssets:
    """Precompute 18,000 mathematically coupled 3D targets across 3 acts."""
    rng = np.random.default_rng(seed)
    n = N_PARTICLES

    # Deep-field 3D starfield
    n_stars = 340
    s_u = rng.uniform(-1.0, 1.0, n_stars)
    s_phi = rng.uniform(0.0, 2.0 * math.pi, n_stars)
    s_sr = np.sqrt(1.0 - s_u * s_u)
    stars_dir = np.stack([s_sr * np.cos(s_phi), s_u, s_sr * np.sin(s_phi)], axis=1).astype(np.float32)
    stars_phase = rng.uniform(0.0, 2.0 * math.pi, n_stars).astype(np.float32)
    palette = np.array([[220, 236, 255], [255, 240, 215], [175, 224, 255], [242, 215, 255]], dtype=np.float32)
    stars_col = palette[rng.integers(0, len(palette), n_stars)]

    # ---- ACT I: 3D QUANTUM DNA DOUBLE HELIX ----
    n_sA, n_sB, n_rung = 5400, 5400, 5400
    n_aura = n - n_sA - n_sB - n_rung

    dna_kind = np.empty(n, dtype=np.int8)
    dna_y = np.zeros(n, dtype=np.float32)
    dna_phi = np.zeros(n, dtype=np.float32)
    dna_off_x = np.zeros(n, dtype=np.float32)
    dna_off_y = np.zeros(n, dtype=np.float32)
    dna_off_z = np.zeros(n, dtype=np.float32)
    dna_rung_s = np.zeros(n, dtype=np.float32)
    dna_phase = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)

    # Strand A & Strand B (2.2 helical turns across y in [-2.75, 2.75])
    for idx0, cnt, kind_val, shift in ((0, n_sA, 0, 0.0), (n_sA, n_sB, 1, math.pi)):
        y_s = rng.uniform(-2.75, 2.75, cnt).astype(np.float32)
        phi_s = y_s * 2.52 + shift
        tube_a = rng.uniform(0.0, 2.0 * math.pi, cnt).astype(np.float32)
        tube_r = (0.105 * np.sqrt(rng.random(cnt))).astype(np.float32)
        dna_kind[idx0:idx0 + cnt] = kind_val
        dna_y[idx0:idx0 + cnt] = y_s
        dna_phi[idx0:idx0 + cnt] = phi_s
        dna_off_x[idx0:idx0 + cnt] = tube_r * np.cos(tube_a)
        dna_off_y[idx0:idx0 + cnt] = rng.normal(0.0, 0.015, cnt).astype(np.float32)
        dna_off_z[idx0:idx0 + cnt] = tube_r * np.sin(tube_a)

    # 26 luminous base-pair rungs bridging Strand A <-> Strand B
    r_idx = n_sA + n_sB
    rung_levels = np.linspace(-2.55, 2.55, 26, dtype=np.float32)
    y_r = rung_levels[rng.integers(0, 26, n_rung)]
    # Extra glowing knot near center (s ~ 0) + subtle uniform chord points
    s_r = np.where(
        rng.random(n_rung) < 0.25,
        rng.normal(0.0, 0.09, n_rung).astype(np.float32),
        rng.uniform(-0.96, 0.96, n_rung).astype(np.float32),
    )
    s_r = np.clip(s_r, -0.97, 0.97)
    dna_kind[r_idx:r_idx + n_rung] = 2
    dna_y[r_idx:r_idx + n_rung] = y_r
    dna_phi[r_idx:r_idx + n_rung] = y_r * 2.52
    dna_rung_s[r_idx:r_idx + n_rung] = s_r
    dna_off_x[r_idx:r_idx + n_rung] = rng.normal(0.0, 0.026, n_rung).astype(np.float32)
    dna_off_y[r_idx:r_idx + n_rung] = rng.normal(0.0, 0.026, n_rung).astype(np.float32)
    dna_off_z[r_idx:r_idx + n_rung] = rng.normal(0.0, 0.026, n_rung).astype(np.float32)

    # Quantum stardust aura orbiting DNA
    a_idx = r_idx + n_rung
    dna_kind[a_idx:] = 3
    dna_y[a_idx:] = rng.uniform(-2.9, 2.9, n_aura).astype(np.float32)
    dna_phi[a_idx:] = rng.uniform(0.0, 2.0 * math.pi, n_aura).astype(np.float32)
    dna_rung_s[a_idx:] = rng.uniform(1.35, 2.45, n_aura).astype(np.float32)

    perm_dna = np.argsort(np.mod(dna_phi, 2.0 * math.pi))
    dna_kind = dna_kind[perm_dna]
    dna_y = dna_y[perm_dna]
    dna_phi = dna_phi[perm_dna]
    dna_off_x = dna_off_x[perm_dna]
    dna_off_y = dna_off_y[perm_dna]
    dna_off_z = dna_off_z[perm_dna]
    dna_rung_s = dna_rung_s[perm_dna]
    dna_phase = dna_phase[perm_dna]

    # ---- ACT II: 3D SWIMMING BIOLUMINESCENT JELLYFISH ----
    n_bell, n_arms, n_tent = 8600, 3200, 4800
    n_plank = n - n_bell - n_arms - n_tent

    jf_kind = np.empty(n, dtype=np.int8)
    jf_u = np.zeros(n, dtype=np.float32)
    jf_ang = np.zeros(n, dtype=np.float32)
    jf_is_rib = np.zeros(n, dtype=bool)
    jf_is_rim = np.zeros(n, dtype=bool)
    jf_noise_r = np.zeros(n, dtype=np.float32)
    jf_noise_y = np.zeros(n, dtype=np.float32)
    jf_phase = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)

    # Translucent jellyfish dome bell (ribs + scalloped rim + glow membrane)
    b_role = rng.random(n_bell)
    is_rib = b_role < 0.28
    is_rim = (b_role >= 0.28) & (b_role < 0.54)
    u_b = np.sqrt(rng.uniform(0.01, 0.96, n_bell)).astype(np.float32)
    u_b = np.where(is_rim, rng.uniform(0.935, 1.0, n_bell).astype(np.float32), u_b)
    rib_angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False, dtype=np.float32)
    ang_b = np.where(
        is_rib,
        rib_angles[rng.integers(0, 16, n_bell)] + rng.normal(0.0, 0.018, n_bell).astype(np.float32),
        rng.uniform(0.0, 2.0 * math.pi, n_bell).astype(np.float32),
    )
    jf_kind[:n_bell] = 0
    jf_u[:n_bell] = u_b
    jf_ang[:n_bell] = ang_b
    jf_is_rib[:n_bell] = is_rib
    jf_is_rim[:n_bell] = is_rim
    jf_noise_r[:n_bell] = rng.normal(0.0, 0.016, n_bell).astype(np.float32)
    jf_noise_y[:n_bell] = rng.normal(0.0, 0.016, n_bell).astype(np.float32)

    # 4 ruffled lacy oral arms descending under the bell center
    arm_base = np.linspace(0.0, 2.0 * math.pi, 4, endpoint=False, dtype=np.float32) + 0.4
    s_a = rng.random(n_arms).astype(np.float32)
    ang_a = arm_base[rng.integers(0, 4, n_arms)]
    jf_kind[n_bell:n_bell + n_arms] = 1
    jf_u[n_bell:n_bell + n_arms] = s_a
    jf_ang[n_bell:n_bell + n_arms] = ang_a
    jf_noise_r[n_bell:n_bell + n_arms] = rng.normal(0.0, 0.065, n_arms).astype(np.float32)
    jf_noise_y[n_bell:n_bell + n_arms] = rng.uniform(-1.0, 1.0, n_arms).astype(np.float32)

    # 14 crisp trailing glowing tentacles around bell underside
    t_idx = n_bell + n_arms
    tent_angles = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False, dtype=np.float32)
    s_t = rng.random(n_tent).astype(np.float32)
    ang_t = tent_angles[rng.integers(0, 14, n_tent)]
    jf_kind[t_idx:t_idx + n_tent] = 2
    jf_u[t_idx:t_idx + n_tent] = s_t
    jf_ang[t_idx:t_idx + n_tent] = ang_t
    jf_noise_r[t_idx:t_idx + n_tent] = rng.normal(0.0, 0.018, n_tent).astype(np.float32)
    jf_noise_y[t_idx:t_idx + n_tent] = rng.normal(0.0, 0.018, n_tent).astype(np.float32)

    # Deep-space bioluminescent plankton embers
    p_idx = t_idx + n_tent
    jf_kind[p_idx:] = 3
    jf_u[p_idx:] = rng.uniform(1.6, 3.2, n_plank).astype(np.float32)
    jf_ang[p_idx:] = rng.uniform(0.0, 2.0 * math.pi, n_plank).astype(np.float32)
    jf_noise_y[p_idx:] = rng.uniform(-2.8, 2.6, n_plank).astype(np.float32)

    perm_jf = np.argsort(np.mod(jf_ang, 2.0 * math.pi))
    jf_kind = jf_kind[perm_jf]
    jf_u = jf_u[perm_jf]
    jf_ang = jf_ang[perm_jf]
    jf_is_rib = jf_is_rib[perm_jf]
    jf_is_rim = jf_is_rim[perm_jf]
    jf_noise_r = jf_noise_r[perm_jf]
    jf_noise_y = jf_noise_y[perm_jf]
    jf_phase = jf_phase[perm_jf]

    # ---- ACT III: 3D SATURN & CRYSTAL CASSINI RINGS ----
    n_planet, n_rings = 6400, 10200
    n_moons = n - n_planet - n_rings

    sat_kind = np.empty(n, dtype=np.int8)
    sat_r = np.zeros(n, dtype=np.float32)
    sat_ang = np.zeros(n, dtype=np.float32)
    sat_y = np.zeros(n, dtype=np.float32)
    sat_speed = np.zeros(n, dtype=np.float32)
    sat_band_k = np.zeros(n, dtype=np.float32)
    sat_m_off = np.zeros((n, 3), dtype=np.float32)
    sat_phase = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)

    # Oblate banded gas planet sphere
    u_sp = rng.uniform(-1.0, 1.0, n_planet).astype(np.float32)
    sr_sp = np.sqrt(1.0 - u_sp * u_sp).astype(np.float32)
    ang_sp = rng.uniform(0.0, 2.0 * math.pi, n_planet).astype(np.float32)
    sat_kind[:n_planet] = 0
    sat_r[:n_planet] = R_SAT * sr_sp
    sat_ang[:n_planet] = ang_sp
    sat_y[:n_planet] = R_SAT * 0.90 * u_sp
    sat_speed[:n_planet] = 0.24
    sat_band_k[:n_planet] = u_sp

    # Multi-zone crystalline rings with sharp dark Cassini Division (2.52..2.74 empty!)
    zone_u = rng.random(n_rings)
    r_rg = np.empty(n_rings, dtype=np.float32)
    z_tag = np.empty(n_rings, dtype=np.float32)
    # 12% C-ring, 48% B-ring, 36% A-ring, 4% outer F-ring
    m_c = zone_u < 0.12
    m_b = (zone_u >= 0.12) & (zone_u < 0.60)
    m_a = (zone_u >= 0.60) & (zone_u < 0.96)
    m_f = zone_u >= 0.96
    r_rg = np.where(m_c, rng.uniform(1.54, 1.85, n_rings), r_rg)
    r_rg = np.where(m_b, rng.uniform(1.85, 2.52, n_rings), r_rg)
    # Subtle concentric ringlets inside A-ring avoiding narrow Encke gap around 3.16
    r_a = rng.uniform(2.74, 3.36, n_rings)
    r_a = np.where((r_a > 3.14) & (r_a < 3.19), r_a + 0.06, r_a)
    r_rg = np.where(m_a, r_a, r_rg)
    r_rg = np.where(m_f, rng.uniform(3.45, 3.51, n_rings), r_rg)
    r_rg = r_rg.astype(np.float32)

    z_tag = np.where(m_c, 0.0, np.where(m_b, 1.0, np.where(m_a, 2.0, 3.0))).astype(np.float32)
    sat_kind[n_planet:n_planet + n_rings] = 1
    sat_r[n_planet:n_planet + n_rings] = r_rg
    sat_ang[n_planet:n_planet + n_rings] = rng.uniform(0.0, 2.0 * math.pi, n_rings).astype(np.float32)
    sat_y[n_planet:n_planet + n_rings] = rng.normal(0.0, 0.015, n_rings).astype(np.float32)
    sat_speed[n_planet:n_planet + n_rings] = (2.4 / (r_rg ** 1.35)).astype(np.float32)
    sat_band_k[n_planet:n_planet + n_rings] = z_tag

    # Two orbiting crystal moons (Titan & Enceladus) + outer stardust
    m_idx = n_planet + n_rings
    n_titan, n_enc = 480, 320
    n_sdust = n_moons - n_titan - n_enc

    def _fill_moon(start: int, count: int, orb_r: float, orb_ang: float, moon_rad: float, speed: float, tag: float) -> None:
        mu = rng.uniform(-1.0, 1.0, count).astype(np.float32)
        msr = np.sqrt(1.0 - mu * mu).astype(np.float32)
        ma = rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32)
        sat_kind[start:start + count] = 2
        sat_r[start:start + count] = orb_r
        sat_ang[start:start + count] = orb_ang
        sat_y[start:start + count] = 0.0
        sat_speed[start:start + count] = speed
        sat_band_k[start:start + count] = tag
        sat_m_off[start:start + count, 0] = moon_rad * msr * np.cos(ma)
        sat_m_off[start:start + count, 1] = moon_rad * mu
        sat_m_off[start:start + count, 2] = moon_rad * msr * np.sin(ma)

    _fill_moon(m_idx, n_titan, 3.74, 0.65, 0.145, 0.42, 1.0)
    _fill_moon(m_idx + n_titan, n_enc, 2.63, 3.75, 0.085, 0.68, 2.0)

    d_idx = m_idx + n_titan + n_enc
    sat_kind[d_idx:] = 2
    sat_r[d_idx:] = rng.uniform(3.45, 4.35, n_sdust).astype(np.float32)
    sat_ang[d_idx:] = rng.uniform(0.0, 2.0 * math.pi, n_sdust).astype(np.float32)
    sat_y[d_idx:] = rng.normal(0.0, 0.16, n_sdust).astype(np.float32)
    sat_speed[d_idx:] = 0.28
    sat_band_k[d_idx:] = 0.0

    perm_sat = np.argsort(np.mod(sat_ang, 2.0 * math.pi))
    sat_kind = sat_kind[perm_sat]
    sat_r = sat_r[perm_sat]
    sat_ang = sat_ang[perm_sat]
    sat_y = sat_y[perm_sat]
    sat_speed = sat_speed[perm_sat]
    sat_band_k = sat_band_k[perm_sat]
    sat_m_off = sat_m_off[perm_sat]
    sat_phase = sat_phase[perm_sat]

    return GenesisAssets(
        stars_dir=stars_dir,
        stars_col=stars_col,
        stars_phase=stars_phase,
        dna_kind=dna_kind,
        dna_y=dna_y,
        dna_phi=dna_phi,
        dna_off_x=dna_off_x,
        dna_off_y=dna_off_y,
        dna_off_z=dna_off_z,
        dna_rung_s=dna_rung_s,
        dna_phase=dna_phase,
        jf_kind=jf_kind,
        jf_u=jf_u,
        jf_ang=jf_ang,
        jf_is_rib=jf_is_rib,
        jf_is_rim=jf_is_rim,
        jf_noise_r=jf_noise_r,
        jf_noise_y=jf_noise_y,
        jf_phase=jf_phase,
        sat_kind=sat_kind,
        sat_r=sat_r,
        sat_ang=sat_ang,
        sat_y=sat_y,
        sat_speed=sat_speed,
        sat_band_k=sat_band_k,
        sat_m_off=sat_m_off,
        sat_phase=sat_phase,
        p_seed=rng.uniform(0.0, 1.0, n).astype(np.float32),
    )


def _camera_params(t: float) -> tuple[float, float, float]:
    """Continuous 21-second cinema camera path (yaw, pitch, cam_dist)."""
    if t < 6.2:
        u = t / 6.2
        return 0.25 + 0.85 * u, 0.14 * math.sin(u * math.pi), 9.4 - 0.45 * u
    if t < 8.0:
        m = _smoothstep((t - 6.2) / 1.8)
        return 1.10 + 1.90 * m, 0.14 * math.sin(m * math.pi), 8.95 + 0.85 * m
    if t < 13.8:
        u = (t - 8.0) / 5.8
        return 3.00 + 0.70 * math.sin(u * math.pi) - 0.20 * u, 0.10 - 0.16 * math.sin(u * math.pi), 9.5 - 0.40 * math.sin(u * math.pi)
    if t < 15.6:
        m = _smoothstep((t - 13.8) / 1.8)
        return 3.50 + 1.65 * m, 0.10 + 0.22 * m, 9.1 + 0.8 * m
    u = min(1.0, (t - 15.6) / 5.4)
    return 5.15 + 0.85 * u, 0.32 + 0.22 * _smoothstep(u), 9.8 - 0.65 * _smoothstep(u)


def _eval_scene_points(
    assets: GenesisAssets,
    theme: dict[str, object],
    t: float,
    yaw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate coupled 3D world positions and RGB radiance across all 3 acts."""
    w_dna, w_jf, w_sat, m1, m2 = _act_weights(t)
    px = np.zeros(N_PARTICLES, dtype=np.float32)
    py = np.zeros(N_PARTICLES, dtype=np.float32)
    pz = np.zeros(N_PARTICLES, dtype=np.float32)
    col = np.zeros((N_PARTICLES, 3), dtype=np.float32)

    # ---- ACT I: 3D QUANTUM DNA DOUBLE HELIX ----
    if w_dna > 0.001:
        phi = assets.dna_phi + t * 0.72
        r_dna = 1.04
        ax = r_dna * np.cos(phi)
        az = r_dna * np.sin(phi)

        is_sA = assets.dna_kind == 0
        is_sB = assets.dna_kind == 1
        is_rung = assets.dna_kind == 2
        is_aura = assets.dna_kind == 3

        # Base-pair chord interpolation s in [-1, 1]
        dx = np.where(is_rung, assets.dna_rung_s * ax, ax) + assets.dna_off_x
        dz = np.where(is_rung, assets.dna_rung_s * az, az) + assets.dna_off_z
        dy = assets.dna_y + assets.dna_off_y

        # Orbiting quantum aura particles
        au_a = assets.dna_phi + t * 0.48
        au_r = assets.dna_rung_s
        dx = np.where(is_aura, au_r * np.cos(au_a), dx)
        dz = np.where(is_aura, au_r * np.sin(au_a), dz)

        # Graceful 22-degree diagonal tilt in Z so DNA slashes dynamically across frame
        tilt = 0.36
        ct, st = math.cos(tilt), math.sin(tilt)
        tx = dx * ct - dy * st
        ty = dx * st + dy * ct
        tz = dz

        # Opening bottom-to-top luminous unzip + ascending golden bio-energy pulse
        unzip_y = -3.1 + 6.4 * _smoothstep(min(1.0, t / 1.35))
        unzip_vis = np.clip((unzip_y - assets.dna_y) / 0.55, 0.0, 1.0)
        pulse_y = -3.0 + ((t * 2.4) % 6.0)
        energy = np.exp(-((assets.dna_y - pulse_y) / 0.45) ** 2)

        c_a = np.array(theme["dna_a"], dtype=np.float32)
        c_b = np.array(theme["dna_b"], dtype=np.float32)
        c_rg = np.array(theme["dna_rung"], dtype=np.float32)
        c_au = np.array(theme["dna_aura"], dtype=np.float32)

        dc = np.where(is_sA[:, None], c_a, np.where(is_sB[:, None], c_b, np.where(is_rung[:, None], c_rg, c_au)))
        # Highlight rungs smoothly cyan->gold->magenta across chord + boost with bio-energy pulse
        knot = np.exp(-(assets.dna_rung_s / 0.25) ** 2)[:, None]
        dc = np.where(is_rung[:, None], dc * (0.72 + 0.55 * knot), dc)
        twk = (0.72 + 0.28 * np.sin(t * 4.5 + assets.dna_phase))[:, None]
        dc = np.clip(dc * (1.0 + 0.65 * energy[:, None]) * unzip_vis[:, None] * twk, 0.0, 255.0)

        px += w_dna * tx
        py += w_dna * ty
        pz += w_dna * tz
        col += w_dna * dc

    # ---- ACT II: 3D SWIMMING BIOLUMINESCENT JELLYFISH ----
    if w_jf > 0.001:
        pulse = math.sin(t * 3.1)
        swim_y = 0.26 * math.sin(t * 3.1 - 0.75)

        is_bell = assets.jf_kind == 0
        is_arm = assets.jf_kind == 1
        is_tent = assets.jf_kind == 2
        is_plank = assets.jf_kind == 3

        # Translucent breathing bell dome
        u = assets.jf_u
        bell_rad = (1.66 * (1.0 + 0.14 * pulse * (u ** 1.2)) * np.sin(u * 0.58 * math.pi)
                    * (1.0 + 0.08 * np.sin(16.0 * assets.jf_ang) * (u ** 3))) + assets.jf_noise_r
        bell_y = (0.58 + swim_y + 1.44 * (1.0 - 0.10 * pulse) * np.cos(u * 0.58 * math.pi)
                  - 0.16 * (u ** 4)) + assets.jf_noise_y

        # 4 ruffled lacy oral arms descending centrally
        arm_s = assets.jf_u
        arm_wave = 0.24 * (arm_s ** 1.25) * np.sin(t * 3.1 - 3.6 * arm_s + assets.jf_ang)
        arm_r = (0.20 + 0.16 * np.sin(arm_s * 14.0 + assets.jf_ang - t * 3.1)) * (1.0 - 0.35 * arm_s) + arm_wave
        arm_ang_eff = assets.jf_ang + 0.55 * arm_s * np.sin(t * 1.4 + assets.jf_ang)
        arm_y = 0.62 + swim_y - 2.65 * arm_s + assets.jf_noise_r

        # 14 crisp sinuous trailing tentacles anchored at bell underside
        tent_s = assets.jf_u
        tent_base_r = 1.24 * (1.0 + 0.14 * pulse)
        tent_sway = 0.36 * (tent_s ** 1.15) * np.sin(t * 3.1 - 4.2 * tent_s + assets.jf_ang)
        tent_r = tent_base_r * (1.0 - 0.22 * tent_s) + tent_sway + assets.jf_noise_r
        tent_ang_eff = assets.jf_ang + 0.22 * np.sin(t * 2.2 - 3.5 * tent_s)
        tent_y = 0.46 + swim_y - 3.00 * tent_s + assets.jf_noise_y

        # Deep-space bioluminescent plankton
        pl_y = (assets.jf_noise_y - t * 0.42 + 2.8) % 5.4 - 2.8
        pl_ang = assets.jf_ang + t * 0.25

        rad_f = np.where(is_bell, bell_rad, np.where(is_arm, arm_r, np.where(is_tent, tent_r, assets.jf_u)))
        ang_f = np.where(is_bell, assets.jf_ang, np.where(is_arm, arm_ang_eff, np.where(is_tent, tent_ang_eff, pl_ang)))
        jx = rad_f * np.cos(ang_f)
        jz = rad_f * np.sin(ang_f)
        jy = np.where(is_bell, bell_y, np.where(is_arm, arm_y, np.where(is_tent, tent_y, pl_y)))

        # Gentle buoyant banking tilt while swimming
        bank = 0.14 * math.sin(t * 1.35)
        cb, sb = math.cos(bank), math.sin(bank)
        jx_b = jx * cb - jy * sb
        jy_b = jx * sb + jy * cb

        c_bell = np.array(theme["jf_bell"], dtype=np.float32)
        c_rim = np.array(theme["jf_rim"], dtype=np.float32)
        c_rib = np.array(theme["jf_rib"], dtype=np.float32)
        c_arm = np.array(theme["jf_arm"], dtype=np.float32)
        c_tent = np.array(theme["jf_tent"], dtype=np.float32)
        c_dust = np.array(theme["jf_dust"], dtype=np.float32)

        bell_c = c_bell * (1.0 - u[:, None] * 0.72) + c_rim * (u[:, None] * 0.85)
        bell_c = np.where(assets.jf_is_rib[:, None], 0.35 * bell_c + 0.80 * c_rib, bell_c)
        bell_c = np.where(assets.jf_is_rim[:, None], 0.30 * c_rim + 0.82 * c_rib, bell_c)
        tent_c = c_tent * (1.0 - 0.50 * tent_s[:, None]) + c_rim * (0.45 * tent_s[:, None])

        twk_j = (0.68 + 0.32 * np.sin(t * 5.2 + assets.jf_phase))[:, None]
        jc = np.where(is_bell[:, None], bell_c, np.where(is_arm[:, None], c_arm, np.where(is_tent[:, None], tent_c, c_dust)))
        jc = np.clip(jc * twk_j, 0.0, 255.0)

        px += w_jf * jx_b
        py += w_jf * jy_b
        pz += w_jf * jz
        col += w_jf * jc

    # ---- ACT III: 3D SATURN & CRYSTAL CASSINI RINGS ----
    if w_sat > 0.001:
        ang_s = assets.sat_ang + t * assets.sat_speed
        sx_0 = assets.sat_r * np.cos(ang_s) + assets.sat_m_off[:, 0]
        sz_0 = assets.sat_r * np.sin(ang_s) + assets.sat_m_off[:, 2]
        sy_0 = assets.sat_y + assets.sat_m_off[:, 1]

        # Saturn's iconic 26.7-degree axial tilt
        tz_a, tx_a = 0.34, 0.22
        ctz, stz = math.cos(tz_a), math.sin(tz_a)
        ctx, stx = math.cos(tx_a), math.sin(tx_a)
        sx_1 = sx_0 * ctz - sy_0 * stz
        sy_1 = sx_0 * stz + sy_0 * ctz
        sy_2 = sy_1 * ctx - sz_0 * stx
        sz_2 = sy_1 * stx + sz_0 * ctx

        is_planet = assets.sat_kind == 0
        is_ring = assets.sat_kind == 1
        is_moon = assets.sat_kind == 2

        c_sl = np.array(theme["sat_light"], dtype=np.float32)
        c_sb = np.array(theme["sat_band"], dtype=np.float32)
        c_sd = np.array(theme["sat_deep"], dtype=np.float32)
        c_ri = np.array(theme["ring_in"], dtype=np.float32)
        c_rb = np.array(theme["ring_b"], dtype=np.float32)
        c_ra = np.array(theme["ring_a"], dtype=np.float32)
        c_mn = np.array(theme["sat_moon"], dtype=np.float32)

        # Latitude storm bands + sun-side limb lighting
        lat = assets.sat_band_k
        band_mix = np.clip(0.5 + 0.34 * np.sin(lat * 10.5) + 0.18 * np.cos(lat * 22.0), 0.0, 1.0)[:, None]
        polar_mix = np.clip((np.abs(lat) - 0.62) / 0.38, 0.0, 1.0)[:, None]
        p_col = c_sb * (1.0 - band_mix) + c_sl * band_mix
        p_col = p_col * (1.0 - 0.72 * polar_mix) + c_sd * (0.85 * polar_mix)
        # Subtle solar directional shading aligned with camera yaw
        sun_k = np.clip(0.62 + 0.45 * np.cos(ang_s + yaw - 0.6), 0.25, 1.15)[:, None]
        p_col *= sun_k

        # Multi-zone crystalline ring shimmer
        zone = assets.sat_band_k
        r_col = np.where(zone[:, None] < 0.5, c_ri * 0.68, np.where(zone[:, None] < 1.5, c_rb, np.where(zone[:, None] < 2.5, c_ra, c_mn)))
        ring_twk = (0.76 + 0.24 * np.sin(t * 5.0 + assets.sat_phase))[:, None]
        m_col = np.where((assets.sat_band_k > 0.5)[:, None], c_mn * 1.15, c_ra * 0.55)

        sc = np.where(is_planet[:, None], p_col, np.where(is_ring[:, None], r_col * ring_twk, m_col * ring_twk))
        sc = np.clip(sc, 0.0, 255.0)

        px += w_sat * sx_1
        py += w_sat * sy_2
        pz += w_sat * sz_2
        col += w_sat * sc

    # ---- Superstring 3D Helical Swirl during Morph Transitions ----
    swirl = math.sin(math.pi * max(m1, m2))
    if swirl > 0.002:
        rad_xz = np.sqrt(px * px + pz * pz) + 1e-4
        swirl_ang = swirl * (2.5 + 1.9 / (rad_xz + 0.55))
        cs = np.cos(swirl_ang)
        sn = np.sin(swirl_ang)
        sx_n = (px * cs - pz * sn) * (1.0 + 0.44 * swirl)
        sz_n = (px * sn + pz * cs) * (1.0 + 0.44 * swirl)
        sy_n = py * (1.0 + 0.26 * swirl) + 0.34 * swirl * np.sin(assets.p_seed * 12.0 + t * 4.2)
        px, py, pz = sx_n, sy_n, sz_n
        col = np.clip(col * (1.0 + 0.42 * swirl), 0.0, 255.0)

    return px, py, pz, col


def _render_cloud(
    assets: GenesisAssets,
    theme: dict[str, object],
    t: float,
    yaw: float,
    pitch: float,
    cam_dist: float,
    hdr_acc: np.ndarray,
    sharp_buf: np.ndarray,
    weight: float,
    draw_sharp: bool,
) -> float:
    """Project 18,000 3D particles into half-res HDR accumulator and 2K spark buffer."""
    px, py, pz, col = _eval_scene_points(assets, theme, t, yaw)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    x1 = px * cy + pz * sy
    z1 = -px * sy + pz * cy
    y_cam = py * cp + z1 * sp
    z_cam = -py * sp + z1 * cp

    depth = cam_dist + z_cam
    valid = depth > 1.5
    _, _, w_sat, _, _ = _act_weights(t)
    sat_px_r = R_SAT * FOV / cam_dist

    inv_z = FOV / np.maximum(1.5, depth)
    sx = np.rint(W * 0.5 + x1 * inv_z).astype(np.int32)
    sy_s = np.rint(H * 0.5 - y_cam * inv_z).astype(np.int32)

    # Occlude back-side rings/moons hidden behind Saturn's opaque oblate sphere
    if w_sat > 0.45:
        d2_sat = (sx - W * 0.5) ** 2 + ((sy_s - H * 0.5) / 0.92) ** 2
        behind_sat = (z_cam > 0.18) & (d2_sat < (sat_px_r * 0.96) ** 2) & (assets.sat_kind != 0)
        valid &= ~behind_sat

    in_bounds = valid & (sx >= 2) & (sx < W - 2) & (sy_s >= 2) & (sy_s < H - 2)
    sx_v = sx[in_bounds]
    sy_v = sy_s[in_bounds]
    c_v = col[in_bounds] * weight

    hx = sx_v >> 1
    hy = sy_v >> 1
    flat = hy * RW + hx
    total_px = RH * RW
    for ch in range(3):
        hdr_acc[:, :, ch] += np.bincount(flat, weights=c_v[:, ch], minlength=total_px).reshape(RH, RW)

    if draw_sharp:
        c_u8 = np.clip(c_v, 0, 255).astype(np.uint8)
        sharp_buf[sx_v, sy_v] = np.maximum(sharp_buf[sx_v, sy_v], c_u8)
        near = inv_z[in_bounds] > (FOV / cam_dist) * 1.07
        if np.any(near):
            nx, ny = sx_v[near], sy_v[near]
            nc = c_u8[near] // 2
            sharp_buf[nx + 1, ny] = np.maximum(sharp_buf[nx + 1, ny], nc)
            sharp_buf[nx - 1, ny] = np.maximum(sharp_buf[nx - 1, ny], nc)
            sharp_buf[nx, ny + 1] = np.maximum(sharp_buf[nx, ny + 1], nc)
            sharp_buf[nx, ny - 1] = np.maximum(sharp_buf[nx, ny - 1], nc)

    return sat_px_r


def draw_genesis_frame(screen: pygame.Surface, assets: GenesisAssets, theme_idx: int, t: float) -> None:
    """Render one 2K frame (1440x1420) of Quantum Genesis 3D."""
    theme = THEMES[theme_idx]
    screen.fill(BG)

    yaw, pitch, cam_dist = _camera_params(t)
    _, _, w_sat, m1, m2 = _act_weights(t)
    swirl = math.sin(math.pi * max(m1, m2))
    sat_px_r = R_SAT * FOV / cam_dist

    # 1. Deep-field parallax starfield
    cy, sy = math.cos(yaw * 0.42), math.sin(yaw * 0.42)
    cp, sp = math.cos(pitch * 0.42), math.sin(pitch * 0.42)
    sd = assets.stars_dir
    sx1 = sd[:, 0] * cy + sd[:, 2] * sy
    sz1 = -sd[:, 0] * sy + sd[:, 2] * cy
    sy_c = sd[:, 1] * cp + sz1 * sp
    sz_c = -sd[:, 1] * sp + sz1 * cp
    vis_s = sz_c > 0.05
    if np.any(vis_s):
        inv_s = FOV / np.maximum(0.25, sz_c[vis_s] * 1.05)
        stx = W * 0.5 + sx1[vis_s] * inv_s
        sty = H * 0.5 - sy_c[vis_s] * inv_s
        tw = 0.52 + 0.48 * np.sin(t * 2.8 + assets.stars_phase[vis_s])
        scols = np.clip(assets.stars_col[vis_s] * tw[:, None], 0.0, 255.0)
        for i in range(len(stx)):
            px_i, py_i = int(stx[i]), int(sty[i])
            if not (2 <= px_i < W - 2 and 2 <= py_i < H - 2):
                continue
            if w_sat > 0.45 and ((px_i - W * 0.5) ** 2 + ((py_i - H * 0.5) / 0.92) ** 2) < (sat_px_r * 0.96) ** 2:
                continue
            screen.set_at((px_i, py_i), (int(scols[i, 0]), int(scols[i, 1]), int(scols[i, 2])))

    # Subtle dark Saturn planet core occluding background aura
    if w_sat > 0.45:
        pygame.draw.ellipse(
            screen,
            (4, 3, 10),
            pygame.Rect(
                int(W * 0.5 - sat_px_r * 0.95),
                int(H * 0.5 - sat_px_r * 0.88),
                int(sat_px_r * 1.90),
                int(sat_px_r * 1.76),
            ),
        )

    # 2. Hybrid Dual-Layer HDR Accumulation + Razor-Sharp 2K Spark Splat
    hdr_acc = np.zeros((RH, RW, 3), dtype=np.float32)
    sharp_buf = np.zeros((W, H, 3), dtype=np.uint8)

    if swirl > 0.08:
        _render_cloud(assets, theme, max(0.0, t - 0.045), yaw - 0.04, pitch, cam_dist, hdr_acc, sharp_buf, 0.42 * swirl, False)
        _render_cloud(assets, theme, max(0.0, t - 0.090), yaw - 0.08, pitch, cam_dist, hdr_acc, sharp_buf, 0.20 * swirl, False)

    _render_cloud(assets, theme, t, yaw, pitch, cam_dist, hdr_acc, sharp_buf, 1.0, True)

    hdr_u8 = np.clip(255.0 * (1.0 - np.exp(-hdr_acc / 205.0)), 0, 255).astype(np.uint8)
    hdr_surf = pygame.image.frombuffer(hdr_u8.tobytes(), (RW, RH), "RGB")
    vol_glow = pygame.transform.smoothscale(hdr_surf, (W, H))

    sharp_surf = pygame.surfarray.make_surface(sharp_buf)

    # 3. Optical Cinema Post-Processing (Tight Bloom + Wide Aura + Anamorphic Flare)
    bloom_tight = pygame.transform.smoothscale(pygame.transform.smoothscale(sharp_surf, (W // 4, H // 4)), (W, H))
    bloom_wide = pygame.transform.smoothscale(pygame.transform.smoothscale(hdr_surf, (W // 8, H // 8)), (W, H))

    screen.blit(bloom_wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(vol_glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(bloom_tight, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(sharp_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    # Subtle horizontal cinema anamorphic lens flare (opaque 24-bit additive)
    flare_k = 0.18 + 0.36 * swirl + 0.08 * w_sat
    flare_strip = pygame.transform.smoothscale(hdr_surf, (max(8, W // 26), max(8, H // 5)))
    flare_full = pygame.transform.smoothscale(flare_strip, (W, H))
    f_tint = tuple(min(255, int(c * flare_k)) for c in theme["flare"])
    flare_full.fill(f_tint, special_flags=pygame.BLEND_RGB_MULT)
    screen.blit(flare_full, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def act_label(t: float) -> str:
    if t < 6.8:
        return "Act I: Quantum DNA"
    if t < 14.4:
        return "Act II: Deep Jellyfish"
    return "Act III: Saturn Rings"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantum Genesis 3D 2K preview.")
    parser.add_argument("--theme", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--frames", type=int, default=None)
    args = parser.parse_args(argv)

    pygame.init()
    try:
        win_w, win_h = 820, 808
        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("Quantum Genesis 3D (2K)")
        canvas = pygame.Surface((W, H))
        assets = build_genesis_assets()

        theme_idx = args.theme
        elapsed, paused = 0.0, False
        clock = pygame.time.Clock()
        last = time.monotonic()
        frames = 0
        running = True
        while running:
            now = time.monotonic()
            dt = min(0.08, now - last)
            last = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_r:
                        elapsed = 0.0
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_c:
                        theme_idx = (theme_idx + 1) % len(THEMES)
                    elif event.key == pygame.K_1:
                        elapsed = 2.2
                    elif event.key == pygame.K_2:
                        elapsed = 10.2
                    elif event.key == pygame.K_3:
                        elapsed = 18.2
            if not paused:
                elapsed = (elapsed + dt) % CYCLE_SEC
            draw_genesis_frame(canvas, assets, theme_idx, elapsed)
            screen.blit(pygame.transform.smoothscale(canvas, (win_w, win_h)), (0, 0))
            pygame.display.flip()
            frames += 1
            if args.frames is not None and frames >= args.frames:
                break
            clock.tick(FPS)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
