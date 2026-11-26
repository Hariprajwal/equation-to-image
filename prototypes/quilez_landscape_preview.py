"""
Vectorized PyTorch CPU Renderer for Inigo Quilez-Style Procedural Math Landscape
================================================================================
Mirrors the core mathematical stages from Quilez's video (BFld4EBO2RE) and
`prototypes/quilez_landscape.glsl`:
  - Piecewise C1 cubic-Hermite value noise tiles
  - 7-octave fBm with Pythagorean (3, 4, 5) rotation matrix + chain-rule cliff sculpting
  - Analytical surface derivatives & normals
  - Soft shadow ray ratio R(t) = min(k * d(t) / t)
  - Domain-tiled ellipsoid tree SDFs with 2:1 normal blending & multi-species tinting
  - 3-channel Beer-Lambert atmospheric scattering
  - Low-pass gradient volumetric clouds + grazing Fresnel highlights + 20th-root vignette

Run:
    python prototypes/quilez_landscape_preview.py --out outputs/quilez_landscape_math.png --width 640 --height 360
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image


def hash21(px: torch.Tensor, pz: torch.Tensor) -> torch.Tensor:
    fx = torch.remainder(px / np.pi, 1.0) * 50.0
    fz = torch.remainder(pz / np.pi, 1.0) * 50.0
    return torch.remainder(fx * fz * (fx + fz), 1.0)


def hash31(px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor) -> torch.Tensor:
    px = torch.remainder(px * 0.1031, 1.0)
    py = torch.remainder(py * 0.1031, 1.0)
    pz = torch.remainder(pz * 0.1031, 1.0)
    dot = px * (py + 33.33) + py * (pz + 33.33) + pz * (px + 33.33)
    px = px + dot
    py = py + dot
    pz = pz + dot
    return torch.remainder((px + py) * pz, 1.0)


def noise2d_deriv(px: torch.Tensor, pz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ix = torch.floor(px)
    iz = torch.floor(pz)
    fx = px - ix
    fz = pz - iz

    ux = fx * fx * (3.0 - 2.0 * fx)
    uz = fz * fz * (3.0 - 2.0 * fz)
    dux = 6.0 * fx * (1.0 - fx)
    duz = 6.0 * fz * (1.0 - fz)

    a = hash21(ix, iz)
    b = hash21(ix + 1.0, iz)
    c = hash21(ix, iz + 1.0)
    d = hash21(ix + 1.0, iz + 1.0)

    k0 = a
    k1 = b - a
    k2 = c - a
    k3 = a - b - c + d

    val = k0 + k1 * ux + k2 * uz + k3 * ux * uz
    gx = dux * (k1 + k3 * uz)
    gz = duz * (k2 + k3 * ux)
    return val, gx, gz


def noise3d(px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor) -> torch.Tensor:
    ix, iy, iz = torch.floor(px), torch.floor(py), torch.floor(pz)
    fx, fy, fz = px - ix, py - iy, pz - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    def mix(a, b, t):
        return a + (b - a) * t

    n000 = hash31(ix, iy, iz)
    n100 = hash31(ix + 1, iy, iz)
    n010 = hash31(ix, iy + 1, iz)
    n110 = hash31(ix + 1, iy + 1, iz)
    n001 = hash31(ix, iy, iz + 1)
    n101 = hash31(ix + 1, iy, iz + 1)
    n011 = hash31(ix, iy + 1, iz + 1)
    n111 = hash31(ix + 1, iy + 1, iz + 1)

    nx00 = mix(n000, n100, ux)
    nx10 = mix(n010, n110, ux)
    nx01 = mix(n001, n101, ux)
    nx11 = mix(n011, n111, ux)
    return mix(mix(nx00, nx10, uy), mix(nx01, nx11, uy), uz)


def fbm_terrain(x: torch.Tensor, z: torch.Tensor, octaves: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = torch.zeros_like(x)
    gx_acc = torch.zeros_like(x)
    gz_acc = torch.zeros_like(x)

    px = x / 18.0
    pz = z / 18.0
    amp = 0.5
    # Track 2x2 cumulative transform M for exact chain-rule gradient projection
    m00, m01 = torch.ones_like(x), torch.zeros_like(x)
    m10, m11 = torch.zeros_like(x), torch.ones_like(x)

    for _ in range(octaves):
        val, gx, gz = noise2d_deriv(px, pz)
        h = h + amp * (val - 0.5)
        # grad += amp * M^T * g / 18
        gx_acc = gx_acc + amp * (m00 * gx + m10 * gz) / 18.0
        gz_acc = gz_acc + amp * (m01 * gx + m11 * gz) / 18.0

        # Apply 2 * R_(3,4,5) where R = [[0.8, -0.6], [0.6, 0.8]]
        nx = 2.0 * (0.8 * px - 0.6 * pz)
        nz = 2.0 * (0.6 * px + 0.8 * pz)
        px, pz = nx, nz

        nm00 = 2.0 * (0.8 * m00 - 0.6 * m10)
        nm01 = 2.0 * (0.8 * m01 - 0.6 * m11)
        nm10 = 2.0 * (0.6 * m00 + 0.8 * m10)
        nm11 = 2.0 * (0.6 * m01 + 0.8 * m11)
        m00, m01, m10, m11 = nm00, nm01, nm10, nm11
        amp *= 0.5

    height = 14.0 * h
    dh_dx = 14.0 * gx_acc
    dh_dz = 14.0 * gz_acc

    # Cliff sculpting + analytical chain-rule derivative
    cliff_thresh = 1.6
    cliff_width = 1.2
    s = torch.clamp((height - cliff_thresh) / cliff_width, 0.0, 1.0)
    smooth_s = s * s * (3.0 - 2.0 * s)
    d_smooth_s = (6.0 * s * (1.0 - s)) / cliff_width
    cliff_lift = 3.2

    dh_dx = dh_dx * (1.0 + cliff_lift * d_smooth_s)
    dh_dz = dh_dz * (1.0 + cliff_lift * d_smooth_s)
    height = height + cliff_lift * smooth_s
    return height, dh_dx, dh_dz


def tree_field_sdf(px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor, terr_h: torch.Tensor) -> torch.Tensor:
    cell = 1.35
    ix = torch.floor(px / cell)
    iz = torch.floor(pz / cell)
    rx = hash21(ix + 13.7, iz + 13.7)
    rz = hash21(ix + 91.3, iz + 91.3)
    cx = (ix + 0.5 + 0.35 * (rx - 0.5)) * cell
    cz = (iz + 0.5 + 0.35 * (rz - 0.5)) * cell

    base_h, _, _ = fbm_terrain(cx, cz, octaves=4)
    h_scale = 0.55 + 0.55 * hash21(ix + 207.1, iz + 207.1)
    w_scale = 0.42 + 0.22 * hash21(ix + 55.9, iz + 55.9)

    lx = px - cx
    ly = py - (base_h + 0.55 * h_scale)
    lz = pz - cz

    k0 = torch.sqrt((lx / w_scale) ** 2 + (ly / h_scale) ** 2 + (lz / w_scale) ** 2 + 1e-8)
    k1 = torch.sqrt((lx / (w_scale ** 2)) ** 2 + (ly / (h_scale ** 2)) ** 2 + (lz / (w_scale ** 2)) ** 2 + 1e-8)
    d = k0 * (k0 - 1.0) / torch.clamp(k1, min=1e-4)

    canopy = noise3d(px * 3.8, py * 3.8, pz * 3.8)
    d = d + 0.16 * canopy * canopy
    return torch.maximum(d, -(py - terr_h + 0.25))


def smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@torch.no_grad()
def render_quilez_landscape(width: int = 640, height: int = 360) -> Image.Image:
    t0 = time.perf_counter()
    # Camera basis
    ro = torch.tensor([0.0, 4.8, -12.0])
    ta = torch.tensor([1.2, 2.6, 8.0])
    ww = ta - ro
    ww = ww / torch.linalg.norm(ww)
    up = torch.tensor([0.0, 1.0, 0.0])
    uu = torch.cross(ww, up, dim=0)
    uu = uu / torch.linalg.norm(uu)
    vv = torch.cross(uu, ww, dim=0)

    ys = torch.linspace(height - 0.5, 0.5, height)
    xs = torch.linspace(0.5, width - 0.5, width)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    uv_x = (gx - 0.5 * width) / height
    uv_y = (gy - 0.5 * height) / height

    rd_x = uv_x * uu[0] + uv_y * vv[0] + 1.45 * ww[0]
    rd_y = uv_x * uu[1] + uv_y * vv[1] + 1.45 * ww[1]
    rd_z = uv_x * uu[2] + uv_y * vv[2] + 1.45 * ww[2]
    norm = torch.sqrt(rd_x**2 + rd_y**2 + rd_z**2)
    rd_x, rd_y, rd_z = rd_x / norm, rd_y / norm, rd_z / norm

    sun = torch.tensor([-0.72, 0.36, 0.59])
    sun = sun / torch.linalg.norm(sun)

    # Sky + clouds
    sky_r = 0.32 - torch.clamp(rd_y, min=0.0) * 0.18
    sky_g = 0.56 - torch.clamp(rd_y, min=0.0) * 0.24
    sky_b = 0.88 - torch.clamp(rd_y, min=0.0) * 0.14
    horizon_mix = torch.exp(-8.0 * torch.clamp(rd_y, min=0.0))
    sky_r = sky_r + (0.75 - sky_r) * horizon_mix
    sky_g = sky_g + (0.84 - sky_g) * horizon_mix
    sky_b = sky_b + (0.94 - sky_b) * horizon_mix
    sun_dot = torch.clamp(rd_x * sun[0] + rd_y * sun[1] + rd_z * sun[2], min=0.0)
    sky_r = sky_r + 1.00 * (sun_dot ** 12) * 0.45
    sky_g = sky_g + 0.68 * (sun_dot ** 12) * 0.45
    sky_b = sky_b + 0.35 * (sun_dot ** 12) * 0.45

    # Volumetric clouds with low-pass lighting gradient
    cloud_mask = rd_y > 0.02
    c_r = torch.zeros_like(sky_r)
    c_g = torch.zeros_like(sky_g)
    c_b = torch.zeros_like(sky_b)
    c_a = torch.zeros_like(sky_r)
    if cloud_mask.any():
        ry_c = torch.where(cloud_mask, rd_y, torch.ones_like(rd_y))
        t_start = (22.0 - ro[1]) / ry_c
        t_end = (28.0 - ro[1]) / ry_c
        dt = (t_end - t_start) / 14.0
        for step in range(14):
            tc = t_start + (step + 0.5) * dt
            cx = ro[0] + rd_x * tc
            cy = ro[1] + rd_y * tc
            cz = ro[2] + rd_z * tc
            n_shape = (
                0.55 * noise3d(cx * 0.06, cy * 0.06, cz * 0.06)
                + 0.28 * noise3d(cx * 0.13, cy * 0.13, cz * 0.13)
                + 0.17 * noise3d(cx * 0.27, cy * 0.27, cz * 0.27)
            )
            box_fade = 1.0 - torch.abs(cy - 25.0) / 3.0
            dens = torch.clamp((n_shape * box_fade - 0.36) * 2.2, 0.0, 1.0)
            dens = torch.where(cloud_mask, dens, torch.zeros_like(dens))
            # Low-pass gradient (single coarse octave)
            dens_sun = noise3d((cx + sun[0] * 1.4) * 0.06, (cy + sun[1] * 1.4) * 0.06, (cz + sun[2] * 1.4) * 0.06)
            lit = smoothstep(0.55, 0.25, dens_sun)
            col_r = 0.45 + (1.00 - 0.45) * lit + 0.04 * (1.0 - box_fade)
            col_g = 0.55 + (0.96 - 0.55) * lit + 0.08 * (1.0 - box_fade)
            col_b = 0.72 + (0.88 - 0.72) * lit + 0.03 * (1.0 - box_fade)
            alpha = dens * 0.38
            w_rem = 1.0 - c_a
            c_r = c_r + w_rem * col_r * alpha
            c_g = c_g + w_rem * col_g * alpha
            c_b = c_b + w_rem * col_b * alpha
            c_a = c_a + w_rem * alpha

    out_r = sky_r * (1.0 - c_a) + c_r
    out_g = sky_g * (1.0 - c_a) + c_g
    out_b = sky_b * (1.0 - c_a) + c_b

    # Raymarch terrain + domain-tiled trees (sparse active-ray compaction for 10x CPU speedup)
    rd_xf, rd_yf, rd_zf = rd_x.reshape(-1), rd_y.reshape(-1), rd_z.reshape(-1)
    n_pix = rd_xf.shape[0]
    t_flat = torch.full((n_pix,), 0.5)
    hit_flat = torch.zeros((n_pix,), dtype=torch.bool)
    hit_tree_flat = torch.zeros((n_pix,), dtype=torch.bool)

    active_idx = torch.arange(n_pix)
    for _ in range(64):
        if active_idx.numel() == 0:
            break
        tc = t_flat[active_idx]
        px = ro[0] + rd_xf[active_idx] * tc
        py = ro[1] + rd_yf[active_idx] * tc
        pz = ro[2] + rd_zf[active_idx] * tc
        th, _, _ = fbm_terrain(px, pz, octaves=6)
        d_terr = (py - th) * 0.55
        d_tree = tree_field_sdf(px, py, pz, th) * 0.65
        d = torch.minimum(d_terr, d_tree)

        is_hit = d < 0.015 * tc
        if is_hit.any():
            h_idx = active_idx[is_hit]
            hit_flat[h_idx] = True
            hit_tree_flat[h_idx] = d_tree[is_hit] < d_terr[is_hit]

        keep = (~is_hit) & (tc < 95.0) & (py < 24.0)
        if not keep.any():
            break
        active_idx = active_idx[keep]
        t_flat[active_idx] = tc[keep] + torch.clamp(d[keep], min=0.08)

    t = t_flat.reshape(height, width)
    hit = hit_flat.reshape(height, width)
    hit_tree = hit_tree_flat.reshape(height, width)

    if hit.any():
        h_idx = hit.reshape(-1).nonzero(as_tuple=True)[0]
        th_hit = t_flat[h_idx]
        px = ro[0] + rd_xf[h_idx] * th_hit
        py = ro[1] + rd_yf[h_idx] * th_hit
        pz = ro[2] + rd_zf[h_idx] * th_hit
        th, dh_dx, dh_dz = fbm_terrain(px, pz, octaves=7)
        nn = torch.sqrt(dh_dx**2 + 1.0 + dh_dz**2)
        nt_x, nt_y, nt_z = -dh_dx / nn, 1.0 / nn, -dh_dz / nn
        nx, ny, nz = nt_x, nt_y, nt_z

        grass_mask = smoothstep(0.65, 0.88, nt_y)
        alb_r = 0.36 + (0.17 - 0.36) * grass_mask
        alb_g = 0.27 + (0.31 - 0.27) * grass_mask
        alb_b = 0.21 + (0.11 - 0.21) * grass_mask

        ht_local = hit_tree_flat[h_idx]
        if ht_local.any():
            e = 0.04
            px_t, py_t, pz_t, th_t = px[ht_local], py[ht_local], pz[ht_local], th[ht_local]
            gx_t = tree_field_sdf(px_t + e, py_t, pz_t, th_t) - tree_field_sdf(px_t - e, py_t, pz_t, th_t)
            gy_t = tree_field_sdf(px_t, py_t + e, pz_t, th_t) - tree_field_sdf(px_t, py_t - e, pz_t, th_t)
            gz_t = tree_field_sdf(px_t, py_t, pz_t + e, th_t) - tree_field_sdf(px_t, py_t, pz_t - e, th_t)
            gn = torch.sqrt(gx_t**2 + gy_t**2 + gz_t**2 + 1e-8)
            mx = nt_x[ht_local] * 0.34 + (gx_t / gn) * 0.66
            my = nt_y[ht_local] * 0.34 + (gy_t / gn) * 0.66
            mz = nt_z[ht_local] * 0.34 + (gz_t / gn) * 0.66
            mn = torch.sqrt(mx**2 + my**2 + mz**2 + 1e-8)
            nx[ht_local] = mx / mn
            ny[ht_local] = my / mn
            nz[ht_local] = mz / mn

            species = smoothstep(0.4, 0.7, noise3d(px_t * 0.18, py_t * 0.18, pz_t * 0.18))
            alb_r[ht_local] = 0.11 + (0.34 - 0.11) * species
            alb_g[ht_local] = 0.26 + (0.36 - 0.26) * species
            alb_b[ht_local] = 0.09 + (0.10 - 0.09) * species

        # Soft shadow ray ratio
        sh_res = torch.ones_like(th_hit)
        st = torch.full_like(th_hit, 0.25)
        sx0, sy0, sz0 = px + nx * 0.08, py + ny * 0.08, pz + nz * 0.08
        for _ in range(20):
            sx = sx0 + sun[0] * st
            sy = sy0 + sun[1] * st
            sz = sz0 + sun[2] * st
            sh_h, _, _ = fbm_terrain(sx, sz, octaves=5)
            sd = sy - sh_h
            sh_res = torch.minimum(sh_res, 6.0 * sd / st)
            st = st + torch.clamp(sd, min=0.15, max=2.5)
        sh = smoothstep(0.0, 1.0, sh_res)

        diff = torch.clamp(nx * sun[0] + ny * sun[1] + nz * sun[2], min=0.0)
        sky_fill = 0.5 + 0.5 * ny
        b_dir = torch.tensor([-sun[0], 0.2, -sun[2]])
        b_dir = b_dir / torch.linalg.norm(b_dir)
        bounce = torch.clamp(nx * b_dir[0] + ny * b_dir[1] + nz * b_dir[2], min=0.0)

        rx_h, ry_h, rz_h = rd_xf[h_idx], rd_yf[h_idx], rd_zf[h_idx]
        hx, hy, hz = sun[0] - rx_h, sun[1] - ry_h, sun[2] - rz_h
        hn = torch.sqrt(hx**2 + hy**2 + hz**2 + 1e-8)
        ndoth = torch.clamp((nx * hx + ny * hy + nz * hz) / hn, min=0.0)
        ndotv = torch.clamp(-(rx_h * nx + ry_h * ny + rz_h * nz), min=0.0)
        fres = torch.pow(torch.sqrt(torch.clamp(1.0 - ndotv, min=0.0)), 5.0)
        spec = (ndoth ** 9) * fres

        lit_r = alb_r * (1.15 * diff * sh * 1.45 + 0.22 * sky_fill * 0.25 + 0.30 * bounce * 0.18) + 1.00 * spec * sh * 0.28
        lit_g = alb_g * (0.96 * diff * sh * 1.45 + 0.38 * sky_fill * 0.25 + 0.22 * bounce * 0.18) + 0.90 * spec * sh * 0.28
        lit_b = alb_b * (0.76 * diff * sh * 1.45 + 0.62 * sky_fill * 0.25 + 0.14 * bounce * 0.18) + 0.75 * spec * sh * 0.28

        # 3-channel Beer-Lambert atmosphere
        fog_tr_r = torch.exp(-0.011 * th_hit)
        fog_tr_g = torch.exp(-0.014 * th_hit)
        fog_tr_b = torch.exp(-0.020 * th_hit)
        fog_mix = 1.0 - torch.exp(-0.015 * th_hit)
        fog_r = 0.55 + (0.75 - 0.55) * fog_mix
        fog_g = 0.70 + (0.80 - 0.70) * fog_mix
        fog_b = 0.88 + (0.86 - 0.88) * fog_mix

        out_r_f = out_r.reshape(-1)
        out_g_f = out_g.reshape(-1)
        out_b_f = out_b.reshape(-1)
        out_r_f[h_idx] = fog_r + (lit_r - fog_r) * fog_tr_r
        out_g_f[h_idx] = fog_g + (lit_g - fog_g) * fog_tr_g
        out_b_f[h_idx] = fog_b + (lit_b - fog_b) * fog_tr_b
        out_r = out_r_f.reshape(height, width)
        out_g = out_g_f.reshape(height, width)
        out_b = out_b_f.reshape(height, width)

    # Power grading, sun glare, 20th-root vignette
    out_r = torch.clamp(out_r, min=0.0) + 1.00 * (sun_dot ** 4) * 0.14
    out_g = torch.pow(torch.clamp(out_g, min=0.0), 0.92) + 0.55 * (sun_dot ** 4) * 0.14
    out_b = torch.clamp(out_b, min=0.0) + 0.22 * (sun_dot ** 4) * 0.14

    qx = gx / width
    qy = gy / height
    vig = torch.pow(torch.clamp(16.0 * qx * qy * (1.0 - qx) * (1.0 - qy), min=0.0), 0.05)
    v_scale = 0.55 + 0.45 * vig
    rgb = torch.stack([out_r * v_scale, out_g * v_scale, out_b * v_scale], dim=-1)
    rgb = (torch.clamp(rgb, 0.0, 1.0) * 255.0).to(torch.uint8).numpy()

    elapsed = time.perf_counter() - t0
    print(f"[Quilez Math Landscape] Rendered {width}x{height} in {elapsed:.2f}s")
    return Image.fromarray(rgb)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/quilez_landscape_math.png"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    img = render_quilez_landscape(args.width, args.height)
    img.save(args.out)


if __name__ == "__main__":
    main()
