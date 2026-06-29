from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import textwrap
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FormatStrFormatter


def trapezoid(y: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(y, x)
    return np.trapz(y, x)


def thomas_solve(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    n = len(diag)
    if n == 0:
        raise ValueError('empty tridiagonal system')
    if len(rhs) != n or len(lower) != n - 1 or len(upper) != n - 1:
        raise ValueError('invalid tridiagonal dimensions')

    a = lower.astype(float).copy()
    b = diag.astype(float).copy()
    c = upper.astype(float).copy()
    d = rhs.astype(float).copy()
    for i in range(1, n):
        if abs(b[i - 1]) < 1.0e-30:
            raise ZeroDivisionError('zero pivot in tridiagonal solve')
        m = a[i - 1] / b[i - 1]
        b[i] -= m * c[i - 1]
        d[i] -= m * d[i - 1]
    if abs(b[-1]) < 1.0e-30:
        raise ZeroDivisionError('zero pivot in tridiagonal solve')
    x = np.empty(n, dtype=float)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


@dataclass(frozen=True)
class PF1DConfig:
    L: float = 1.0
    E: float = 1.0
    Gc0: float = 3.0e-3
    l0: float = 0.15
    k: float = 1.0e-6
    N: int = 201
    U_max: float = 0.12
    tol: float = 5.0e-5
    max_iter: int = 60
    beta: float = 0.35
    defect_width: float = 0.06
    xc: float = 0.50


defect_palette = {
    'ink': '#1d2433',
    'muted': '#52627a',
    'blue': '#345995',
    'teal': '#2a9d8f',
    'gold': '#c98f2d',
    'rose': '#b35c7a',
    'purple': '#7a5ccf',
    'gray': '#9aa5b1',
    'light_blue': '#d9e6f7',
    'light_teal': '#d6f0ed',
    'light_gold': '#f6ead2',
    'light_rose': '#f6dde5',
    'light_purple': '#ece6fb',
    'light_gray': '#eef2f6',
}


def defect_toughness(x: np.ndarray, cfg: PF1DConfig) -> np.ndarray:
    return cfg.Gc0 * (1.0 - cfg.beta * np.exp(-((x - cfg.xc) / cfg.defect_width) ** 2))


def build_schedule(cfg: PF1DConfig, mode: str = 'default') -> np.ndarray:
    peak_guess = min(max(0.2 * cfg.U_max, math.sqrt(cfg.Gc0 / (3.0 * cfg.E * cfg.l0)) * cfg.L), 0.75 * cfg.U_max)
    a = 0.75 * peak_guess
    b = min(1.15 * peak_guess, cfg.U_max)
    if mode == 'default':
        n1, n2, n3 = 25, 40, 25
    elif mode == 'study':
        n1, n2, n3 = 15, 25, 15
    elif mode == 'quick':
        n1, n2, n3 = 12, 20, 12
    else:
        raise ValueError(f'Unknown schedule mode: {mode}')
    parts = [
        np.linspace(0.0, a, n1, endpoint=False),
        np.linspace(a, b, n2, endpoint=False),
        np.linspace(b, cfg.U_max, n3),
    ]
    U = np.unique(np.concatenate(parts))
    return U[U > 0.0]


def solve_displacement_exact(d: np.ndarray, cfg: PF1DConfig, U: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    g = (1.0 - d) ** 2 + cfg.k
    inv_stiff = 1.0 / (cfg.E * g)
    compliance = trapezoid(inv_stiff, x)
    sigma = U / compliance
    eps = sigma * inv_stiff
    h = x[1] - x[0]
    u = np.zeros_like(x)
    u[1:] = np.cumsum(0.5 * (eps[:-1] + eps[1:]) * h)
    psi = 0.5 * cfg.E * np.maximum(eps, 0.0) ** 2
    return u, eps, psi, float(sigma)


def solve_phasefield(H: np.ndarray, d_prev: np.ndarray, cfg: PF1DConfig, x: np.ndarray, Gc: np.ndarray) -> np.ndarray:
    n = len(x)
    if len(H) != n or len(d_prev) != n or len(Gc) != n:
        raise ValueError('H, d_prev, x, and Gc must have the same length')
    if n < 3:
        raise ValueError('at least three grid points are required')
    h = x[1] - x[0]
    alpha = 2.0 * cfg.l0 * H / Gc
    diag = 1.0 + alpha + 2.0 * cfg.l0**2 / h**2
    upper = np.full(n - 1, -cfg.l0**2 / h**2)
    lower = np.full(n - 1, -cfg.l0**2 / h**2)
    upper[0] = -2.0 * cfg.l0**2 / h**2
    lower[-1] = -2.0 * cfg.l0**2 / h**2
    d = thomas_solve(lower, diag, upper, alpha)
    return np.clip(d, d_prev, 1.0)


def relative_inf(new: np.ndarray, old: np.ndarray) -> float:
    return float(np.max(np.abs(new - old)) / max(np.max(np.abs(new)), 1.0e-14))


def derivative_centered(y: np.ndarray, h: float) -> np.ndarray:
    dy = np.empty_like(y)
    dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * h)
    dy[0] = (y[1] - y[0]) / h
    dy[-1] = (y[-1] - y[-2]) / h
    return dy


def _width_from_profile(x: np.ndarray, q: np.ndarray) -> float:
    imax = int(np.argmax(q))
    qmax = float(q[imax])
    if qmax <= 1.0e-12:
        return 0.0
    thr = 0.5 * qmax

    def interp_cross(i1: int, i2: int) -> float:
        x1, x2 = float(x[i1]), float(x[i2])
        y1, y2 = float(q[i1]), float(q[i2])
        if abs(y2 - y1) < 1.0e-14:
            return 0.5 * (x1 + x2)
        return x1 + (thr - y1) * (x2 - x1) / (y2 - y1)

    i = imax
    while i > 0 and q[i] >= thr:
        i -= 1
    xl = float(x[imax]) if i == imax else interp_cross(i, i + 1)

    j = imax
    while j < len(x) - 1 and q[j] >= thr:
        j += 1
    xr = float(x[imax]) if j == imax else interp_cross(j - 1, j)
    return float(max(0.0, xr - xl))


def crack_width_excess_fwhm(x: np.ndarray, d: np.ndarray) -> float:
    background = 0.5 * (d[0] + d[-1])
    excess = np.maximum(d - background, 0.0)
    return _width_from_profile(x, excess)


def crack_width_fwhm(x: np.ndarray, d: np.ndarray) -> float:
    return _width_from_profile(x, d)


def stationary_profile_exact_half(a: float, l0: float, xh: np.ndarray) -> np.ndarray:
    return np.cosh((a - xh) / l0) / np.cosh(a / l0)


def stationary_profile_width_half(a: float, l0: float, eta: float = 0.5) -> float:
    arg = eta * np.cosh(a / l0)
    if arg < 1.0:
        return float(2.0 * a)
    x_eta = a - l0 * np.arccosh(arg)
    return float(2.0 * x_eta)


def solve_stationary_profile_fd(a: float, l0: float, N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xh = np.linspace(0.0, a, N)
    h = xh[1] - xh[0]
    diag = np.ones(N)
    upper = np.zeros(N - 1)
    lower = np.zeros(N - 1)
    rhs = np.zeros(N)
    diag[0] = 1.0
    rhs[0] = 1.0
    for i in range(1, N - 1):
        lower[i - 1] = -l0**2 / h**2
        diag[i] = 1.0 + 2.0 * l0**2 / h**2
        upper[i] = -l0**2 / h**2
    lower[-1] = -2.0 * l0**2 / h**2
    diag[-1] = 1.0 + 2.0 * l0**2 / h**2
    d_num = thomas_solve(lower, diag, upper, rhs)
    d_ex = stationary_profile_exact_half(a, l0, xh)
    return xh, d_num, d_ex


def local_history_law(H: np.ndarray, cfg: PF1DConfig) -> np.ndarray:
    c = cfg.Gc0 / (2.0 * cfg.l0)
    return H / (c + H)


def local_peak_force_formula(cfg: PF1DConfig) -> float:
    return (3.0 * math.sqrt(3.0) / 16.0) * math.sqrt(cfg.E * cfg.Gc0 / cfg.l0)


def external_work(U: np.ndarray, F: np.ndarray) -> np.ndarray:
    W = np.zeros_like(U)
    W[1:] = np.cumsum(0.5 * (F[1:] + F[:-1]) * (U[1:] - U[:-1]))
    return W


def post_peak_slope(U: np.ndarray, F: np.ndarray) -> float:
    ipeak = int(np.argmax(F))
    if ipeak >= len(F) - 3:
        return float('nan')
    F_peak = F[ipeak]
    mask = (np.arange(len(F)) > ipeak) & (F <= 0.8 * F_peak) & (F >= 0.2 * F_peak)
    idx = np.where(mask)[0]
    if len(idx) < 2:
        idx = np.arange(ipeak + 1, min(len(F), ipeak + 6))
    if len(idx) < 2:
        return float('nan')
    coeff = np.polyfit(U[idx], F[idx], deg=1)
    return float(coeff[0])


def odd_int_at_least(v: int) -> int:
    return v if v % 2 == 1 else v + 1


def config_for_length_scale(l0: float, k: float = 1.0e-6, beta: float = 0.35) -> PF1DConfig:
    N = odd_int_at_least(max(101, int(math.ceil(1.0 / (l0 / 5.0))) + 1))
    U_max_map = {0.05: 0.09, 0.10: 0.10, 0.15: 0.12, 0.20: 0.12, 0.50: 0.16}
    return PF1DConfig(l0=l0, Gc0=3.0e-3, N=N, U_max=U_max_map.get(l0, 0.12), k=k, beta=beta, defect_width=0.06)


def validate_config(cfg: PF1DConfig) -> None:
    if cfg.N < 5:
        raise ValueError('N must be at least 5')
    if cfg.L <= 0.0 or cfg.E <= 0.0 or cfg.Gc0 <= 0.0:
        raise ValueError('L, E, and Gc0 must be positive')
    if cfg.l0 <= 0.0 or cfg.defect_width <= 0.0:
        raise ValueError('l0 and defect_width must be positive')
    if cfg.k < 0.0:
        raise ValueError('residual stiffness k must be non-negative')
    if cfg.U_max <= 0.0:
        raise ValueError('U_max must be positive')
    if cfg.max_iter < 1:
        raise ValueError('max_iter must be positive')
    if not (0.0 <= cfg.beta < 1.0):
        raise ValueError('beta must be in [0, 1)')


def simulate_bar(cfg: PF1DConfig, schedule_mode: str = 'default', store_all: bool = False) -> dict:
    validate_config(cfg)
    x = np.linspace(0.0, cfg.L, cfg.N)
    Gc = defect_toughness(x, cfg)
    schedule = build_schedule(cfg, schedule_mode)
    d_prev = np.zeros(cfg.N)
    H_prev = np.zeros(cfg.N)
    u_prev = np.zeros(cfg.N)
    history = []
    results = []
    states = {}
    center = int(np.argmin(np.abs(x - cfg.xc)))
    tic = time.perf_counter()

    for step, U in enumerate(schedule, start=1):
        d_it = d_prev.copy()
        H_it = H_prev.copy()
        u_it = u_prev.copy()
        for m in range(1, cfg.max_iter + 1):
            u_new, eps_new, psi_new, reaction = solve_displacement_exact(d_it, cfg, float(U), x)
            H_new = np.maximum(H_it, psi_new)
            d_new = solve_phasefield(H_new, d_prev, cfg, x, Gc)
            eta_u = relative_inf(u_new, u_it)
            eta_d = relative_inf(d_new, d_it)
            history.append((step, m, U, eta_u, eta_d))
            u_it, d_it, H_it = u_new, d_new, H_new
            if max(eta_u, eta_d) < cfg.tol:
                break

        h = x[1] - x[0]
        ddx = derivative_centered(d_it, h)
        elastic = float(trapezoid(((1.0 - d_it) ** 2 + cfg.k) * psi_new, x))
        fracture = float(trapezoid(Gc * (0.5 * d_it**2 / cfg.l0 + 0.5 * cfg.l0 * ddx**2), x))
        results.append(
            {
                'step': step,
                'U': float(U),
                'reaction': float(reaction),
                'elastic': elastic,
                'fracture': fracture,
                'd_max': float(np.max(d_it)),
                'iterations': int(m),
                'eta_u': float(eta_u),
                'eta_d': float(eta_d),
                'd_center': float(d_it[center]),
                'H_center': float(H_it[center]),
                'width_excess_fwhm': crack_width_excess_fwhm(x, d_it),
                'width_total_fwhm': crack_width_fwhm(x, d_it),
            }
        )
        if store_all:
            states[step] = {
                'U': float(U),
                'u': u_it.copy(),
                'd': d_it.copy(),
                'H': H_it.copy(),
                'eps': eps_new.copy(),
            }
        d_prev, H_prev, u_prev = d_it.copy(), H_it.copy(), u_it.copy()

    runtime = time.perf_counter() - tic
    return {
        'config': asdict(cfg),
        'x': x,
        'Gc': Gc,
        'results': results,
        'history': np.array(history, dtype=float),
        'states': states,
        'runtime': runtime,
        'schedule_mode': schedule_mode,
    }


def baseline_summary(result: dict) -> dict:
    rr = result['results']
    U = np.array([r['U'] for r in rr])
    F = np.array([r['reaction'] for r in rr])
    elastic = np.array([r['elastic'] for r in rr])
    fracture = np.array([r['fracture'] for r in rr])
    W = external_work(U, F)
    total = (elastic - elastic[0]) + (fracture - fracture[0])
    defect = W - total
    rel = np.abs(defect) / np.maximum(np.abs(W), 1.0e-12)
    ipeak = int(np.argmax(F))
    imax = int(np.argmax(rel))
    return {
        'U': U,
        'F': F,
        'elastic': elastic,
        'fracture': fracture,
        'W': W,
        'total': total,
        'defect': defect,
        'defect_rel': rel,
        'ipeak': ipeak,
        'imax': imax,
        'peak_load': float(F[ipeak]),
        'peak_disp': float(U[ipeak]),
        'avg_iterations': float(np.mean([r['iterations'] for r in rr])),
        'max_iterations': int(max(r['iterations'] for r in rr)),
        'final_energy_error_rel': float(abs(defect[-1]) / max(abs(W[-1]), 1.0e-14)),
        'max_energy_error_rel': float(rel[imax]),
    }


def apply_plot_style() -> None:
    plt.rcParams.update({
        'font.size': 8.5,
        'axes.labelsize': 8.5,
        'axes.titlesize': 9,
        'legend.fontsize': 7.5,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'axes.edgecolor': defect_palette['ink'],
        'axes.labelcolor': defect_palette['ink'],
        'xtick.color': defect_palette['ink'],
        'ytick.color': defect_palette['ink'],
        'text.color': defect_palette['ink'],
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'grid.color': '#d9dee5',
        'grid.linewidth': 0.6,
        'grid.alpha': 0.55,
        'lines.linewidth': 2.0,
        'lines.markersize': 5.0,
        'axes.grid': False,
        'axes.formatter.useoffset': False,
    })


def panel_label(ax, label: str) -> None:
    ax.text(0.01, 0.98, label, transform=ax.transAxes, ha='left', va='top',
            fontsize=10, fontweight='bold', color=defect_palette['ink'], zorder=10)


def legend_box(ax, *args, **kwargs):
    base = {
        'frameon': True,
        'framealpha': 0.9,
        'facecolor': 'white',
        'edgecolor': 'black',
    }
    base.update(kwargs)
    leg = ax.legend(*args, **base)
    if leg is not None:
        leg.set_zorder(10)
    return leg


def note_box(ax, x, y, text, *, transform=None, ha='left', va='top', fontsize=7.2, color=None):
    if transform is None:
        transform = ax.transData
    ax.text(x, y, text, transform=transform, ha=ha, va=va, fontsize=fontsize,
            color=color or defect_palette['muted'], zorder=10,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=0.92))


def add_top_margin(ax, frac: float = 0.20) -> None:
    bottom, top = ax.get_ylim()
    span = top - bottom
    if span <= 0.0:
        return
    ax.set_ylim(bottom, top + frac * span)


def save_figure_all(fig: plt.Figure, stem: Path, dpi_png: int = 320, dpi_tif: int = 500, line_art: bool = False) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        fig.tight_layout(pad=1.5)
    fig.savefig(str(stem.with_suffix('.png')), dpi=dpi_png, bbox_inches='tight', pad_inches=0.02)
    tif_dpi = 1000 if line_art else dpi_tif
    fig.savefig(str(stem.with_suffix('.tif')), dpi=tif_dpi, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(str(stem.with_suffix('.pdf')), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def dfmt(val: float, n: int = 4) -> str:
    return f"{val:.{n}f}"


def sfmt(val: float, n: int = 2) -> str:
    return f"{val:.{n}e}"


def pct(val: float, n: int = 2) -> str:
    return f"{100.0 * val:.{n}f}%"


def run_publication_bundle(outdir: Path, artwork_dir: Path | None = None, figures_embed_dir: Path | None = None, quick_outdir: Path | None = None) -> dict:
    t0 = time.perf_counter()
    apply_plot_style()
    outdir = Path(outdir)
    pub_dir = outdir
    tables_dir = pub_dir / 'tables'
    figures_dir = pub_dir / 'figures'
    artwork = Path(artwork_dir) if artwork_dir is not None else figures_dir
    figures_embed = Path(figures_embed_dir) if figures_embed_dir is not None else None
    quick_dir = Path(quick_outdir) if quick_outdir is not None else None
    for p in [pub_dir, tables_dir, artwork]:
        p.mkdir(parents=True, exist_ok=True)
    if figures_dir != artwork:
        figures_dir.mkdir(parents=True, exist_ok=True)
    if figures_embed is not None:
        figures_embed.mkdir(parents=True, exist_ok=True)
    if quick_dir is not None:
        quick_dir.mkdir(parents=True, exist_ok=True)

    def copy_embed(src: Path, dest_name: str | None = None) -> None:
        if figures_embed is not None:
            shutil.copy2(src, figures_embed / (dest_name or src.name))

    def copy_figure_png(src: Path, dest_name: str | None = None) -> None:
        if figures_dir != artwork:
            shutil.copy2(src, figures_dir / (dest_name or src.name))

    # Baseline and verification cases.
    baseline_cfg = PF1DConfig()
    baseline = simulate_bar(baseline_cfg, schedule_mode='default', store_all=True)
    base = baseline_summary(baseline)

    beta0_cfg = PF1DConfig(beta=0.0)
    beta0 = simulate_bar(beta0_cfg, schedule_mode='default')
    beta0_sum = baseline_summary(beta0)

    # Quick run for README / runtime note.
    quick_cfg = PF1DConfig(N=81)
    quick_res = simulate_bar(quick_cfg, schedule_mode='quick')

    # Stationary profile validation.
    a = 0.5
    stationary_rows = []
    stationary_profiles = {}
    for N in [81, 161, 321, 641]:
        xh, d_num, d_ex = solve_stationary_profile_fd(a=a, l0=baseline_cfg.l0, N=N)
        l2 = math.sqrt(trapezoid((d_num - d_ex) ** 2, xh) / trapezoid(d_ex**2, xh))
        linf = float(np.max(np.abs(d_num - d_ex)))
        width_num = crack_width_fwhm(np.concatenate((-xh[:0:-1], xh)), np.concatenate((d_num[:0:-1], d_num)))
        width_ex = stationary_profile_width_half(a, baseline_cfg.l0, eta=0.5)
        stationary_rows.append({'N': N, 'h': float(xh[1] - xh[0]), 'L2_error': float(l2), 'Linf_error': linf, 'width_num': width_num, 'width_exact': width_ex})
        stationary_profiles[N] = (xh, d_num, d_ex)

    # Local-law comparison.
    H_base = np.array([r['H_center'] for r in baseline['results']])
    d_base = np.array([r['d_center'] for r in baseline['results']])
    rmse_base = float(math.sqrt(np.mean((d_base - local_history_law(H_base, baseline_cfg)) ** 2)))
    H_beta0 = np.array([r['H_center'] for r in beta0['results']])
    d_beta0 = np.array([r['d_center'] for r in beta0['results']])
    rmse_beta0 = float(math.sqrt(np.mean((d_beta0 - local_history_law(H_beta0, beta0_cfg)) ** 2)))

    # Mesh convergence.
    mesh_rows = []
    mesh_results = {}
    for N in [81, 161, 201, 321, 641]:
        cfg = PF1DConfig(**{**asdict(baseline_cfg), 'N': N})
        res = baseline if N == baseline_cfg.N else simulate_bar(cfg, schedule_mode='default')
        rr = res['results']
        U = np.array([r['U'] for r in rr])
        F = np.array([r['reaction'] for r in rr])
        ipeak = int(np.argmax(F))
        mesh_rows.append({
            'N': N,
            'h': cfg.L / (cfg.N - 1),
            'peak_load': float(F[ipeak]),
            'peak_disp': float(U[ipeak]),
            'eff_width': float(rr[-1]['width_excess_fwhm']),
            'avg_iterations': float(np.mean([r['iterations'] for r in rr])),
            'runtime_s': float(res['runtime']),
        })
        mesh_results[N] = res

    # Residual stiffness sensitivity.
    k_rows = []
    k_results = {}
    for kval in [1.0e-4, 1.0e-6, 1.0e-8]:
        cfg = PF1DConfig(**{**asdict(baseline_cfg), 'N': 101, 'k': kval})
        res = simulate_bar(cfg, schedule_mode='study')
        rr = res['results']
        U = np.array([r['U'] for r in rr])
        F = np.array([r['reaction'] for r in rr])
        ipeak = int(np.argmax(F))
        k_rows.append({'k': kval, 'peak_load': float(F[ipeak]), 'peak_disp': float(U[ipeak]), 'post_peak_slope': post_peak_slope(U, F), 'runtime_s': float(res['runtime'])})
        k_results[kval] = res

    # Defect amplitude sensitivity.
    beta_rows = []
    beta_results = {}
    for beta in [0.0, 0.15, 0.35, 0.55]:
        cfg = PF1DConfig(**{**asdict(baseline_cfg), 'N': 101, 'beta': beta})
        res = simulate_bar(cfg, schedule_mode='study')
        rr = res['results']
        U = np.array([r['U'] for r in rr])
        F = np.array([r['reaction'] for r in rr])
        ipeak = int(np.argmax(F))
        beta_rows.append({'beta': beta, 'peak_load': float(F[ipeak]), 'peak_disp': float(U[ipeak]), 'eff_width': float(rr[-1]['width_excess_fwhm']), 'runtime_s': float(res['runtime'])})
        beta_results[beta] = res

    # Length-scale sensitivity.
    l0_rows = []
    l0_results = {}
    for l0 in [0.05, 0.10, 0.20, 0.50]:
        cfg = config_for_length_scale(l0)
        res = simulate_bar(cfg, schedule_mode='study')
        rr = res['results']
        U = np.array([r['U'] for r in rr])
        F = np.array([r['reaction'] for r in rr])
        ipeak = int(np.argmax(F))
        l0_rows.append({
            'l0': l0,
            'N': cfg.N,
            'h': cfg.L / (cfg.N - 1),
            'peak_load': float(F[ipeak]),
            'peak_disp': float(U[ipeak]),
            'eff_width': float(rr[-1]['width_excess_fwhm']),
            'ref_width_2l0ln2': float(2.0 * l0 * math.log(2.0)),
            'runtime_s': float(res['runtime']),
        })
        l0_results[l0] = res

    # Runtime summary.
    runtime_rows = [
        {'task': 'Quick-run settings', 'config': 'N=81, schedule=quick', 'runtime_s': float(quick_res['runtime'])},
        {'task': 'Baseline publication run', 'config': 'N=201, schedule=default', 'runtime_s': float(baseline['runtime'])},
        {'task': 'Mesh convergence suite', 'config': 'N=81:641', 'runtime_s': float(sum(mesh_results[N]['runtime'] for N in mesh_results))},
        {'task': 'Residual stiffness suite', 'config': 'k=1e-4,1e-6,1e-8', 'runtime_s': float(sum(k_results[k]['runtime'] for k in k_results))},
        {'task': 'Length-scale suite (4 runs)', 'config': 'ℓ0=0.05, 0.10, 0.20, 0.50', 'runtime_s': float(sum(l0_results[l]['runtime'] for l in l0_results))},
    ]

    total_runtime = time.perf_counter() - t0
    runtime_rows.append({'task': 'Full publication package build', 'config': 'figures+tables+docs', 'runtime_s': total_runtime})

    # Derived summary values.
    peak_formula = local_peak_force_formula(baseline_cfg)
    err_beta0 = abs(beta0_sum['peak_load'] - peak_formula) / peak_formula
    err_base = abs(base['peak_load'] - peak_formula) / peak_formula
    max_def_step = baseline['results'][base['imax']]['step']
    peak_step = baseline['results'][base['ipeak']]['step']
    snap_steps = tuple(sorted({max(1, peak_step - 20), max(1, peak_step - 5), min(len(baseline['results']), peak_step + 5), len(baseline['results'])}))

    # Save structured data.
    def save_json(obj: dict, path: Path) -> None:
        path.write_text(json.dumps(obj, indent=2), encoding='utf-8')

    def save_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            path.write_text('', encoding='utf-8')
            return
        keys = list(rows[0].keys())
        with path.open('w', encoding='utf-8') as f:
            f.write(','.join(keys) + '\n')
            for row in rows:
                vals = []
                for k in keys:
                    v = row[k]
                    if isinstance(v, float):
                        vals.append(f'{v:.16g}')
                    else:
                        vals.append(str(v))
                f.write(','.join(vals) + '\n')

    save_csv(tables_dir / 'stationary_validation.csv', stationary_rows)
    save_csv(tables_dir / 'mesh_convergence.csv', mesh_rows)
    save_csv(tables_dir / 'residual_stiffness_sensitivity.csv', k_rows)
    save_csv(tables_dir / 'defect_amplitude_sensitivity.csv', beta_rows)
    save_csv(tables_dir / 'length_scale_sensitivity.csv', l0_rows)
    save_csv(tables_dir / 'runtime_table.csv', runtime_rows)
    save_csv(tables_dir / 'baseline_history.csv', [
        {**r, 'external_work': float(W), 'internal_total': float(T), 'energy_defect': float(D), 'energy_defect_rel': float(R)}
        for r, W, T, D, R in zip(baseline['results'], base['W'], base['total'], base['defect'], base['defect_rel'])
    ])
    save_json({
        'python': platform.python_version(),
        'numpy': np.__version__,
        'matplotlib': matplotlib.__version__,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'total_runtime_s': total_runtime,
    }, pub_dir / 'run_metadata.json')
    if quick_dir is not None:
        save_json({
            'python': platform.python_version(),
            'numpy': np.__version__,
            'matplotlib': matplotlib.__version__,
            'platform': platform.platform(),
            'machine': platform.machine(),
            'quick_runtime_s': float(quick_res['runtime']),
        }, quick_dir / 'run_metadata.json')

    # ---------------- Figures ----------------
    # Figure 1: Flowchart.
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis('off')

    ax.text(0.02, 0.98, 'Staggered solver workflow for the pure-NumPy benchmark',
            fontsize=13.2, fontweight='bold', color=defect_palette['ink'], va='top')
    ax.text(0.02, 0.92,
            'The history field is refreshed after the displacement solve and before the phase-field solve during each inner iteration.',
            fontsize=8.0, color=defect_palette['muted'], va='top')
    ax.text(0.15, 0.83, 'Increment setup', ha='center', va='center', fontsize=8.0,
            fontweight='bold', color=defect_palette['muted'])
    ax.text(0.50, 0.83, 'Inner staggered loop', ha='center', va='center', fontsize=8.0,
            fontweight='bold', color=defect_palette['muted'])
    ax.text(0.86, 0.83, 'Accepted increment', ha='center', va='center', fontsize=8.0,
            fontweight='bold', color=defect_palette['muted'])

    def flowchart_box(x, y, number, title, body, facecolor):
        wrapped = textwrap.fill(body, width=30)
        artist = ax.text(
            x, y, f'{number}. {title}\n{wrapped}',
            ha='center', va='center', fontsize=8.1, color=defect_palette['ink'], zorder=4,
            linespacing=1.28, multialignment='left',
            bbox=dict(boxstyle='round,pad=0.5', facecolor=facecolor, edgecolor=defect_palette['ink'], alpha=1.0, linewidth=1.3),
        )
        return artist

    artists = {
        'setup': flowchart_box(0.15, 0.54, 1, 'Apply increment',
                               'Read E, Gc⁰, ℓ₀, and k. Set dₙ⁰ = dₙ₋₁ and Hₙ⁰ = Hₙ₋₁. Apply the boundary value Uₙ.',
                               defect_palette['light_blue']),
        'solve_u': flowchart_box(0.50, 0.66, 2, 'Solve displacement',
                                 'Update uₙᵐ⁺¹ from exact one-dimensional compliance with dₙᵐ fixed.',
                                 defect_palette['light_teal']),
        'history': flowchart_box(0.50, 0.50, 3, 'Refresh history',
                                 'Set Hₙᵐ⁺¹ = max(Hₙ₋₁, ψ⁺(uₙᵐ⁺¹)).',
                                 defect_palette['light_gold']),
        'solve_d': flowchart_box(0.50, 0.34, 4, 'Solve phase field',
                                 'Compute dₙᵐ⁺¹ by the tridiagonal finite-difference solve and enforce dₙᵐ⁺¹ ≥ dₙ₋₁.',
                                 defect_palette['light_rose']),
        'check': flowchart_box(0.50, 0.18, 5, 'Check residuals',
                               'Use the relative max norms ηᵤ and η_d. Accept the increment if max(ηᵤ, η_d) < tol.',
                               defect_palette['light_purple']),
        'finish': flowchart_box(0.86, 0.46, 6, 'Post-process',
                                'Store the response curves, energy records, crack-width data, and publication assets.',
                                defect_palette['light_gray']),
    }

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def bounds(artist):
        bb = artist.get_window_extent(renderer)
        (x0, y0) = ax.transData.inverted().transform((bb.x0, bb.y0))
        (x1, y1) = ax.transData.inverted().transform((bb.x1, bb.y1))
        return x0, y0, x1, y1

    def anchor(name, side):
        x0, y0, x1, y1 = bounds(artists[name])
        points = {
            'left': (x0, 0.5 * (y0 + y1)),
            'right': (x1, 0.5 * (y0 + y1)),
            'top': (0.5 * (x0 + x1), y1),
            'bottom': (0.5 * (x0 + x1), y0),
        }
        return points[side]

    def connect(src, src_side, dst, dst_side, *, rad=0.0, color=None):
        kw = dict(arrowstyle='-|>', mutation_scale=13, linewidth=1.5, color=color or defect_palette['ink'])
        if abs(rad) > 1.0e-12:
            kw['connectionstyle'] = f'arc3,rad={rad}'
        ax.add_patch(FancyArrowPatch(anchor(src, src_side), anchor(dst, dst_side), zorder=3, **kw))

    connect('setup', 'right', 'solve_u', 'left')
    connect('solve_u', 'bottom', 'history', 'top')
    connect('history', 'bottom', 'solve_d', 'top')
    connect('solve_d', 'bottom', 'check', 'top')
    connect('check', 'right', 'finish', 'left')
    connect('check', 'left', 'solve_u', 'left', rad=0.52, color=defect_palette['muted'])

    note_box(ax, 0.24, 0.69, 'not converged', fontsize=6.9)
    note_box(ax, 0.74, 0.28, 'converged', fontsize=7.1)
    save_figure_all(fig, artwork / 'Figure_1_solver_flowchart', line_art=True)
    copy_figure_png(artwork / 'Figure_1_solver_flowchart.png', 'Figure_1_solver_flowchart.png')
    copy_embed(artwork / 'Figure_1_solver_flowchart.png', 'Figure_1_solver_flowchart.png')

    # Figure 2: stationary profile.
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1))
    xh, d_num, d_ex = stationary_profiles[321]
    x_full = np.concatenate((-xh[:0:-1], xh))
    d_num_full = np.concatenate((d_num[:0:-1], d_num))
    d_ex_full = np.concatenate((d_ex[:0:-1], d_ex))
    axes[0].plot(x_full, d_ex_full, color=defect_palette['blue'], label='Analytical profile', zorder=2)
    axes[0].plot(x_full, d_num_full, color=defect_palette['gold'], linestyle='--', label='FDM / Thomas', zorder=2)
    axes[0].set_xlabel('x / L')
    axes[0].set_ylabel('Damage d')
    axes[0].set_xlim(-0.5, 0.5)
    axes[0].set_ylim(0.0, 1.04)
    legend_box(axes[0], loc='lower center')
    axes[0].grid(True, axis='y')
    panel_label(axes[0], '(a)')

    hvals = np.array([r['h'] for r in stationary_rows])
    l2vals = np.array([r['L2_error'] for r in stationary_rows])
    linfvals = np.array([r['Linf_error'] for r in stationary_rows])
    axes[1].loglog(hvals, l2vals, 'o-', color=defect_palette['teal'], label=r'$L_2$ error', zorder=2)
    axes[1].loglog(hvals, linfvals, 's--', color=defect_palette['rose'], label=r'$L_\infty$ error', zorder=2)
    ref = l2vals[-1] * (hvals / hvals[-1]) ** 2
    axes[1].loglog(hvals, ref, ':', color=defect_palette['gray'], label=r'$\mathcal{O}(h^2)$', zorder=2)
    axes[1].set_xlabel('Grid size h')
    axes[1].set_ylabel('Error norm')
    legend_box(axes[1], loc='lower right')
    axes[1].invert_xaxis()
    axes[1].grid(True, which='both')
    panel_label(axes[1], '(b)')
    save_figure_all(fig, artwork / 'Figure_2_stationary_profile_verification')
    copy_figure_png(artwork / 'Figure_2_stationary_profile_verification.png', 'Figure_2_stationary_profile_verification.png')
    copy_embed(artwork / 'Figure_2_stationary_profile_verification.png', 'Figure_2_stationary_profile_verification.png')

    # Figure 3: peak and local law comparison.
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.2))
    axes[0].plot(beta0_sum['U'], beta0_sum['F'], color=defect_palette['teal'], label='β = 0 (uniform bar)', zorder=2)
    axes[0].plot(base['U'], base['F'], color=defect_palette['blue'], label='β = 0.35 (defect bar)', zorder=2)
    axes[0].axhline(peak_formula, color=defect_palette['gold'], linestyle='--', linewidth=1.5, label='Analytical local-law peak', zorder=2)
    axes[0].plot([beta0_sum['peak_disp']], [beta0_sum['peak_load']], 'o', color=defect_palette['teal'], zorder=2)
    axes[0].plot([base['peak_disp']], [base['peak_load']], 'o', color=defect_palette['blue'], zorder=2)
    axes[0].set_xlabel('Prescribed displacement U')
    axes[0].set_ylabel('Reaction force F')
    axes[0].set_xlim(0.0, 0.12)
    add_top_margin(axes[0], frac=0.20)
    note_box(axes[0], 0.072, peak_formula + 0.0052, f'{100.0 * err_beta0:.4f}%', fontsize=7.0, color=defect_palette['teal'])
    note_box(axes[0], 0.089, peak_formula - 0.0035, pct(err_base, 2), fontsize=7.0, color=defect_palette['blue'])
    axes[0].annotate('', xy=(beta0_sum['peak_disp'], beta0_sum['peak_load']), xytext=(0.0735, peak_formula + 0.0048),
                     arrowprops=dict(arrowstyle='-', lw=0.9, color=defect_palette['teal']), zorder=10)
    axes[0].annotate('', xy=(base['peak_disp'], base['peak_load']), xytext=(0.0905, peak_formula - 0.0032),
                     arrowprops=dict(arrowstyle='-', lw=0.9, color=defect_palette['blue']), zorder=10)
    legend_box(axes[0], loc='lower left')
    axes[0].grid(True, axis='y')
    panel_label(axes[0], '(a)')

    dloc_beta0 = local_history_law(H_beta0, beta0_cfg)
    dloc_base = local_history_law(H_base, baseline_cfg)
    axes[1].plot(beta0_sum['U'], d_beta0, color=defect_palette['teal'], lw=2.0, label='β = 0 numerical', zorder=2)
    axes[1].plot(beta0_sum['U'], dloc_beta0, color=defect_palette['teal'], lw=1.4, linestyle='--',
                 label=f'β = 0 local (RMSE {rmse_beta0:.1e})', zorder=2)
    axes[1].plot(base['U'], d_base, color=defect_palette['blue'], lw=2.0, label='β = 0.35 numerical', zorder=2)
    axes[1].plot(base['U'], dloc_base, color=defect_palette['gold'], lw=1.5, linestyle='--',
                 label=f'β = 0.35 local (RMSE {rmse_base:.4f})', zorder=2)
    axes[1].set_xlabel('Prescribed displacement U')
    axes[1].set_ylabel('Center damage d')
    axes[1].set_xlim(0.0, 0.12)
    axes[1].set_ylim(0.0, 1.0)
    add_top_margin(axes[1], frac=0.20)
    note_box(axes[1], 0.54, 0.83,
             'The small post-peak offset is caused by the\nspatial defect and the non-uniform strain field.',
             transform=axes[1].transAxes, fontsize=7.0)
    legend_box(axes[1], bbox_to_anchor=(0.50, 1.02), loc='lower center', ncol=2, fontsize=6.7)
    axes[1].grid(True, axis='y')
    panel_label(axes[1], '(b)')
    save_figure_all(fig, artwork / 'Figure_3_peak_and_local_law')
    copy_figure_png(artwork / 'Figure_3_peak_and_local_law.png', 'Figure_3_peak_and_local_law.png')
    copy_embed(artwork / 'Figure_3_peak_and_local_law.png', 'Figure_3_peak_and_local_law.png')

    # Figure 4: energy and convergence.
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    axes[0].plot(base['U'], base['W'], color=defect_palette['blue'], label='External work', zorder=2)
    axes[0].plot(base['U'], base['elastic'], color=defect_palette['teal'], label='Elastic energy', zorder=2)
    axes[0].plot(base['U'], base['fracture'], color=defect_palette['rose'], label='Fracture energy', zorder=2)
    axes[0].plot(base['U'], base['total'], color=defect_palette['gold'], linestyle='--', label='Elastic + fracture − E₀', zorder=2)
    u_def = baseline['results'][base['imax']]['U']
    axes[0].axvline(u_def, color=defect_palette['gray'], linestyle=':', linewidth=1.2, zorder=2)
    axes[0].set_xlabel('Prescribed displacement U')
    axes[0].set_ylabel('Energy')
    add_top_margin(axes[0], frac=0.24)
    note_box(axes[0], 0.62, 0.86, f'max defect {pct(base["max_energy_error_rel"], 2)}\nafter the peak step',
             transform=axes[0].transAxes, fontsize=7.1)
    legend_box(axes[0], loc='lower left', fontsize=6.9)
    axes[0].grid(True, axis='y')
    panel_label(axes[0], '(a)')

    hist = baseline['history']
    mask_peak = hist[:, 0] == peak_step
    mask_max = hist[:, 0] == max_def_step
    axes[1].semilogy(hist[mask_peak, 1], hist[mask_peak, 3], 'o-', color=defect_palette['teal'], label='u-res., peak', zorder=2)
    axes[1].semilogy(hist[mask_peak, 1], hist[mask_peak, 4], 's--', color=defect_palette['blue'], label='d-res., peak', zorder=2)
    axes[1].semilogy(hist[mask_max, 1], hist[mask_max, 3], 'o-', color=defect_palette['rose'], label='u-res., max defect', zorder=2)
    axes[1].semilogy(hist[mask_max, 1], hist[mask_max, 4], 's--', color=defect_palette['gold'], label='d-res., max defect', zorder=2)
    axes[1].axhline(baseline_cfg.tol, color=defect_palette['gray'], linestyle=':', linewidth=1.2, label='Tolerance', zorder=2)
    axes[1].set_xlabel('Inner iteration m')
    axes[1].set_ylabel('Relative max-norm residual')
    legend_box(axes[1], bbox_to_anchor=(0.50, 1.02), loc='lower center', ncol=2, fontsize=6.5)
    axes[1].grid(True, which='both', axis='y')
    panel_label(axes[1], '(b)')
    save_figure_all(fig, artwork / 'Figure_4_energy_and_convergence')
    copy_figure_png(artwork / 'Figure_4_energy_and_convergence.png', 'Figure_4_energy_and_convergence.png')
    copy_embed(artwork / 'Figure_4_energy_and_convergence.png', 'Figure_4_energy_and_convergence.png')

    # Figure 5: mesh and length-scale.
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))
    hmesh = np.array([r['h'] for r in mesh_rows])
    peakmesh = np.array([r['peak_load'] for r in mesh_rows])
    widthmesh = np.array([r['eff_width'] for r in mesh_rows])
    axes[0, 0].plot(hmesh, peakmesh, 'o-', color=defect_palette['blue'], zorder=2)
    axes[0, 0].invert_xaxis()
    axes[0, 0].yaxis.set_major_formatter(FormatStrFormatter('%.7f'))
    axes[0, 0].set_xlabel('Grid size h')
    axes[0, 0].set_ylabel('Peak load')
    axes[0, 0].grid(True, axis='y')
    panel_label(axes[0, 0], '(a)')

    axes[0, 1].plot(hmesh, widthmesh, 's--', color=defect_palette['teal'], zorder=2)
    axes[0, 1].invert_xaxis()
    axes[0, 1].yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    axes[0, 1].set_xlabel('Grid size h')
    axes[0, 1].set_ylabel('Effective width')
    axes[0, 1].grid(True, axis='y')
    panel_label(axes[0, 1], '(b)')

    for l0 in [0.05, 0.10, 0.20, 0.50]:
        rr = l0_results[l0]['results']
        U = np.array([r['U'] for r in rr])
        F = np.array([r['reaction'] for r in rr])
        axes[1, 0].plot(U, F, label=f'ℓ₀ = {l0:.2f}', zorder=2)
    axes[1, 0].set_xlabel('Prescribed displacement U')
    axes[1, 0].set_ylabel('Reaction force F')
    legend_box(axes[1, 0], bbox_to_anchor=(0.50, 1.02), loc='lower center', ncol=2, fontsize=6.8)
    axes[1, 0].grid(True, axis='y')
    panel_label(axes[1, 0], '(c)')

    l0vals = np.array([r['l0'] for r in l0_rows])
    effw = np.array([r['eff_width'] for r in l0_rows])
    refw = np.array([r['ref_width_2l0ln2'] for r in l0_rows])
    axes[1, 1].plot(l0vals, effw, 'o-', color=defect_palette['blue'], label='Loaded-bar effective width', zorder=2)
    axes[1, 1].plot(l0vals, refw, 's--', color=defect_palette['gold'], label='2ℓ₀ ln 2 reference', zorder=2)
    axes[1, 1].set_xlabel('Length scale ℓ₀')
    axes[1, 1].set_ylabel('Width')
    legend_box(axes[1, 1], loc='upper left', fontsize=6.8)
    axes[1, 1].grid(True, axis='y')
    panel_label(axes[1, 1], '(d)')

    save_figure_all(fig, artwork / 'Figure_5_mesh_and_length_scale')
    copy_figure_png(artwork / 'Figure_5_mesh_and_length_scale.png', 'Figure_5_mesh_and_length_scale.png')
    copy_embed(artwork / 'Figure_5_mesh_and_length_scale.png', 'Figure_5_mesh_and_length_scale.png')

    # Figure 6: parameter sensitivity.
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3))
    for kval, color in zip([1.0e-4, 1.0e-6, 1.0e-8], [defect_palette['gold'], defect_palette['blue'], defect_palette['teal']]):
        rr = k_results[kval]['results']
        U = np.array([r['U'] for r in rr])
        F = np.array([r['reaction'] for r in rr])
        axes[0].plot(U, F, color=color, label=f'k = {kval:.0e}', zorder=2)
    axes[0].set_xlabel('Prescribed displacement U')
    axes[0].set_ylabel('Reaction force F')
    legend_box(axes[0], loc='lower right')
    axes[0].grid(True, axis='y')
    panel_label(axes[0], '(a)')

    beta_colors = {0.0: defect_palette['teal'], 0.15: defect_palette['gold'], 0.35: defect_palette['blue'], 0.55: defect_palette['rose']}
    for beta in [0.0, 0.15, 0.35, 0.55]:
        rr = beta_results[beta]['results']
        U = np.array([r['U'] for r in rr])
        F = np.array([r['reaction'] for r in rr])
        axes[1].plot(U, F, color=beta_colors[beta], label=f'β = {beta:.2f}', zorder=2)
    axes[1].set_xlabel('Prescribed displacement U')
    axes[1].set_ylabel('Reaction force F')
    legend_box(axes[1], bbox_to_anchor=(1.05, 1.0), loc='upper left')
    axes[1].grid(True, axis='y')
    panel_label(axes[1], '(b)')
    save_figure_all(fig, artwork / 'Figure_6_parameter_sensitivity')
    copy_figure_png(artwork / 'Figure_6_parameter_sensitivity.png', 'Figure_6_parameter_sensitivity.png')
    copy_embed(artwork / 'Figure_6_parameter_sensitivity.png', 'Figure_6_parameter_sensitivity.png')

    # Supplementary snapshots figure.
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True)
    for ax, step in zip(axes.flat, snap_steps):
        snap = baseline['states'][step]
        Hn = snap['H'] / max(np.max(snap['H']), 1.0e-14)
        ax.plot(baseline['x'], snap['d'], color=defect_palette['blue'], label='d(x)')
        ax.plot(baseline['x'], Hn, color=defect_palette['gold'], linestyle='--', label='H(x) / max(H)')
        ax.set_title(f'Step {step}, U={snap["U"]:.4f}')
        ax.set_ylabel('Field value')
        ax.grid(True, axis='y')
    axes[1, 0].set_xlabel('x / L')
    axes[1, 1].set_xlabel('x / L')
    axes[0, 0].legend(frameon=False, ncol=2, loc='upper center')
    save_figure_all(fig, artwork / 'Supplementary_Figure_S1_snapshots')
    copy_figure_png(artwork / 'Supplementary_Figure_S1_snapshots.png', 'Supplementary_Figure_S1_snapshots.png')

    # Graphical abstract.
    fig = plt.figure(figsize=(13.28, 5.31))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.03, 0.965, 'A minimal, fully reproducible phase-field fracture benchmark in pure NumPy',
            fontsize=21.5, fontweight='bold', color=defect_palette['ink'], va='top')
    ax.text(0.03, 0.915,
            'Verification, length-scale sensitivity, and explicit energy monitoring for a one-dimensional AT2 benchmark',
            fontsize=11.8, color=defect_palette['muted'], va='top')

    cols = [
        (0.03, 0.10, 0.27, 0.74, defect_palette['light_blue'], 'Pure NumPy core',
         'Single Python script\nThomas solver and exact 1D equilibrium\nNo external FEM framework'),
        (0.365, 0.10, 0.27, 0.74, defect_palette['light_teal'], 'Verification and monitoring',
         f'Stationary profile: second-order convergence\nPeak-load error: {pct(err_base,2)} with defect\n{100.0 * err_beta0:.4f}% without defect\nFinal energy defect: {pct(base["final_energy_error_rel"],2)}'),
        (0.70, 0.10, 0.27, 0.74, defect_palette['light_gold'], 'Ready-to-upload package',
         'SoftwareX manuscript and title page\nSeparate artwork and graphical abstract\nREADME, notebook, LICENSE, and tables'),
    ]
    for x0, y0, w, h, fc, title, body in cols:
        patch = FancyBboxPatch((x0, y0), w, h,
                               boxstyle='round,pad=0.014,rounding_size=0.025',
                               linewidth=1.3, edgecolor=defect_palette['ink'], facecolor=fc)
        ax.add_patch(patch)
        ax.text(x0 + 0.03, y0 + h - 0.10, title, fontsize=15.5, fontweight='bold', va='top')
        ax.text(x0 + 0.03, y0 + h - 0.22, body, fontsize=10.7, va='top', color=defect_palette['ink'])

    # miniature visual cues
    x1 = np.linspace(0.09, 0.25, len(base['U']))
    y1 = 0.22 + 0.16 * (base['F'] / max(base['F']))
    ax.plot(x1, y1, color=defect_palette['blue'], linewidth=2.8)
    ax.fill_between(x1, 0.22, y1, color=defect_palette['light_purple'], alpha=0.85)
    ax.text(0.09, 0.145, 'load–displacement response', fontsize=11.0)

    xh_small = np.linspace(0.42, 0.58, len(x_full))
    y2a = 0.24 + 0.16 * d_ex_full
    y2b = 0.24 + 0.16 * d_num_full
    ax.plot(xh_small, y2a, color=defect_palette['gold'], linewidth=2.8)
    ax.plot(xh_small, y2b, color=defect_palette['blue'], linewidth=2.2, linestyle='--')
    ax.text(0.41, 0.145, 'stationary-profile check', fontsize=11.0)

    x3 = np.array([0.75, 0.79, 0.82, 0.85, 0.88, 0.91])
    y3 = np.array([0.25, 0.31, 0.36, 0.38, 0.39, 0.395])
    ax.plot(x3, y3, color=defect_palette['teal'], linewidth=2.8)
    ax.plot([0.75, 0.91], [0.25, 0.25], color=defect_palette['gray'], linewidth=1.4)
    ax.text(0.74, 0.145, 'reproducible artifact bundle', fontsize=11.0)
    save_figure_all(fig, artwork / 'Graphical_Abstract', dpi_png=300, dpi_tif=500, line_art=False)
    copy_figure_png(artwork / 'Graphical_Abstract.png', 'Graphical_Abstract.png')

    # Quick-profile metadata is written separately when quick_outdir is requested.

    summary = {
        'baseline_cfg': asdict(baseline_cfg),
        'baseline': {
            'peak_load': base['peak_load'],
            'peak_disp': base['peak_disp'],
            'avg_iterations': base['avg_iterations'],
            'max_iterations': base['max_iterations'],
            'final_energy_error_rel': base['final_energy_error_rel'],
            'max_energy_error_rel': base['max_energy_error_rel'],
            'peak_formula': peak_formula,
            'peak_error_beta0': err_beta0,
            'peak_error_defect': err_base,
            'rmse_beta0': rmse_beta0,
            'rmse_defect': rmse_base,
            'peak_step': peak_step,
            'max_defect_step': max_def_step,
            'max_defect_U': baseline['results'][base['imax']]['U'],
        },
        'stationary_rows': stationary_rows,
        'mesh_rows': mesh_rows,
        'k_rows': k_rows,
        'beta_rows': beta_rows,
        'l0_rows': l0_rows,
        'runtime_rows': runtime_rows,
        'paths': {
            'artwork': str(artwork),
            'figures_embed': str(figures_embed),
            'pub_dir': str(pub_dir),
            'quick_dir': str(quick_dir),
        }
    }
    save_json(summary, pub_dir / 'analysis_summary.json')
    return {
        'summary': summary,
        'baseline': baseline,
        'baseline_summary': base,
        'beta0': beta0,
        'beta0_summary': beta0_sum,
    }



def run_quick_profile(outdir: Path) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    quick_cfg = PF1DConfig(N=81)
    quick_res = simulate_bar(quick_cfg, schedule_mode='quick')
    quick_sum = baseline_summary(quick_res)
    metadata = {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'matplotlib': matplotlib.__version__,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'config': {'N': quick_cfg.N, 'schedule': 'quick'},
        'runtime_s': float(quick_res['runtime']),
        'peak_load': float(quick_sum['peak_load']),
        'peak_disp': float(quick_sum['peak_disp']),
        'avg_iterations': float(quick_sum['avg_iterations']),
    }
    (outdir / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description='Regenerate figures, tables, and regression data for the minimal phase-field fracture benchmark.')
    parser.add_argument('--outdir', type=str, default='outputs_publication', help='Output directory for the publication profile')
    parser.add_argument('--profile', choices=['publication', 'quick'], default='publication', help='Workflow profile to run')
    parser.add_argument('--artwork-dir', type=str, default=None, help='Optional separate directory for publication artwork exports')
    parser.add_argument('--figures-embed-dir', type=str, default=None, help='Optional directory for manuscript-embedded PNG copies')
    parser.add_argument('--quick-outdir', type=str, default=None, help='Optional directory for quick-profile metadata')
    args = parser.parse_args()

    if args.profile == 'quick':
        meta = run_quick_profile(Path(args.outdir))
        print(json.dumps(meta, indent=2))
        return

    summary = run_publication_bundle(
        Path(args.outdir),
        artwork_dir=Path(args.artwork_dir) if args.artwork_dir else None,
        figures_embed_dir=Path(args.figures_embed_dir) if args.figures_embed_dir else None,
        quick_outdir=Path(args.quick_outdir) if args.quick_outdir else None,
    )
    print(json.dumps(summary['summary']['baseline'], indent=2))


if __name__ == '__main__':
    main()
