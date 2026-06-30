"""
Phase 4 post-processing: stress extraction and 3D visualisation.

Stress computation
------------------
After solving K u = F for the nodal displacement vector u, the stress at any
point inside element e is:

  σ = D · B(ξ, η, ζ) · u_e

where B is the standard H8 strain-displacement matrix (Cook et al. eq. 3.1-8)
evaluated at natural coordinates (ξ, η, ζ), and u_e = u[element_dofs] is the
24-entry sub-vector of nodal displacements.  Note: even though stiffness was
assembled with Q6 (incompatible-mode) elements, the stress is still computed
from the regular B matrix applied to the solved nodal displacements.  The Q6
modes are internal (condensed out) and do not appear in u.

For each element we evaluate σ at the centroid (ξ=η=ζ=0) — a single
representative value per element, sufficient for visualisation and
peak-stress identification.  The Barlow point for superconvergent stress
recovery on a regular H8 mesh is the centroid, so this is not merely a
convenience choice.

Von Mises stress
----------------
For Voigt-notation stress  [σ_xx, σ_yy, σ_zz, τ_xy, τ_yz, τ_xz]:

  σ_VM = sqrt(0.5 · [(σ_xx − σ_yy)² + (σ_yy − σ_zz)² + (σ_zz − σ_xx)²
                      + 6(τ_xy² + τ_yz² + τ_xz²)])

This is the invariant measure of deviatoric stress used in the von Mises
yield criterion (distortion-energy theory, appropriate for ductile metals).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — never call plt.show()
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 (registers projection)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .element_h8 import shape_functions, jacobian, b_matrix


# ---------------------------------------------------------------------------
# Stress at element centroid
# ---------------------------------------------------------------------------

def compute_element_stresses(nodes, elements, D, u):
    """
    Compute the Voigt stress vector at the centroid of every element.

    Uses  σ = D · B(0,0,0) · u_e  where B is the standard H8 B-matrix.

    Parameters
    ----------
    nodes    : (N_nodes, 3) float
    elements : (N_elems, 8) int
    D        : (6, 6) constitutive matrix
    u        : (3*N_nodes,) displacement vector from solve

    Returns
    -------
    stress : (N_elems, 6) float  — Voigt stress [sxx, syy, szz, txy, tyz, txz] (Pa)
    """
    n_elems = elements.shape[0]
    stress  = np.zeros((n_elems, 6))

    # Pre-compute B at centroid (ξ=η=ζ=0) — same for all elements via isoparametric map
    for e, conn in enumerate(elements):
        coords  = nodes[conn]                        # (8, 3)
        u_elem  = np.empty(24)
        for i, n in enumerate(conn):
            u_elem[3*i : 3*i+3] = u[3*n : 3*n+3]

        # B at centroid
        _, dN_dnat    = shape_functions(0.0, 0.0, 0.0)
        _, _, Jinv    = jacobian(dN_dnat, coords)
        B             = b_matrix(dN_dnat, Jinv)    # (6, 24)

        stress[e] = D @ (B @ u_elem)               # (6,)

    return stress


def von_mises(stress):
    """
    Von Mises stress from Voigt stress array.

    Parameters
    ----------
    stress : (..., 6) float  — [..., sxx, syy, szz, txy, tyz, txz]

    Returns
    -------
    svm : (...,) float  — von Mises stress (Pa, always ≥ 0)
    """
    s = stress
    sxx, syy, szz = s[..., 0], s[..., 1], s[..., 2]
    txy, tyz, txz = s[..., 3], s[..., 4], s[..., 5]
    svm = np.sqrt(0.5 * ((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2
                         + 6.0 * (txy**2 + tyz**2 + txz**2)))
    return svm


def element_centroids(nodes, elements):
    """Return (N_elems, 3) physical centroid coordinates for each element."""
    return nodes[elements].mean(axis=1)


# ---------------------------------------------------------------------------
# 3D stress visualisation — outer surface, colour-mapped by von Mises
# ---------------------------------------------------------------------------

def plot_stress_3d(nodes, elements, stress, title, savepath, cmap="plasma"):
    """
    3D scatter of element centroids on the outer surface, colour-mapped
    by von Mises stress.

    Only elements whose centroid radius is ≥ 95% of the maximum node radius
    are shown (i.e. the outermost ring of elements), giving the most
    physically interpretable view of the stress field.

    Parameters
    ----------
    nodes    : (N_nodes, 3)
    elements : (N_elems, 8) int
    stress   : (N_elems, 6) float  — Voigt stress from compute_element_stresses
    title    : str
    savepath : str  path to save the figure (PNG)
    """
    svm      = von_mises(stress)          # (N_elems,)
    centroids = element_centroids(nodes, elements)   # (N_elems, 3)

    # Outer-surface elements: those with centroid radial position near R_o
    r_c      = np.sqrt(centroids[:, 0]**2 + centroids[:, 1]**2)
    r_thresh = 0.95 * r_c.max()
    outer    = r_c >= r_thresh

    xc, yc, zc = centroids[outer, 0], centroids[outer, 1], centroids[outer, 2]
    svm_out  = svm[outer]

    # Normalise for colour map
    vmin, vmax = svm_out.min(), svm_out.max()

    fig = plt.figure(figsize=(11, 8))
    ax  = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(xc, yc, zc,
                    c=svm_out, cmap=cmap,
                    vmin=vmin, vmax=vmax,
                    s=40, alpha=0.85, linewidths=0)

    cbar = fig.colorbar(sc, ax=ax, pad=0.12, shrink=0.65)
    cbar.set_label("Von Mises stress (Pa)", fontsize=10)

    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(title, fontsize=10)

    # Equal-aspect in x-y; exaggerate z slightly for readability
    ax.set_box_aspect([1, 1, 3])
    ax.view_init(elev=20, azim=-55)

    plt.tight_layout()
    plt.savefig(savepath, dpi=150)
    plt.close("all")


def plot_stress_3d_full(nodes, elements, stress, title, savepath, cmap="plasma"):
    """
    3D view of ALL element centroids (inner + outer wall), colour-mapped by
    von Mises stress.  Shows the through-wall stress gradient.
    """
    svm       = von_mises(stress)
    centroids = element_centroids(nodes, elements)

    vmin, vmax = svm.min(), svm.max()

    fig = plt.figure(figsize=(11, 8))
    ax  = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2],
                    c=svm, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=20, alpha=0.6, linewidths=0)

    cbar = fig.colorbar(sc, ax=ax, pad=0.12, shrink=0.65)
    cbar.set_label("Von Mises stress (Pa)", fontsize=10)

    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(title, fontsize=10)
    ax.set_box_aspect([1, 1, 3])
    ax.view_init(elev=20, azim=-55)

    plt.tight_layout()
    plt.savefig(savepath, dpi=150)
    plt.close("all")


# ---------------------------------------------------------------------------
# Axial profile plot: von Mises vs z
# ---------------------------------------------------------------------------

def plot_stress_axial_profile(nodes, elements, stress, title, savepath):
    """
    Plot peak and mean von Mises stress as a function of axial position z.

    For each unique z-value of element centroids, computes:
      - peak von Mises across all elements at that z
      - circumferential mean von Mises at that z

    This clearly shows where stress concentrates axially (expected: near z=0
    for the bending load case, where M(z) = F_lat*(L-z) is maximum).
    """
    svm       = von_mises(stress)
    centroids = element_centroids(nodes, elements)
    z_c       = centroids[:, 2]

    # Group by unique z-levels (one per axial element layer)
    z_unique = np.unique(np.round(z_c, 6))
    z_levels, peak_svm, mean_svm = [], [], []

    for z in z_unique:
        mask = np.abs(z_c - z) < 1e-5
        if mask.sum() == 0:
            continue
        z_levels.append(z)
        peak_svm.append(svm[mask].max())
        mean_svm.append(svm[mask].mean())

    z_levels = np.array(z_levels)
    peak_svm = np.array(peak_svm)
    mean_svm = np.array(mean_svm)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z_levels * 1e3, peak_svm / 1e3, "r-o", ms=4, lw=1.5, label="Peak σ_VM")
    ax.plot(z_levels * 1e3, mean_svm / 1e3, "b--s", ms=4, lw=1.5, label="Mean σ_VM")

    ax.set_xlabel("Axial position z (mm)")
    ax.set_ylabel("Von Mises stress (kPa)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(savepath, dpi=150)
    plt.close("all")


# ---------------------------------------------------------------------------
# Circumferential profile at z ≈ 0 (base): shows bending gradient
# ---------------------------------------------------------------------------

def plot_stress_circumferential(nodes, elements, stress, z_target, title, savepath):
    """
    Plot axial stress σ_zz and von Mises around the circumference at z ≈ z_target.

    For the bending load case (LC3), the stress varies sinusoidally around
    the circumference at the base: σ_z(θ) = σ_axial + σ_bending·cos(θ).
    The FEA result should recover this pattern.
    """
    centroids = element_centroids(nodes, elements)
    z_c = centroids[:, 2]

    # Find the axial layer closest to z_target
    z_unique = np.unique(np.round(z_c, 6))
    z_layer  = z_unique[np.argmin(np.abs(z_unique - z_target))]
    mask     = np.abs(z_c - z_layer) < 1e-5

    cx = centroids[mask, 0]
    cy = centroids[mask, 1]
    theta = np.degrees(np.arctan2(cy, cx))   # circumferential angle

    svm_ring = von_mises(stress[mask])
    szz_ring = stress[mask, 2]               # axial stress component σ_zz

    # Sort by angle for a clean line plot
    order   = np.argsort(theta)
    theta_s = theta[order]
    svm_s   = svm_ring[order]
    szz_s   = szz_ring[order]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    axes[0].plot(theta_s, szz_s / 1e3, "b-o", ms=3)
    axes[0].axhline(0, color="k", lw=0.8, ls="--")
    axes[0].set_ylabel("σ_zz (kPa)")
    axes[0].set_title(f"{title}\nAxial stress σ_zz at z ≈ {z_layer*1e3:.1f} mm")
    axes[0].grid(alpha=0.3)

    axes[1].plot(theta_s, svm_s / 1e3, "r-o", ms=3)
    axes[1].set_xlabel("Circumferential angle θ (°)")
    axes[1].set_ylabel("Von Mises σ_VM (kPa)")
    axes[1].set_title("Von Mises stress around circumference")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(savepath, dpi=150)
    plt.close("all")


# ---------------------------------------------------------------------------
# Load-case comparison bar chart
# ---------------------------------------------------------------------------

def plot_lc_comparison(lc_names, peak_svm_list, yield_stress, savepath):
    """
    Bar chart comparing peak von Mises stress across all load cases,
    with the material yield line and safety factors annotated.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    x    = np.arange(len(lc_names))
    bars = ax.bar(x, [s / 1e3 for s in peak_svm_list],
                  color=["steelblue", "darkorange", "firebrick"],
                  alpha=0.85, edgecolor="k", linewidth=0.8)

    # Yield line
    ax.axhline(yield_stress / 1e3, color="red", lw=1.8, ls="--",
               label=f"Yield strength ({yield_stress/1e6:.0f} MPa)")

    ax.set_xticks(x)
    ax.set_xticklabels(lc_names, fontsize=10)
    ax.set_ylabel("Peak von Mises stress (kPa)")
    ax.set_title("Phase 4 Load Case Comparison — Peak von Mises Stress", fontsize=11)

    # Annotate safety factors above each bar
    for bar, svm in zip(bars, peak_svm_list):
        sf = yield_stress / svm
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"SF = {sf:.0f}×",
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(savepath, dpi=150)
    plt.close("all")
