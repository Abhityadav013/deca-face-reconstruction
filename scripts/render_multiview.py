"""Labelled multi-view screenshots of DECA's saved meshes + frontal-vs-profile comparison.

For each input the coarse FLAME mesh (<name>_prep.obj) and the detail mesh
(<name>_prep_detail.obj) are pose-normalised (Kabsch to the FLAME template) and
rendered from 6 viewpoints.

Usage: python scripts/render_multiview.py --results-dir results --flame-pkl DECA/data/generic_model.pkl
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mesh_utils import kabsch, load_flame_template, read_obj, render, rot

VIEWS = [(0, 0, 'front'), (45, 0, '3/4 left'), (90, 0, 'side left'),
         (-45, 0, '3/4 right'), (-90, 0, 'side right'), (0, -35, 'from below (jaw/chin)')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', required=True, help='folder containing deca_frontal/ and deca_profile/')
    ap.add_argument('--flame-pkl', required=True)
    ap.add_argument('--names', nargs='+', default=['frontal', 'profile'])
    a = ap.parse_args()
    shots = f'{a.results_dir}/screenshots'; os.makedirs(shots, exist_ok=True)
    T = load_flame_template(a.flame_pkl)

    aligned = {}
    for name in a.names:
        d = f'{a.results_dir}/deca_{name}/{name}_prep'
        Vc, Fc = read_obj(f'{d}/{name}_prep.obj')
        Vd, Fd = read_obj(f'{d}/{name}_prep_detail.obj')
        R, mu = kabsch(Vc, T)
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        yaw = np.degrees(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])))
        print(f'{name}: coarse {len(Vc)} verts/{len(Fc)} faces | detail {len(Vd)} verts/{len(Fd)} faces | '
              f'pose rotation removed {ang:.1f} deg (yaw ~{yaw:.1f} deg)')
        meshes = {'coarse FLAME shape': ((Vc - mu) @ R.T, Fc),
                  'with DECA detail displacements': ((Vd - mu) @ R.T, Fd)}
        aligned[name] = meshes['coarse FLAME shape'][0]
        fig, axes = plt.subplots(2, 6, figsize=(22, 8.5), facecolor='black')
        for r, (mlabel, (V, F)) in enumerate(meshes.items()):
            for c, (yw, pt, vlabel) in enumerate(VIEWS):
                render(axes[r, c], V, F, yw, pt)
                axes[r, c].set_title(f'{vlabel}\n{mlabel}', color='white', fontsize=10)
        fig.suptitle(f'INPUT: {name}.HEIC  →  DECA reconstruction (head pose removed, rendered from 6 viewpoints)',
                     color='white', fontsize=15)
        plt.tight_layout()
        plt.savefig(f'{shots}/{name}_input_multiview.png', dpi=110, facecolor='black'); plt.close()

    if {'frontal', 'profile'} <= set(aligned):
        A, B = aligned['frontal'], aligned['profile']
        dist = np.linalg.norm(A - B, axis=1)
        print(f'vertex distance frontal vs profile (FLAME units): median {np.median(dist):.4f}, '
              f'p95 {np.percentile(dist, 95):.4f}, max {dist.max():.4f} | '
              f'bbox frontal {np.ptp(A, 0).round(3)} profile {np.ptp(B, 0).round(3)}')
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, (yw, lab) in zip(axes, [(0, 'front'), (90, 'side left'), (-90, 'side right')]):
            P = A @ rot(yw, 0).T; o = np.argsort(P[:, 2])
            s = ax.scatter(P[o, 0], P[o, 1], c=dist[o], s=2, cmap='inferno', vmin=0, vmax=np.percentile(dist, 99))
            ax.set_aspect('equal'); ax.axis('off'); ax.set_title(f'{lab}: |frontal − profile| per vertex')
        plt.colorbar(s, ax=axes, shrink=0.7, label='distance (FLAME units, NOT calibrated mm)')
        plt.savefig(f'{shots}/frontal_vs_profile_difference.png', dpi=110, bbox_inches='tight'); plt.close()
        np.savez(f'{a.results_dir}/aligned_coarse_vertices.npz', frontal=A, profile=B)


if __name__ == '__main__':
    main()
