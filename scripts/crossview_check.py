"""Cross-view consistency check: the mesh reconstructed ONLY from frontal.HEIC is put into the
head pose DECA estimated for profile.HEIC and projected onto the real profile photograph.
Its silhouette is compared with the silhouette of the mesh fitted to the profile photo.

Needs the DECA repo (for its own crop transform) and the outputs of render_multiview.py.
Usage: python scripts/crossview_check.py --deca-dir /content/DECA --prep-dir inputs_prepared --results-dir results
"""
import argparse
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from PIL import Image

from mesh_utils import kabsch, load_flame_template, read_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deca-dir', default='/content/DECA')
    ap.add_argument('--prep-dir', required=True)
    ap.add_argument('--results-dir', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.deca_dir)
    from decalib.datasets.datasets import TestData
    from decalib.datasets.detectors import FAN

    img_path = f'{a.prep_dir}/profile_prep.jpg'
    sample = TestData(img_path, iscrop=True, face_detector='fan')[0]
    tform = np.asarray(sample['tform'].numpy())          # original px -> crop px (224)
    CROP = sample['image'].shape[-1]

    mat = sio.loadmat(f'{a.results_dir}/deca_profile/profile_prep/profile_prep.mat')
    Vp_posed = mat['verts'].reshape(-1, 3)[:5023]
    tv = mat['trans_verts'].reshape(-1, 3)[:5023]        # orthographic projection, crop coords in [-1, 1]
    Xh = np.c_[Vp_posed, np.ones(len(Vp_posed))]
    Aff, *_ = np.linalg.lstsq(Xh, tv[:, :2], rcond=None)  # exact for an orthographic camera
    print('affine fit residual (should be ~0):', np.abs(Xh @ Aff - tv[:, :2]).max())
    Tinv = np.linalg.inv(tform)

    def to_px(V):
        crop = ((np.c_[V, np.ones(len(V))] @ Aff) + 1) / 2 * CROP
        return (np.c_[crop, np.ones(len(crop))] @ Tinv.T)[:, :2]

    aligned = np.load(f'{a.results_dir}/aligned_coarse_vertices.npz')
    Vc_prof, Fc = read_obj(f'{a.results_dir}/deca_profile/profile_prep/profile_prep.obj')
    T = load_flame_template(f'{a.deca_dir}/data/generic_model.pkl')
    Rp, mup = kabsch(Vc_prof, T)
    Vf_in_prof_pose = aligned['frontal'] @ Rp + mup      # frontal-input shape in the profile pose

    img = np.array(Image.open(img_path)); H, W = img.shape[:2]
    P_prof, P_front = to_px(Vp_posed), to_px(Vf_in_prof_pose)

    def mask_of(px):
        m = np.zeros((H, W), np.uint8)
        for f in Fc:
            cv2.fillConvexPoly(m, np.round(px[f]).astype(np.int32), 1)
        return m
    m_p, m_f = mask_of(P_prof), mask_of(P_front)

    fig, axes = plt.subplots(1, 2, figsize=(15, 9))
    x0, x1 = P_prof[:, 0].min() - 60, min(W, P_prof[:, 0].max() + 80)
    y0, y1 = max(0, P_prof[:, 1].min() - 60), min(H, P_prof[:, 1].max() + 60)
    for ax, (col, lab) in zip(axes, [('cyan', 'mesh from profile.HEIC (fitted to this photo)'),
                                     ('red', 'mesh from frontal.HEIC (never saw this view)')]):
        ax.imshow(img)
        for mm, cc in [(m_p, 'cyan'), (m_f, 'red')]:
            c = max(cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
            ax.plot(c[:, 0], c[:, 1], color=cc, lw=2 if cc == col else 0.8, alpha=1 if cc == col else 0.5)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis('off')
        ax.set_title(lab, color='teal' if col == 'cyan' else col)
    fig.suptitle('Cross-view check on the REAL profile photo (profile.HEIC): '
                 'cyan = profile-input mesh, red = frontal-input mesh', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{a.results_dir}/screenshots/crossview_frontal_mesh_on_profile_photo.png', dpi=120); plt.close()

    left, top, right, bot = [int(round(v)) for v in FAN().run(img)[0]]   # DECA's 68-landmark face box
    rows = [y for y in range(top, bot) if m_p[y].any() and m_f[y].any()]
    fe_p = np.array([np.nonzero(m_p[y])[0].max() for y in rows])
    fe_f = np.array([np.nonzero(m_f[y])[0].max() for y in rows])
    d = fe_f - fe_p
    print(f'image {W}x{H} | face box rows {top}-{bot} ({bot - top} px) | rows compared {len(rows)}')
    print(f'front edge frontal-mesh minus profile-mesh: mean {d.mean():+.1f} px, mean |d| {np.abs(d).mean():.1f} px, '
          f'max |d| {np.abs(d).max():.0f} px at row {rows[int(np.argmax(np.abs(d)))]} '
          f'({100 * np.abs(d).mean() / (bot - top):.1f}% of face height)')
    print(f'silhouette IoU (whole head, inside image): {(m_p & m_f).sum() / (m_p | m_f).sum():.3f}')


if __name__ == '__main__':
    main()
