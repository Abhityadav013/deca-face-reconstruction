"""Compatibility patches that make the original DECA code (commit a11554ae, Feb 2023)
run on a current Google Colab runtime (Python 3.13, NumPy 2.x, PyTorch 2.14 + CUDA 13).

Every patch is a regex replacement, is idempotent (safe to run twice) and is logged.
Nothing in the network architecture, the pretrained weights or the reconstruction
algorithm is changed - only API renames / build settings of newer library versions.

Usage:  python scripts/apply_colab_patches.py --deca-dir /content/DECA
"""
import argparse
import glob
import importlib.util
import os
import re

LOG = []


def patch(path, pattern, repl, label, flags=re.M):
    src = open(path).read()
    new, n = re.subn(pattern, repl, src, flags=flags)
    if n:
        open(path, 'w').write(new)
    LOG.append((label, path, n))


def patch_chumpy():
    """chumpy 0.70 is needed only to unpickle FLAME's generic_model.pkl."""
    spec = importlib.util.find_spec('chumpy')          # locate without importing (import itself fails)
    if spec is None:
        print('chumpy not installed - skipped'); return
    d = os.path.dirname(spec.origin)
    patch(f'{d}/__init__.py',
          r'^from numpy import bool, int, float, complex, object, unicode, str, nan, inf$',
          'from numpy import nan, inf',
          'chumpy: NumPy type aliases removed in NumPy >= 1.24')
    patch(f'{d}/ch.py', r'inspect\.getargspec\b', 'inspect.getfullargspec',
          'chumpy: inspect.getargspec removed in Python 3.11')


def patch_deca(deca):
    lib = f'{deca}/decalib'
    for py in glob.glob(f'{lib}/**/*.py', recursive=True):
        patch(py, r'LandmarksType\._2D', 'LandmarksType.TWO_D',
              'face_alignment >= 1.4 renamed LandmarksType._2D')
        patch(py, r'torch\.load\((?![^)]*weights_only)([^)]*)\)', r'torch.load(\1, weights_only=False)',
              'torch >= 2.6: weights_only=True by default breaks deca_model.tar')
        patch(py, r'\bnp\.(float|int|bool)\b(?![\w])', r'\1',
              'NumPy >= 1.24 removed np.float/np.int/np.bool')
    patch(f'{lib}/utils/tensor_cropper.py',
          r'from kornia\.geometry\.transform\.imgwarp import', 'from kornia.geometry.transform import',
          'kornia 0.9: use public kornia.geometry.transform API')
    # --- standard CUDA rasterizer (JIT-compiled by torch.utils.cpp_extension.load) ---
    patch(f'{lib}/utils/renderer.py', r"extra_cuda_cflags\s*=\s*\[(?!'-std=c\+\+20'\])[^\]]*\]",
          "extra_cuda_cflags=['-std=c++20']",
          'renderer: gcc-7 / -std=c++14 flags -> -std=c++20 (required by ATen in torch 2.14)')
    patch(f'{lib}/utils/renderer.py',
          r'^(\s*)from standard_rasterize_cuda import standard_rasterize\s*$',
          r'\1standard_rasterize = standard_rasterize_cuda.standard_rasterize',
          'renderer: new torch load() no longer registers the module in sys.modules')
    for src in glob.glob(f'{lib}/utils/rasterizer/*.cu') + glob.glob(f'{lib}/utils/rasterizer/*.cpp'):
        patch(src, r'\.data<', '.data_ptr<', 'rasterizer: Tensor.data<T>() -> data_ptr<T>()')
        patch(src, r'(AT_DISPATCH_\w+\(\s*[\w\.]+?)\.type\(\)', r'\1.scalar_type()',
              'rasterizer: AT_DISPATCH(x.type()) -> x.scalar_type()')
        patch(src, r'\bAT_CHECK\b', 'TORCH_CHECK', 'rasterizer: AT_CHECK -> TORCH_CHECK')
        patch(src, r'(\w+)\.type\(\)\.is_cuda\(\)', r'\1.is_cuda()', 'rasterizer: type().is_cuda() -> is_cuda()')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--deca-dir', default='/content/DECA')
    ap.add_argument('--skip-chumpy', action='store_true')
    a = ap.parse_args()
    if not a.skip_chumpy:
        patch_chumpy()
    patch_deca(a.deca_dir)
    print('PATCHES (replacements | file | reason):')
    for label, path, n in LOG:
        if n:
            print(f'  {n:3d} | {path.replace(a.deca_dir + "/", "DECA/")} | {label}')
    print('(0 replacements everywhere on a second run = already patched)')
