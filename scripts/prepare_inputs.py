"""Input preparation: original iPhone HEIC photos -> upright JPG copies.

The originals are never modified. Two copies are written per photo:
  * <out-dir>/full/<name>.jpg   full resolution, EXIF orientation applied (for ORTUS / viewing)
  * <out-dir>/<name>_prep.jpg   longest side 1600 px (Lanczos) = the image given to DECA
DECA itself then detects the face (FAN, 68 landmarks), crops a square around it
(scale 1.25) and resizes the crop to 224x224 - that step is part of the original demo.

Usage: python scripts/prepare_inputs.py --in-dir <folder with frontal.HEIC, profile.HEIC> --out-dir inputs_prepared
"""
import argparse
import hashlib
import json
import os

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()


def find_original(folder, name):
    for f in os.listdir(folder):
        stem, ext = os.path.splitext(f)
        if stem.lower() == name and ext.lower() in ('.heic', '.jpg', '.jpeg', '.png'):
            return f
    raise FileNotFoundError(f'{name}.HEIC/.jpg not found in {folder}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--names', nargs='+', default=['frontal', 'profile'])
    ap.add_argument('--max-side', type=int, default=1600)
    a = ap.parse_args()
    os.makedirs(f'{a.out_dir}/full', exist_ok=True)
    log = {}
    for name in a.names:
        fname = find_original(a.in_dir, name)
        src = f'{a.in_dir}/{fname}'
        im = Image.open(src)
        exif = im.getexif()
        up = ImageOps.exif_transpose(im).convert('RGB')
        up.save(f'{a.out_dir}/full/{name}.jpg', quality=95)
        s = min(a.max_side / max(up.size), 1.0)
        prep = up.resize((round(up.width * s), round(up.height * s)), Image.LANCZOS) if s < 1 else up
        prep.save(f'{a.out_dir}/{name}_prep.jpg', quality=95)
        log[name] = dict(original=fname, md5=hashlib.md5(open(src, 'rb').read()).hexdigest(),
                         format=im.format, original_size=im.size, exif_orientation=exif.get(274, 1),
                         camera=exif.get(272), datetime=exif.get(306), upright_size=up.size,
                         scale=round(s, 5), prepared=f'{name}_prep.jpg', prepared_size=prep.size)
        print(name, log[name])
    json.dump(log, open(f'{a.out_dir}/preprocessing_log.json', 'w'), indent=2, default=str)


if __name__ == '__main__':
    main()
