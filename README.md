# 3D Face Reconstruction from a Single 2D Image — DECA

Practical Assignment 5 (Computer Vision). One existing method, **DECA**, is configured and run on
two photographs of one person taken in the same session: a **frontal** and a **profile** view. Each photo
is reconstructed **separately**. Nothing is trained and no network code is written. The work is the
configuration, the runs, the visualisation and the analysis.

> **TODO (student) — subject of the photographs:** state honestly who is shown in `frontal.HEIC` /
> `profile.HEIC` and that this person agreed to the use of the photos. Delete this box afterwards.

| | |
|---|---|
| Method | **DECA**, *Detailed Expression Capture and Animation* (Feng, Feng, Black, Bolkart, SIGGRAPH 2021) |
| Original code | https://github.com/yfeng95/DECA, used at commit `a11554ae2a2b0f3998cf1fa94dd4db03babb34a2` (2023-02-22) |
| Face model | FLAME 2020, https://flame.is.tue.mpg.de |
| Where it ran | Google Colab (cloud), NVIDIA Tesla T4 GPU |
| Notebook | [`notebooks/Assignment5_DECA_Colab.ipynb`](notebooks/Assignment5_DECA_Colab.ipynb) |

---

## 1. Why DECA

The assignment offers three methods:

* **MICA** predicts a neutral, metric-scale identity shape.
* **DECA** predicts **facial shape, expression and fine surface detail**: a FLAME mesh (5023 vertices)
  plus a per-pixel displacement map for wrinkles and folds.
* **FaceLift** predicts a full-head 3D Gaussian representation for novel-view rendering.

DECA was chosen for three reasons:

1. **The output fits the analysis.** It gives an explicit mesh with separate *shape*, *expression*,
   *pose* and *detail* components. The task asks which proportions are preserved and which regions are
   predicted, and an explicit mesh can be rotated, measured and compared vertex by vertex between the
   two inputs. Both inputs share the same FLAME topology, so vertex *i* is the same point on both faces.
2. **It shows expression.** The frontal photo has a slight closed-mouth smile, and DECA separates
   expression from identity.
3. **It runs on a free T4 GPU** and produces meshes and renderings from its own demo script.

DECA is **not** metric. It uses an orthographic camera with an unknown scale (see §6.5).

---

## 2. Photographs and preprocessing

| file | view | camera | time | size |
|---|---|---|---|---|
| `frontal.HEIC` | frontal, looking at the camera | iPhone 17 Pro | 2026-12-09 15:34:02 | 4284×5712 |
| `profile.HEIC` | head turned ≈90°, face pointing to the **right** of the image | iPhone 17 Pro | 2026-12-09 15:34:12 | 4284×5712 |

Capture conditions: plain beige wall, indoor daylight, same session and about the same distance, no
filters, mouth closed. Hair is tied back, so the ears are visible in the profile view.

**The original photos are not in this repository.** They were submitted to ORTUS only.

Preprocessing, done by [`scripts/prepare_inputs.py`](scripts/prepare_inputs.py) and logged in
[`results/logs/preprocessing_log.json`](results/logs/preprocessing_log.json):

1. Read the HEIC with `pillow-heif`. The original files are never modified (MD5 hashes are logged).
2. Apply the EXIF orientation. It was 1 for both photos, so nothing was rotated.
3. Save a full-resolution upright JPG (quality 95). This copy is for viewing and ORTUS only.
4. Downscale to a longest side of **1600 px** (Lanczos, factor 0.28011) to give `frontal_prep.jpg` and
   `profile_prep.jpg` at 1200×1600. **These are the DECA inputs.** The reason is speed and memory:
   DECA works on a 224×224 face crop anyway.
5. No manual cropping, alignment, colour correction or retouching.

Inside DECA's demo (original code, unchanged), the FAN detector finds 68 landmarks. DECA then crops a
square of 1.25 × the landmark box around the face and resizes it to 224×224.

**Landmark check** (notebook Step 4, saved as `screenshots/landmark_check.png`; not published here
because it shows the photo): FAN found exactly one face in each image.

| input | mean landmark score | minimum | DECA face box (x0, y0, x1, y1) |
|---|---|---|---|
| frontal_prep.jpg | 0.863 | 0.794 | 452, 851, 722, 1116 |
| profile_prep.jpg | 0.853 | 0.646 | 394, 909, 630, 1170 |

In the profile, the landmarks of the hidden half of the face (far eye and eyebrow) collapse onto the
visible side.

> **Privacy:** images that contain the real photographs are not published. These are the landmark
> check, DECA's `*_vis.jpg` overview and the cross-view overlay. The notebook regenerates them, and they
> were submitted to ORTUS together with the original photos. This repository shows only the
> untextured grey mesh renders.

---

## 3. Environment

Everything ran in **Google Colab** (cloud) on 2026-12-09.

| item | version |
|---|---|
| GPU | NVIDIA Tesla T4, 15 GB, driver 580.82.07 |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 (CUDA 13.0, nvcc 13.0.88) |
| NumPy / SciPy | 2.4.6 / 1.16.3 |
| OpenCV / scikit-image | 5.1.0.95 / 0.25.2 |
| face-alignment (FAN) | 1.5.0 |
| kornia | 0.9.2 |
| chumpy | 0.70 (only needed to unpickle FLAME) |
| pillow-heif | from pip at run time (printed in notebook Step 8) |

DECA's own `requirements.txt` pins PyTorch 1.6 and older libraries, so it was **not** installed.
Colab's PyTorch was kept and only the missing packages were added:

```bash
pip install face-alignment yacs ninja kornia pillow-heif
pip install --no-build-isolation chumpy
```

### External assets (not in this repository, licence-restricted)

| asset | how to obtain | where it goes |
|---|---|---|
| **FLAME 2020** (`generic_model.pkl`) | Register (free) at https://flame.is.tue.mpg.de, accept the licence, then **Downloads → FLAME 2020** to get `FLAME2020.zip` | Put the zip in your Drive folder. The notebook extracts `generic_model.pkl` to `DECA/data/` |
| **DECA pretrained model** (`deca_model.tar`, 434 MB) | Google-Drive id `1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje`, the same as DECA's `fetch_data.sh`. Downloaded with `gdown` | `DECA/data/deca_model.tar` |
| FAN / S3FD weights | Downloaded automatically by `face-alignment` on first use | torch hub cache |

Model weights and FLAME files must not be redistributed, so they are deliberately absent. `.gitignore`
blocks `*.pkl`, `*.tar`, `*.zip` and `*.HEIC`.

---

## 4. How to reproduce

1. Put `frontal.HEIC`, `profile.HEIC` and `FLAME2020.zip` into one Google Drive folder. The default is
   `MyDrive/Computer_Vision/Assignment_5/`; change `A5_DIR` in Step 0 if yours differs.
2. Open [`notebooks/Assignment5_DECA_Colab.ipynb`](notebooks/Assignment5_DECA_Colab.ipynb) in Colab
   and choose **Runtime → Change runtime type → T4 GPU**.
3. Run all cells (about 10 minutes). The notebook writes the scripts from [`scripts/`](scripts), then:

| step | what it does |
|---|---|
| 0 | mount Drive, set paths, check the GPU |
| 1 | write `scripts/*.py` to `/content/a5_scripts/` |
| 2 | clone DECA at the pinned commit, install packages, run [`apply_colab_patches.py`](scripts/apply_colab_patches.py), fetch `deca_model.tar`, extract FLAME |
| 3 | `prepare_inputs.py`: HEIC to upright 1600 px JPG |
| 4 | landmark check with DECA's FAN detector |
| 5 | **DECA's original demo script**, once per photo (commands below) |
| 6 | `render_multiview.py`: labelled screenshots from 6 viewpoints, plus the frontal-vs-profile difference |
| 7 | `crossview_check.py`: frontal-input mesh projected onto the real profile photo |
| 8 | print software versions |

Reconstruction commands, run from the DECA repo root and saved in
[`results/run_commands.txt`](results/run_commands.txt):

```bash
python demos/demo_reconstruct.py -i <A5_DIR>/inputs_prepared/frontal_prep.jpg -s <A5_DIR>/results/deca_frontal --device cuda --iscrop True --detector fan --rasterizer_type standard --saveObj True --saveVis True --saveKpt True --saveDepth True --saveImages True --saveMat True --useTex False --extractTex True --render_orig True
```

```bash
python demos/demo_reconstruct.py -i <A5_DIR>/inputs_prepared/profile_prep.jpg -s <A5_DIR>/results/deca_profile --device cuda --iscrop True --detector fan --rasterizer_type standard --saveObj True --saveVis True --saveKpt True --saveDepth True --saveImages True --saveMat True --useTex False --extractTex True --render_orig True
```

Settings: crop on (`--iscrop True`, FAN detector, scale 1.25, 224 px), the standard CUDA rasterizer,
and no FLAME albedo texture (`--useTex False`; the albedo model is a separate download). Runtime on the
T4 was 132 s for frontal (including the one-off rasterizer compile) and 44 s for profile.

### Output locations (in `<A5_DIR>/results/`)

| path | content |
|---|---|
| `deca_<name>/<name>_prep/<name>_prep.obj` | coarse FLAME mesh: shape, expression and pose (5023 vertices, 9976 faces) |
| `deca_<name>/<name>_prep/<name>_prep_detail.obj` | dense mesh with DECA detail displacements (59315 vertices, 117380 faces) |
| `deca_<name>/<name>_prep/<name>_prep.mat` | vertices, projected vertices, landmarks, normals, displacement map |
| `deca_<name>/<name>_prep_vis.jpg` | DECA's own visualisation |
| `deca_<name>_log.txt`, `run_commands.txt` | run logs and exact commands |
| `screenshots/*.png` | the figures in this README |

### Changes to the original DECA code

No change to the network, the weights or the algorithm. Only compatibility patches for current library
versions are applied, all by [`scripts/apply_colab_patches.py`](scripts/apply_colab_patches.py). The
script is idempotent, and the full diff against the original commit is in
[`docs/deca_changes.diff`](docs/deca_changes.diff).

| file | change | reason |
|---|---|---|
| `decalib/deca.py`, `decalib/trainer.py`, `decalib/utils/trainer.py` | `torch.load(..., weights_only=False)` | PyTorch ≥ 2.6 refuses to unpickle `deca_model.tar` by default |
| `decalib/utils/util.py` | `np.float/np.int/np.bool` → `float/int/bool` | aliases removed in NumPy ≥ 1.24 |
| `decalib/datasets/detectors.py` | `LandmarksType._2D` → `LandmarksType.TWO_D` | renamed in face-alignment ≥ 1.4 |
| `decalib/utils/tensor_cropper.py` | `kornia.geometry.transform.imgwarp` → `kornia.geometry.transform` | private module path changed in kornia |
| `decalib/utils/renderer.py` | CUDA flags `-std=c++14 -ccbin=gcc-7` → `-std=c++20` | there is no gcc-7 on Colab; ATen in PyTorch 2.14 requires C++20 |
| `decalib/utils/renderer.py` | `from standard_rasterize_cuda import …` → attribute of the module returned by `load()` | new `cpp_extension.load` does not register the module in `sys.modules` |
| `decalib/utils/rasterizer/standard_rasterize_cuda_kernel.cu` | `.data<T>()` → `.data_ptr<T>()` (18×), `AT_DISPATCH(x.type())` → `x.scalar_type()` (4×) | removed/deprecated ATen API |
| installed `chumpy` package | drop `from numpy import bool, int, …`; `getargspec` → `getfullargspec` | NumPy 2 / Python 3.13 incompatibility; chumpy is only used to load FLAME |

Own code in this repository, not part of DECA:
* `prepare_inputs.py`
* `mesh_utils.py`, `render_multiview.py`: a small NumPy/Matplotlib renderer (painter's algorithm, no
  OpenGL), plus pose normalisation by Kabsch alignment to the FLAME template.
* `crossview_check.py`

---

## 5. Results

Both photographs were reconstructed. The profile input did **not** cause a detection or reconstruction
failure, but it has clear limitations (see §6.3).

### 5.1 DECA's own visualisation (ORTUS only)

DECA writes `deca_<name>/<name>_prep_vis.jpg`. Its panels are: cropped input · FAN landmarks · DECA's
fitted landmarks · coarse shape · shape with detail · depth. These panels contain the photo, so they
were submitted to ORTUS and are not shown here. What they show:

* **frontal.HEIC:** the fitted landmarks agree with the detector everywhere. A few jaw-contour points
  are slightly off.
* **profile.HEIC:** the jaw-contour landmarks, the far eye and the far eyebrow disagree with the
  detector (drawn red in DECA's figure). The far eye and eyebrow are not visible in the photo at all.

### 5.2 Multi-view screenshots

The estimated head pose is removed (Kabsch alignment to the FLAME template), so both results are shown
in the same canonical orientation. Top row: coarse FLAME mesh. Bottom row: mesh with DECA's detail
displacements.

![frontal multiview](results/screenshots/frontal_input_multiview.png)
*Result from **frontal.HEIC**. Pose removed: 13.1° (yaw ≈ 1.2°).*

![profile multiview](results/screenshots/profile_input_multiview.png)
*Result from **profile.HEIC**. Pose removed: 74.6° (yaw ≈ −72.6°).*

### 5.3 Frontal-input vs profile-input mesh

Both meshes share the 5023-vertex FLAME topology, so they can be compared vertex by vertex after
pose removal.

![difference](results/screenshots/frontal_vs_profile_difference.png)

| | value (FLAME model units, **not** calibrated mm) |
|---|---|
| median vertex distance | 0.0021 |
| 95th percentile | 0.0048 |
| maximum | 0.0073 |
| head bounding box, frontal / profile | 0.216×0.319×0.227 / 0.221×0.323×0.229 |

The differences are largest at the mouth corners, chin, under the jaw and at the neck, and smallest at
the eyes, nose bridge and forehead.

### 5.4 Cross-view check: does the frontal result predict the real profile?

The mesh reconstructed **only from the frontal photo** is placed in the head pose DECA estimated for
the profile photo. It is then projected with DECA's camera and crop transform onto the **real profile
photograph**.

The overlay figure (`screenshots/crossview_frontal_mesh_on_profile_photo.png`, notebook Step 7) shows
the photo, so it was submitted to ORTUS and is not published here. In it, the cyan outline is the mesh
from profile.HEIC (fitted to this photo) and the red outline is the mesh from frontal.HEIC (it never
saw this view). Both lines follow the forehead, nose, lips and chin of the photo closely. Both lie
inside the hair (FLAME has no hair), and the red line runs slightly inside the cyan one at the chin.

Front edge of the face, compared row by row over the 261 px tall face box (brow to chin):

| | value |
|---|---|
| mean signed difference | −2.9 px (frontal mesh slightly behind) |
| mean absolute difference | **3.5 px = 1.3 % of face height** |
| maximum | 11 px, at the chin / under-jaw |
| whole-head silhouette IoU | 0.956 |

---

## 6. Analysis

### 6.1 What appears preserved

* **Facial outline and proportions** (frontal input): the round-oval face, wide cheeks and full lower
  face; the relative positions of eyes, nose and mouth; the straight eyebrow line; the short, rounded
  nose tip.
* **Expression:** the slight closed-mouth smile in `frontal.HEIC` is reproduced by DECA's expression
  and jaw parameters. In the profile result the mouth is nearly neutral.
* **Profile line** (profile input): forehead slope, nose bridge and nose-tip projection, lips and chin
  follow the photographed silhouette closely (cyan line in §5.4).
* **Consistency between views:** the frontal-only mesh, put into the profile pose, matches the profile
  silhouette to within 1.3 % of face height on average. The upper face (forehead, nose, eyes) is the
  most stable part of the two reconstructions.

### 6.2 Differences and defects, and their likely causes

* **No hair.** FLAME is a bald head model, so the hairline, the ponytail and the hair volume are
  missing. The skull outline lies *inside* the hair in the profile photo. This is a limit of the model,
  not of the photos.
* **The profile result looks more generic** (more "average face", less round). Half of the face is
  hidden, so DECA has less identity evidence and the shape regresses towards the FLAME mean. *Cause:
  pose / occlusion.*
* **Mouth, chin and jaw differ most between the runs.** Partly this is expression (smile vs. neutral),
  and partly the jaw and under-chin region, which DECA constrains weakly in either view. *Cause:
  expression and pose.*
* **Neck.** Large differences at the neck appear because FLAME's neck follows the estimated head pose
  and the neck is outside DECA's face crop. *Cause: crop region, not a real anatomical difference.*
* **Detail layer.** The displacement map adds forehead and cheek creases, plus some fine streaks near
  the ears and temples. These are partly lighting and skin texture interpreted as geometry, not
  verified wrinkles. *Cause: image quality, shading and shadows.*
* **Ears** are close to the FLAME template ear. They are small in the crop, and in the frontal photo
  partly covered by hair. *Cause: occlusion and low resolution.*
* **Underestimated profile pose.** DECA estimated about 73° of yaw for a photo taken at roughly 90°.
  FAN's landmarks for the hidden half collapse onto the visible side (§2), and DECA's training data
  contains few true profiles.

### 6.3 Frontal input vs profile input

Both inputs ran end to end; neither failed. FAN found the face in the profile photo, mean landmark
score 0.853 versus 0.863 for frontal. The profile is still **outside the conditions DECA handles well**:

* landmarks of the invisible half are hallucinated;
* the yaw is underestimated;
* the identity shape is less specific, with differences of up to 0.0073 model units, concentrated at
  the mouth, chin and jaw.

The frontal input constrains face **width** and the left-right layout well, and the profile input
constrains **depth along the profile line** (nose projection, chin, forehead slope). Neither is used to
correct the other: DECA is a single-image method, and the two results are kept separate.

### 6.4 Regions that are predicted, not observed

* **From the frontal photo:** all depth (z) information, i.e. how far the nose, lips and chin project,
  the cheek curvature and the eye-socket depth. Also the ears (partly hidden by hair), the back and top
  of the skull, and under the chin.
* **From the profile photo:** the entire far half of the face (far eye, cheek and ear), the face
  **width** and left-right symmetry, and the back of the head.
* **For both:** the skull under the hair, the neck, the inside of the mouth, and the eyeballs (template
  geometry).

All of these come from the FLAME statistical prior and DECA's learned regression, not from pixels.

### 6.5 Visual plausibility is not geometric accuracy

The renders are smooth and rotate convincingly, and the frontal mesh even matches the real profile
silhouette. That shows **plausibility and cross-view consistency, not correct physical dimensions**:

* DECA uses an **orthographic camera with an unknown scale**. The mesh is in FLAME model units, and its
  absolute size comes from the model prior, not from the photo. **No millimetre values are reported.**
* The cross-view check (§5.4) borrows the pose estimated from the profile photo. It compares two DECA
  outputs projected on a photo, not a measurement. It also only tests the silhouette, which is one 2D
  curve.

**Proposed independent check:** make a calibrated 3D scan of the same face, for example with a
structured-light / TrueDepth face scanner or multi-view photogrammetry that includes a printed scale
bar. Then:

1. Align the DECA mesh to the scan with ICP, allowing a scale factor.
2. Report the per-vertex surface distance for the face region and the estimated scale.
3. Compare **scale-free ratios** measured with a calliper on the person against the same ratios on the
   mesh. Examples: nose projection / face width, mouth width / interpupillary distance, chin depth /
   face height.

A cheaper partial check is a third photograph at 45°, which neither run saw, compared against the
projected silhouettes and landmarks.

---

## 7. Known errors and limitations

* The profile reconstruction has hallucinated hidden-side landmarks and an underestimated yaw (about
  73° instead of about 90°). It is reported as a successful but limited result, **not** as equivalent
  to the frontal one.
* There is no metric scale. The size and distance values are in FLAME units, and the pixel comparisons
  refer only to the 1200×1600 profile image.
* There is no texture/albedo (`--useTex False`, since the FLAME albedo model is a separate download).
* The compatibility patches were tested only on the Colab environment listed in §3. A future Colab
  image may need further API patches.
* Errors met during setup, all fixed by the patches in §4: missing `kornia`; the C++20 requirement of
  ATen; `standard_rasterize_cuda` not in `sys.modules`; and the UV-seam vertex split when loading OBJ
  files with trimesh (solved with an own OBJ reader).

---

## 8. Repository layout

```
README.md
notebooks/Assignment5_DECA_Colab.ipynb   complete Colab pipeline (Steps 0-8)
scripts/apply_colab_patches.py           compatibility patches for DECA + chumpy
scripts/prepare_inputs.py                HEIC -> upright JPG, 1600 px DECA input
scripts/mesh_utils.py                    OBJ reader, Kabsch pose removal, NumPy/Matplotlib renderer
scripts/render_multiview.py              labelled 6-view screenshots + frontal-vs-profile comparison
scripts/crossview_check.py               frontal mesh projected onto the real profile photo
docs/deca_changes.diff                   exact diff of the patches against DECA commit a11554ae
results/run_commands.txt                 exact reconstruction commands
results/logs/                            DECA run logs, preprocessing log
results/screenshots/                     figures used in this README
```

---

## 9. References and AI assistance

* Y. Feng, H. Feng, M. J. Black, T. Bolkart. *Learning an Animatable Detailed 3D Face Model from
  In-The-Wild Images.* ACM TOG (SIGGRAPH) 2021. Code: https://github.com/yfeng95/DECA (licence: see the
  original repo, non-commercial scientific use).
* T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. *Learning a model of facial shape and expression
  from 4D scans (FLAME).* ACM TOG 2017. https://flame.is.tue.mpg.de
* A. Bulat, G. Tzimiropoulos. *How far are we from solving the 2D & 3D face alignment problem?* ICCV
  2017. `face-alignment` package: https://github.com/1adrianb/face-alignment
* Libraries: PyTorch, kornia, NumPy, SciPy, OpenCV, Matplotlib, pillow-heif, chumpy.

**AI assistance (draft, please review and edit in your own words):** Claude (Anthropic), used as
a coding assistant in Claude Code. It helped diagnose the installation errors and write the
compatibility patches, the preprocessing and visualisation scripts and the Colab notebook, and it
drafted this README. All runs were executed by me in Google Colab, the photographs were taken by me,
and the outputs and analysis were checked by me.
