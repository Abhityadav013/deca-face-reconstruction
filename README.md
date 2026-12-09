# 3D face reconstruction from a single photo with DECA

Practical Assignment 5, Computer Vision.

For this assignment I ran an existing single-image face reconstruction method on two of my own photographs:
one frontal and one profile. I used **DECA** (https://github.com/yfeng95/DECA) in Google Colab. I did not
train anything or change the network. My work was getting the 2023 code to run on a current Colab runtime,
preparing the photos, running DECA's demo on each photo separately, rendering the meshes from several
viewpoints and comparing the two results.

The photos show my sister. I took both pictures with my iPhone in one session, and she agreed to their use
for this assignment. The original photos are only submitted to ORTUS and are not in this repository.

- Original code: https://github.com/yfeng95/DECA, commit `a11554ae2a2b0f3998cf1fa94dd4db03babb34a2` (22 Feb 2023)
- Face model: FLAME 2020, https://flame.is.tue.mpg.de
- Everything ran in Google Colab on a Tesla T4 GPU
- The whole pipeline is in [`notebooks/Assignment5_DECA_Colab.ipynb`](notebooks/Assignment5_DECA_Colab.ipynb)

## 1. Why I chose DECA

MICA focuses on a neutral identity shape at metric scale, and FaceLift produces a 3D Gaussian head for
rendering new views. DECA gives a FLAME mesh where shape, expression, head pose and fine detail
(a displacement map for wrinkles and folds) are separate. I chose it for three reasons:

1. I wanted an explicit mesh that I can rotate and compare. Both reconstructions use the same FLAME
   topology (5023 vertices), so vertex number *i* is the same point of the face in both. That made a direct
   frontal-vs-profile comparison possible.
2. My frontal photo has a slight smile, and DECA models expression separately from identity.
3. It runs on the free Colab T4 GPU, and its demo script already saves meshes and visualisations.

The downside is that DECA has no real scale. It uses an orthographic camera, so I can't get physical sizes
from it (more on this in section 6).

## 2. Photos and preprocessing

| file | view | taken |
|---|---|---|
| `frontal.HEIC` | looking straight at the camera | iPhone 17 Pro, 9 Dec 2026, 15:34:02, 4284×5712 |
| `profile.HEIC` | head turned about 90°, face pointing to the right of the image | iPhone 17 Pro, 9 Dec 2026, 15:34:12, 4284×5712 |

Both were taken against a plain beige wall in daylight, from about the same distance, without filters.
The mouth is closed, but the frontal photo has a slight smile, so the expression is not fully neutral.
Her hair was tied back, so the ear is visible in the profile.

Preprocessing is done by [`scripts/prepare_inputs.py`](scripts/prepare_inputs.py). Its log, with MD5 hashes
of the originals, is in [`results/logs/preprocessing_log.json`](results/logs/preprocessing_log.json).

1. I read the HEIC files with `pillow-heif` and never modified the originals.
2. I applied the EXIF orientation. It was 1 for both photos, so nothing actually rotated.
3. I saved a full-size upright JPG of each photo. These are the copies I uploaded to ORTUS.
4. I scaled the images down to a longest side of 1600 px (Lanczos, factor 0.28011), giving 1200×1600.
   These `*_prep.jpg` files are what DECA got. DECA works on a 224×224 face crop anyway, and the full
   24 MP images only made face detection slow.

There was no manual cropping, alignment or colour correction. The face crop happens inside DECA's demo:
the FAN detector finds 68 landmarks, and DECA cuts a square 1.25 times the landmark box and resizes it to
224×224.

Before running DECA, I checked whether the detector could find the face in both photos (notebook step 4):

| input | faces found | mean landmark score | lowest score | face box (x0, y0, x1, y1) |
|---|---|---|---|---|
| frontal_prep.jpg | 1 | 0.863 | 0.794 | 452, 851, 722, 1116 |
| profile_prep.jpg | 1 | 0.853 | 0.646 | 394, 909, 630, 1170 |

So the profile was detected too. Looking at the landmark plot, though, the points for the hidden half of the
face (the far eye and eyebrow) are squeezed onto the visible side. That turned out to matter later.

I left the images that show the real photos out of this public repository: the landmark plot, DECA's
`*_vis.jpg` overview and the overlay from section 5.4. The notebook recreates them, and I submitted them
to ORTUS.

## 3. Environment

I used Google Colab (cloud), not my own computer.

| | version |
|---|---|
| GPU | Tesla T4, 15 GB, driver 580.82.07 |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 (CUDA 13.0, nvcc 13.0.88) |
| NumPy / SciPy | 2.4.6 / 1.16.3 |
| OpenCV / scikit-image | 5.1.0.95 / 0.25.2 |
| face-alignment | 1.5.0 |
| kornia | 0.9.2 |
| chumpy | 0.70 (only needed to load the FLAME file) |

DECA's `requirements.txt` pins PyTorch 1.6 and other old versions, which don't install on current Colab.
I kept Colab's PyTorch and only added the packages that were missing:

```bash
pip install face-alignment yacs ninja kornia pillow-heif
pip install --no-build-isolation chumpy
```

### Files you have to get yourself

These are not in the repository because their licences don't allow redistribution.

- **FLAME 2020.** Register (free) at https://flame.is.tue.mpg.de, accept the licence and download
  FLAME 2020 from the Downloads page. You get `FLAME2020.zip`. Put it in your Drive folder, and the
  notebook extracts `generic_model.pkl` from it.
- **DECA model, `deca_model.tar` (434 MB).** The notebook downloads it with `gdown` from Google Drive id
  `1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje`, which is the same file DECA's `fetch_data.sh` uses.
- **FAN detector weights.** `face-alignment` downloads these by itself on first use.

`.gitignore` excludes `*.pkl`, `*.tar`, `*.zip`, `*.HEIC` and the figures that contain the photos.

## 4. How to run it

1. Put `frontal.HEIC`, `profile.HEIC` and `FLAME2020.zip` in one Google Drive folder. I used
   `MyDrive/Computer_Vision/Assignment_5/`. If yours is different, change `A5_DIR` in step 0.
2. Open [`notebooks/Assignment5_DECA_Colab.ipynb`](notebooks/Assignment5_DECA_Colab.ipynb) in Colab and
   choose Runtime → Change runtime type → T4 GPU.
3. Run all cells. It takes about 10 minutes.

What the notebook does:

| step | |
|---|---|
| 0 | mounts Drive, sets paths, checks the GPU |
| 1 | writes the helper scripts from [`scripts/`](scripts) into `/content/a5_scripts/` |
| 2 | clones DECA at the commit above, installs packages, applies my patches, gets `deca_model.tar`, extracts FLAME |
| 3 | prepares the inputs (`prepare_inputs.py`) |
| 4 | checks the face landmarks |
| 5 | runs DECA's own demo script, once per photo |
| 6 | renders both meshes from 6 viewpoints and compares them (`render_multiview.py`) |
| 7 | projects the frontal mesh onto the profile photo (`crossview_check.py`) |
| 8 | prints the package versions |

These are the reconstruction commands (also in [`results/run_commands.txt`](results/run_commands.txt)),
run from the DECA folder:

```bash
python demos/demo_reconstruct.py -i <A5_DIR>/inputs_prepared/frontal_prep.jpg -s <A5_DIR>/results/deca_frontal --device cuda --iscrop True --detector fan --rasterizer_type standard --saveObj True --saveVis True --saveKpt True --saveDepth True --saveImages True --saveMat True --useTex False --extractTex True --render_orig True
```

```bash
python demos/demo_reconstruct.py -i <A5_DIR>/inputs_prepared/profile_prep.jpg -s <A5_DIR>/results/deca_profile --device cuda --iscrop True --detector fan --rasterizer_type standard --saveObj True --saveVis True --saveKpt True --saveDepth True --saveImages True --saveMat True --useTex False --extractTex True --render_orig True
```

I turned cropping on (FAN detector), used DECA's standard CUDA rasterizer and switched texture off
(`--useTex False`), because the FLAME albedo model would be another separate download. The frontal run
took 132 s, which includes compiling the rasterizer the first time, and the profile run took 44 s.

DECA writes everything to `<A5_DIR>/results/`:

| file | what it is |
|---|---|
| `deca_<name>/<name>_prep/<name>_prep.obj` | coarse FLAME mesh with shape, expression and pose (5023 vertices, 9976 faces) |
| `deca_<name>/<name>_prep/<name>_prep_detail.obj` | dense mesh with DECA's detail displacements (59315 vertices, 117380 faces) |
| `deca_<name>/<name>_prep/<name>_prep.mat` | vertices, projected vertices, landmarks, normals, displacement map |
| `deca_<name>/<name>_prep_vis.jpg` | DECA's overview image |
| `deca_<name>_log.txt`, `run_commands.txt` | logs and the exact commands |
| `screenshots/` | my rendered figures |

### What I had to change in DECA

The 2023 code did not run on Colab as it was. I fixed it step by step, one error at a time, and in the end
collected all the fixes in [`scripts/apply_colab_patches.py`](scripts/apply_colab_patches.py). They only
adapt DECA to newer library versions. The network, weights and algorithm are unchanged. The complete
diff against the original commit is in [`docs/deca_changes.diff`](docs/deca_changes.diff).

| file | change | why |
|---|---|---|
| `decalib/deca.py`, `decalib/trainer.py`, `decalib/utils/trainer.py` | `torch.load(..., weights_only=False)` | PyTorch 2.6+ refuses to load `deca_model.tar` otherwise |
| `decalib/utils/util.py` | `np.float`, `np.int`, `np.bool` → `float`, `int`, `bool` | removed in NumPy 1.24+ |
| `decalib/datasets/detectors.py` | `LandmarksType._2D` → `LandmarksType.TWO_D` | renamed in face-alignment 1.4+ |
| `decalib/utils/tensor_cropper.py` | import from `kornia.geometry.transform` | kornia moved the old module |
| `decalib/utils/renderer.py` | compiler flags `-std=c++14 -ccbin=gcc-7` → `-std=c++20` | Colab has no gcc-7, and PyTorch 2.14 needs C++20 |
| `decalib/utils/renderer.py` | take `standard_rasterize` from the module returned by `load()` | the new `load()` no longer registers the module, so the old import failed |
| `decalib/utils/rasterizer/standard_rasterize_cuda_kernel.cu` | `.data<T>()` → `.data_ptr<T>()` (18 places), `.type()` → `.scalar_type()` (4 places) | old ATen API removed |
| `chumpy` (installed package) | removed an old NumPy import, `getargspec` → `getfullargspec` | breaks on NumPy 2 and Python 3.13; chumpy is only used to load FLAME |

The other scripts in [`scripts/`](scripts) are mine:

- `prepare_inputs.py` prepares the photos.
- `mesh_utils.py` and `render_multiview.py` draw the meshes with a small NumPy/Matplotlib renderer and
  remove the head pose by aligning each mesh to the FLAME template.
- `crossview_check.py` does the overlay in section 5.4.

## 5. Results

DECA produced a reconstruction for both photos. The profile run did not fail, but its result is weaker; see
section 6.

### 5.1 DECA's overview images (submitted to ORTUS)

For the frontal photo, DECA's fitted landmarks match the detected ones almost everywhere. Only a couple of
points on the jaw line are off. For the profile, the jaw line, the far eye and the far eyebrow don't match
(DECA draws them red). The far eye and eyebrow can't be seen in the photo at all, so those landmarks were
guesses to begin with.

### 5.2 Meshes from six viewpoints

Before rendering, I removed the head pose DECA estimated, so both results face the same way. The top row is
the coarse FLAME mesh, and the bottom row adds DECA's detail displacements.

![frontal multiview](results/screenshots/frontal_input_multiview.png)
*Result from frontal.HEIC. DECA's head rotation was 13.1° (yaw about 1°).*

![profile multiview](results/screenshots/profile_input_multiview.png)
*Result from profile.HEIC. DECA's head rotation was 74.6° (yaw about −73°).*

### 5.3 Comparing the two meshes

Because both meshes have the same 5023 vertices, I could measure how far each vertex moved between the
frontal and the profile result.

![difference](results/screenshots/frontal_vs_profile_difference.png)

| | FLAME model units (not millimetres) |
|---|---|
| median distance | 0.0021 |
| 95th percentile | 0.0048 |
| maximum | 0.0073 |
| head size (x × y × z), frontal / profile | 0.216 × 0.319 × 0.227 / 0.221 × 0.323 × 0.229 |

The biggest differences are around the mouth corners, chin, under the jaw and at the neck. The eyes, nose
bridge and forehead barely change.

### 5.4 Does the frontal mesh fit the real profile?

This was the most interesting test for me. I took the mesh made only from the frontal photo, turned it into
the head pose DECA estimated for the profile photo, and projected it onto the actual profile photo using
DECA's camera and crop. Then I compared its outline with the outline of the mesh DECA fitted to the profile
photo itself. That figure is in ORTUS because it shows the photo.

In the figure, both outlines follow her forehead, nose, lips and chin closely. Both sit inside the hair,
because FLAME has no hair. The frontal mesh runs a little behind the profile mesh at the chin.

I measured the front edge of the face row by row over the 261 px between brow and chin:

| | |
|---|---|
| average difference | −2.9 px (the frontal mesh sits slightly behind) |
| average absolute difference | 3.5 px, which is 1.3% of the face height |
| largest difference | 11 px, at the chin and under the jaw |
| overlap of the whole-head outlines (IoU) | 0.956 |

## 6. Analysis

### What came out right

From the frontal photo, the overall face shape looks like hers: a round face with wide cheeks and a fuller
lower face, a straight brow line, a short nose with a rounded tip, and the right spacing between eyes, nose
and mouth. DECA also picked up the slight smile. The profile result gets her side outline right: the slope of
the forehead, the nose bridge, how far the nose sticks out, the lips and the chin. The two runs agree best in
the upper face (eyes, nose, forehead), and the frontal mesh fits the real profile within about 1.3% of face
height on average.

### What is wrong, and why

- There is no hair. FLAME is a bald head model, so the hairline, hair volume and ponytail are missing, and
  the skull sits inside her hair in the profile view. This comes from the model, not from the photos.
- The profile result looks more generic and less like her, with a less round face and a neutral mouth. With
  half the face hidden, DECA has less to go on and falls back towards the average FLAME face. The cause is
  the pose and the occlusion.
- The mouth, chin and jaw differ the most between the two runs. Part of this is the expression (a slight
  smile in the frontal photo, close to neutral in the profile). The jaw and the area under the chin are also
  poorly constrained from either view.
- The neck differs a lot as well. That says more about where DECA crops than about her anatomy: the neck is
  outside the face crop and simply follows the estimated head pose.
- The detail layer adds creases on the forehead and cheeks and some streaks near the ears. I think a lot of
  this is shading and skin texture that DECA interprets as geometry, not real wrinkles.
- The ears look like the standard FLAME ear. They are small in the crop and partly covered by hair in the
  frontal photo.
- DECA thought the profile head was turned about 73° when it was really close to 90°. This fits with the
  landmark problem from section 2: the hidden-side landmarks are crowded onto the visible side, and DECA
  probably saw few true profiles during training.
- My frontal photo was not fully neutral (slight smile). DECA separates expression from identity, but a
  neutral face would still have given a cleaner identity shape.

### Frontal vs profile

Neither input failed, but the profile is clearly outside what DECA handles well: the landmarks for the hidden
side are guessed, the head turn is underestimated, and the face shape is less specific. Each photo
constrains different things. The frontal photo shows the width and left-right layout of the face, and the
profile shows depth along the side outline: nose, chin and forehead slope. DECA only ever looks at one image,
so it cannot combine the two, and I kept the results separate as the assignment asks.

### What DECA had to guess

- **Frontal photo:** all depth, meaning how far the nose, lips and chin stick out, how curved the cheeks
  are and how deep the eye sockets are. Also the ears (partly under hair), the top and back of the head,
  and the area under the chin.
- **Profile photo:** the whole far side of the face (the other eye, cheek and ear), the width of the face
  and its symmetry, and the back of the head.
- **Both:** the skull under the hair, the neck, the inside of the mouth and the eyeballs, which are
  template geometry.

These parts come from the FLAME statistics and what DECA learned in training, not from the pixels.

### Looking right is not the same as being accurate

The meshes look smooth and believable from every angle, and the frontal one even matches the real profile.
That still doesn't show the dimensions are correct. DECA's camera is orthographic with an unknown scale, and
the mesh is in FLAME units whose size comes from the model's prior, so I am not giving any millimetre values.
My overlay test also borrows the head pose from the profile fit and only checks one outline. It is a
consistency check, not a measurement.

A proper check would be a calibrated 3D scan of her face, for example from a structured-light or depth-camera
face scanner, or photogrammetry with a printed scale bar in the scene. I would:

1. Align the DECA mesh to the scan with ICP, allowing a scale factor.
2. Report the surface distance over the face.
3. Compare ratios that don't depend on scale, measured on her face with a calliper and on the mesh. Examples
   are nose depth to face width, mouth width to the distance between the pupils, and chin depth to face height.

A cheaper partial check would be a third photo at about 45° that neither run saw.

## 7. Known limitations

- The profile reconstruction works, but the landmarks for the hidden side are guesses and the head turn is
  underestimated (about 73° instead of about 90°). I don't consider it as good as the frontal result.
- There is no metric scale. Sizes are in FLAME units, and pixel values refer to the 1200×1600 profile image.
- The meshes have no colour texture, because I didn't download the FLAME albedo model.
- The frontal photo has a slight smile instead of a fully neutral face.
- I only tested the patches on the Colab setup in section 3. A newer Colab image might need more fixes.
- These are the errors I hit during setup, all fixed by the patches:
  - the `kornia` package was missing;
  - the rasterizer did not compile until I switched to C++20;
  - the compiled rasterizer module could not be imported;
  - `trimesh` split the mesh at texture seams (5023 → 5118 vertices), so I wrote my own simple OBJ reader.

## 8. Repository layout

```
README.md
notebooks/Assignment5_DECA_Colab.ipynb   full Colab pipeline (steps 0-8)
scripts/apply_colab_patches.py           compatibility fixes for DECA and chumpy
scripts/prepare_inputs.py                HEIC -> upright JPG, 1600 px input for DECA
scripts/mesh_utils.py                    OBJ reader, pose removal, simple renderer
scripts/render_multiview.py              6-view figures and frontal-vs-profile comparison
scripts/crossview_check.py               frontal mesh projected onto the profile photo
docs/deca_changes.diff                   my changes to DECA as a diff
results/run_commands.txt                 exact DECA commands
results/logs/                            DECA logs and the preprocessing log
results/screenshots/                     figures used above
```

## 9. Sources and AI use

- Y. Feng, H. Feng, M. J. Black, T. Bolkart. *Learning an Animatable Detailed 3D Face Model from In-The-Wild
  Images.* ACM Transactions on Graphics (SIGGRAPH), 2021. Code: https://github.com/yfeng95/DECA (see its
  licence, non-commercial scientific use).
- T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. *Learning a model of facial shape and expression from 4D
  scans (FLAME).* ACM Transactions on Graphics, 2017. https://flame.is.tue.mpg.de
- A. Bulat, G. Tzimiropoulos. *How far are we from solving the 2D & 3D face alignment problem?* ICCV 2017.
  https://github.com/1adrianb/face-alignment
- Libraries: PyTorch, kornia, NumPy, SciPy, OpenCV, Matplotlib, pillow-heif, chumpy.

**AI assistance.** I used Claude (Anthropic) as a coding assistant while working on this project. It helped
me work through the installation errors and write the compatibility patches, the preprocessing and
visualisation scripts, and the Colab notebook, and it helped me draft and edit this README. I took the
photos, ran every step in Colab myself, and checked the outputs and the analysis against the results.
