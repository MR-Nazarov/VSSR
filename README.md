# VSSR: View-Specialized Sequential Refinement for Accelerated MRI

**Post-Reconstruction Volumetric Refinement for Accelerated MRI via Cross-Plane Consistency**

*IEEE Engineering in Medicine and Biology Conference (EMBC) 2026 — Paper ID: 4868*

---

## Overview

VSSR is a post-reconstruction refinement framework for accelerated MRI. Rather than treating volumetric reconstruction as a single-model problem, VSSR decomposes it into a cascade of three view-specialized expert networks — each dedicated to one anatomical plane (sagittal, axial, coronal) — that refine the volume sequentially. Each expert corrects the residual artifacts left by the previous stage, exploiting the complementary information available along orthogonal planes.

```
 Undersampled MRI (e.g. 8× acceleration)
          │
          ▼
 ┌─────────────────────┐
 │  Expert 1           │  2D network operating on sagittal slices
 │  (Sagittal plane)   │  Learns to remove aliasing artifacts along x
 └─────────────────────┘
          │  refined volume
          ▼
 ┌─────────────────────┐
 │  Expert 2           │  2D network operating on axial slices
 │  (Axial plane)      │  Learns residual artifacts invisible to Expert 1
 └─────────────────────┘
          │  further refined volume
          ▼
 ┌─────────────────────┐
 │  Expert 3           │  2D network operating on coronal slices
 │  (Coronal plane)    │  Final cross-plane consistency enforcement
 └─────────────────────┘
          │
          ▼
 High-quality 3D reconstruction
```

Each expert is trained on the actual input distribution it will receive at test time,
eliminating the covariate shift that degrades independently trained cascades.

### Key Contributions

- **View-specialized experts:** Three 2D networks, each trained on slices from a dedicated anatomical plane, target different spatial frequency artifacts introduced by k-space undersampling.
- **Sequential refinement with cross-plane consistency:** Each expert takes the output of the previous stage as input and is supervised against the fully-sampled ground truth, enforcing consistency across planes throughout training.
- **Backbone-agnostic design:** Any 2D slice-to-slice restoration network can serve as an expert.

### What the paper reports vs. what the code supports

| | Paper (EMBC 2026) | Also in this code, not evaluated in the paper |
|---|---|---|
| Expert backbone | Swin-UNet (SUNet [[4]](#references)), ~30M parameters per expert (Sec. 2.2, 2.4) | RDUNet [[1]](#references), DnCNN [[2]](#references), 3D U-Net [[3]](#references) (`conf/model/`). The 3D U-Net appears in the paper only as a baseline (Table 1). |
| Training loss | ℓ1 per expert (Sec. 2.3, Eq. 2), `conf/loss/l1.yaml` | Weighted L1 + SSIM + VGG perceptual loss (`conf/loss/monai_combined.yaml`, `losses.CombinedLoss`) |
| Processing order | S→A→C, sagittal → axial → coronal (proposed); ASC and CAS compared in the ablation (Sec. 3.5, Table 4) | ACS and SCA configs (`conf/experiments/ACS_8x`, `SCA_8x`) |
| Acceleration | 4× and 8× retrospective on IXI; 4× prospective on Sheba data (Sec. 3.1) | — |

---

## Method

The reconstruction pipeline operates in three stages:

```
Undersampled MRI
      │
      ▼
 [Expert 1 – Sagittal]   ← trained on sagittal slices
      │
      ▼
 [Expert 2 – Axial]      ← trained on axial slices of Expert 1 output
      │
      ▼
 [Expert 3 – Coronal]    ← trained on coronal slices of Expert 2 output
      │
      ▼
 Refined 3D Volume
```

**Sequential training** ensures each expert is trained on the actual distribution it will encounter at test time, eliminating the covariate shift that degrades independently trained cascades.

---

## Requirements

```bash
torch >= 2.0.0
monai >= 1.3.0
hydra-core >= 1.3.0
torchmetrics >= 1.0.0
nibabel
pydicom
wandb
timm
einops
opencv-python
scikit-image
scipy
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Data Preparation

The pipeline is evaluated on the **IXI dataset** [[5]](#references) (retrospective 4× and 8× acceleration) and a prospectively 4×-accelerated dataset acquired at **Sheba Medical Center** (paper Sec. 3.1).

Data splits are specified via JSON files. Expected structure:

```
data/
└── ixi/
    ├── train.json
    ├── val.json
    └── test.json
```

Each JSON entry contains paths to the undersampled input and fully-sampled ground truth NIfTI volumes (`.nii.gz`).

Stages 2 and 3 train on the previous stage's output. To build their data index, run the trained expert over the training set, then use `data_utils/generate_intermediate_data.py`. It has no command-line arguments: set `MODE = 'create_next_expert_json'` and the paths in its `main()`, then run:

```bash
python -m data_utils.generate_intermediate_data
```

---

## Pre-trained Weights

Pre-trained models are hosted on HuggingFace:

> **[Lexer1/VSSR on HuggingFace](https://huggingface.co/Lexer1/VSSR)**

Download and place checkpoints under `models/`:

```
models/
├── vssr_stage1_sagittal.pth
├── vssr_stage2_axial.pth
└── vssr_stage3_coronal.pth
```

---

## Training

All experiments are configured with [Hydra](https://hydra.cc/); experiment files live in `conf/experiments/` and are selected with `+experiments=<path>`. To train the VSSR cascade in the paper's proposed order (S→A→C: Sagittal → Axial → Coronal, paper Sec. 2.3 and Table 4) at 8×:

**Stage 1 – Sagittal expert** (the single-view sagittal config; `SAC_8x/` has no stage-1 file):
```bash
python main.py +experiments=2d_SUNet_sagittal_8x
```

**Stage 2 – Axial expert (takes Stage 1 output as input):**
```bash
python main.py +experiments=SAC_8x/2_axial_from_sagittal
```

**Stage 3 – Coronal expert (takes Stage 2 output as input):**
```bash
python main.py +experiments=SAC_8x/3_coronal_from_axial
```

`conf/experiments/SAC_4x/` holds stages 2 and 3 for 4×; there is no 4× stage-1 config. The alternative orders from the ablation (`ASC_8x/`, `CAS_8x/`) and two further orders (`ACS_8x/`, `SCA_8x/`) have stage-2 and stage-3 configs only.

Override any parameter directly from the command line:

```bash
python main.py +experiments=SAC_8x/2_axial_from_sagittal dataloader_train.batch_size=8
```

Experiment tracking is handled via [Weights & Biases](https://wandb.ai/). Set `wandb.project` in `conf/config.yaml` or pass it as a CLI override.

---

## Inference

To evaluate a trained expert instead of training it, set `Train=false`:

```bash
python main.py +experiments=SAC_8x/3_coronal_from_axial Train=false
```

Outputs are saved as `.nii.gz` files with the original affine and header metadata preserved.

---

## Repository Structure

```
VSSR/
├── conf/                    # Hydra configuration files
│   ├── config.yaml
│   ├── model/               # Architecture configs (SUNet, dncnn, dncnn3d, rdunet, unet3D)
│   ├── loss/                # Loss function configs
│   └── experiments/         # Per-experiment overrides (added after supervisor approval)
├── src/
│   └── networks/            # Model definitions
│       ├── SUNet.py         # Swin Transformer U-Net [4]
│       ├── DnCNN.py         # Denoising CNN [2]
│       ├── DnCNN3D.py
│       ├── RDUNet.py        # Residual Dense U-Net [1]
│       └── Unet3D.py        # 3D U-Net [3]
├── datasets/                # Dataset classes (MONAI-based)
├── data_utils/              # Scripts to generate sequential training data
├── losses.py                # CombinedLoss (L1 + SSIM + Perceptual)
├── metrics.py               # PSNR / SSIM wrappers
├── trainer.py               # Training engine
├── main.py                  # Entry point
└── requirements.txt
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{nazarov2026vssr,
  title     = {Post-Reconstruction Volumetric Refinement for Accelerated {MRI} via Cross-Plane Consistency},
  author    = {Nazarov, Alexander and Kiryati, Nahum and Roizen, Dani and Greenberg, Gahl and Mayer, Arnaldo},
  booktitle = {2026 IEEE Engineering in Medicine and Biology Conference (EMBC)},
  year      = {2026},
  note      = {Paper ID: 4868}
}
```

---

## References

The backbone architectures in this code are based on the following papers (the paper evaluates SUNet [4] as the expert and the 3D U-Net [3] as a baseline). Please cite them if you use the respective models.

**[5]** Biomedical Image Analysis Group, Imperial College London. "IXI Dataset." *Information eXtraction from Images* (EPSRC GR/S21533/02). https://brain-development.org/ixi-dataset/
```bibtex
@misc{ixi_dataset,
  title        = {{IXI} Dataset},
  author       = {{Biomedical Image Analysis Group, Imperial College London}},
  howpublished = {\url{https://brain-development.org/ixi-dataset/}},
  note         = {Information eXtraction from Images (EPSRC GR/S21533/02). Licensed under CC BY-SA 3.0},
  year         = {2007}
}
```

**[1]** Gurrola-Ramos, J., Dalmau, O., and Alarcón, T. E. "A Residual Dense U-Net Neural Network for Image Denoising." *IEEE Access*, vol. 9, pp. 31742–31754, 2021.
```bibtex
@article{gurrola2021residual,
  title     = {A Residual Dense {U-Net} Neural Network for Image Denoising},
  author    = {Gurrola-Ramos, Javier and Dalmau, Oscar and Alarc{\'o}n, Teresa E.},
  journal   = {IEEE Access},
  volume    = {9},
  pages     = {31742--31754},
  year      = {2021},
  publisher = {IEEE},
  doi       = {10.1109/ACCESS.2021.3061062}
}
```

**[2]** Zhang, K., Zuo, W., Chen, Y., Meng, D., and Zhang, L. "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising." *IEEE Transactions on Image Processing*, vol. 26, no. 7, pp. 3142–3155, 2017.
```bibtex
@article{zhang2017beyond,
  title     = {Beyond a {Gaussian} Denoiser: Residual Learning of Deep {CNN} for Image Denoising},
  author    = {Zhang, Kai and Zuo, Wangmeng and Chen, Yunjin and Meng, Deyu and Zhang, Lei},
  journal   = {IEEE Transactions on Image Processing},
  volume    = {26},
  number    = {7},
  pages     = {3142--3155},
  year      = {2017},
  publisher = {IEEE},
  doi       = {10.1109/TIP.2017.2662206}
}
```

**[3]** Çiçek, Ö., Abdulkadir, A., Lienkamp, S. S., Brox, T., and Ronneberger, O. "3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation." *MICCAI*, 2016.
```bibtex
@inproceedings{cicek20163d,
  title     = {{3D U-Net}: Learning Dense Volumetric Segmentation from Sparse Annotation},
  author    = {{\c{C}}i{\c{c}}ek, {\"O}zg{\"u}n and Abdulkadir, Ahmed and Lienkamp, Soeren S. and Brox, Thomas and Ronneberger, Olaf},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention -- MICCAI 2016},
  series    = {Lecture Notes in Computer Science},
  volume    = {9901},
  pages     = {424--432},
  year      = {2016},
  publisher = {Springer International Publishing},
  doi       = {10.1007/978-3-319-46723-8\_49}
}
```

**[4]** Fan, C.-M., Liu, T.-J., and Liu, K.-H. "SUNet: Swin Transformer UNet for Image Denoising." *IEEE ISCAS*, 2022.
```bibtex
@inproceedings{fan2022sunet,
  title     = {{SUNet}: Swin Transformer {UNet} for Image Denoising},
  author    = {Fan, Chi-Mao and Liu, Tsung-Jung and Liu, Kuan-Hsien},
  booktitle = {2022 IEEE International Symposium on Circuits and Systems (ISCAS)},
  pages     = {2333--2337},
  year      = {2022},
  publisher = {IEEE},
  doi       = {10.1109/ISCAS48785.2022.9937486}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
