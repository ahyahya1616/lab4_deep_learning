<div align="center">

# Generative Deep Learning — AE, VAE & DCGAN

**Lab 4 · Cycle d'Ingénieur LSI · FSTT — Université Abdelmalek Essaadi**

![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)

**Réalisé par [Yahya Ahmane](https://github.com/ahyahya1616)** · Encadré par **Pr. Lotfi ELAACHAK**

[Expérience 1 : MNIST (AE vs VAE)](#expérience-1--mnist--auto-encodeur-vs-vae) •
[Expérience 2 : Abstract Art (DCGAN)](#expérience-2--abstract-art--dcgan) •
[Comparatif](#synthèse-comparative) •
[Arborescence](#arborescence-du-projet)

</div>

---

## Vue d'ensemble des expériences

| # | Modèle | Jeu de données | Notebook | Code source | Résultat principal |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **01** | **ConvAutoEncoder** | MNIST (`28×28`, gris) | [`01_mnist_ae_vs_vae.ipynb`](experiments/01_mnist_ae_vs_vae.ipynb) | [`mnist_autoencoders.py`](models/mnist_autoencoders.py) | `BCE Test = 135.26` |
| **01** | **ConvVAE** | MNIST (`28×28`, gris) | [`01_mnist_ae_vs_vae.ipynb`](experiments/01_mnist_ae_vs_vae.ipynb) | [`mnist_autoencoders.py`](models/mnist_autoencoders.py) | `BCE Test = 137.23` · `KL = 6.83` |
| **02** | **DCGAN** | Abstract Art (`64×64`, RGB) | [`02_abstract_art_dcgan.ipynb`](experiments/02_abstract_art_dcgan.ipynb) | [`art_dcgan.py`](models/art_dcgan.py) | `80 époques` · `KL RGB moy. = 0.2469` |

---

## Expérience 1 — MNIST : Auto-Encodeur vs VAE

Objectif : comparer la compression déterministe (**ConvAutoEncoder**) et la modélisation probabiliste (**ConvVAE**) sur **MNIST** (`50 000` train / `10 000` val / `10 000` test, `28×28` normalisé sur `[0, 1]`).

<details>
<summary><strong>Détails d'architecture & métriques de test (10 000 images)</strong></summary>

Les deux réseaux partagent le même encodeur/décodeur convolutif (`Conv2d` + `BatchNorm2d` + `ReLU` → goulot `latent_dim = 2` → `ConvTranspose2d` + `Sigmoid`), entraîné pendant `25` époques (`batch_size = 128`, `Adam lr=1e-3, wd=1e-5`).

| Modèle | Paramètres | Val Loss (Ép. 25) | Test BCE | Test KL | Test Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ConvAutoEncoder** | `1 648 131` | `136.08` | **`135.26`** | — | `135.26` |
| **ConvVAE** | `1 648 645` | `144.53` | `137.23` | **`6.83`** | `144.07` |

</details>

### Courbes d'entraînement & Reconstructions

| Courbes de perte (25 époques) | Reconstructions AE vs VAE |
| :---: | :---: |
| ![Loss curves](outputs/mnist_ae_vae/loss_curves.png) | ![Reconstructions](outputs/mnist_ae_vae/reconstructions.png) |

### Espace latent 2D & Génération

![Espace latent comparé](outputs/mnist_ae_vae/latent_space.png)

| Manifold 2D (`[-2.5, 2.5]²`) | Échantillons $z \sim \mathcal{N}(0, I)$ |
| :---: | :---: |
| ![Manifold VAE](outputs/mnist_ae_vae/vae_manifold.png) | ![Échantillons VAE](outputs/mnist_ae_vae/vae_samples.png) |

> **Constat :** L'AE obtient une reconstruction légèrement plus fine (`135.26` vs `137.23` BCE), mais son espace latent non régularisé comporte des discontinuités. Grâce au terme **KL Divergence** (`6.83`), le VAE organise les classes de façon continue autour de $\mathcal{N}(0, I)$ et permet de générer des chiffres cohérents par simple échantillonnage.

---

## Expérience 2 — Abstract Art : DCGAN

Objectif : synthétiser des peintures abstraites en `64×64` RGB à partir du dataset [Abstract Art Gallery](https://www.kaggle.com/datasets/bryanb/abstract-art-gallery) (`2 872` images, retournement horizontal aléatoire, normalisation `[-1, 1]`).

<details>
<summary><strong>Hyperparamètres & suivi des métriques (80 époques)</strong></summary>

- **Generator (`3 576 704` params)** : `z (100)` → 5 blocs `ConvTranspose2d` + `BatchNorm2d` + `ReLU` → `Tanh` (`3×64×64`).
- **Discriminator (`2 765 568` params)** : `3×64×64` → 5 blocs `Conv2d` + `BatchNorm2d` + `LeakyReLU(0.2)` → logit scalaire.
- **Stabilisation** : initialisation $\mathcal{N}(0, 0.02)$ / $\mathcal{N}(1, 0.02)$, `BCEWithLogitsLoss`, *label smoothing* (`0.9`), `Adam (lr=0.0002, betas=(0.5, 0.999))`, `batch_size = 64`.

| Époque | `Loss_D` | `Loss_G` | $D(x)$ | $D(G(z))$ | JS estimée |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `01` | `0.9363` | `11.2646` | `0.718` | `0.001` | `0.2250` |
| `10` | `0.6845` | `4.6964` | `0.781` | `0.034` | `0.3509` |
| `25` | `0.7194` | `4.3661` | `0.755` | `0.044` | `0.3335` |
| `50` | `0.7197` | `3.8318` | `0.737` | `0.056` | `0.3333` |
| `60` | `0.7447` | **`3.6529`** | `0.728` | `0.055` | `0.3208` |
| `80` | `0.6786` | `4.0908` | `0.754` | `0.051` | `0.3538` |

</details>

### Dynamique d'entraînement & Progression visuelle

| Courbes d'évaluation | Progression sur bruit fixe (Ép. 1 → 80) |
| :---: | :---: |
| ![Courbes DCGAN](outputs/abstract_art_gan/evaluation_curves.png) | ![Progression DCGAN](outputs/abstract_art_gan/training_progression.png) |

### Validation visuelle & statistique

| Originales vs Générées (`64` images) | Histogrammes RGB (KL moy. = `0.2469`) |
| :---: | :---: |
| ![Real vs Fake](outputs/abstract_art_gan/real_vs_fake.png) | ![Histogrammes RGB](outputs/abstract_art_gan/rgb_histograms.png) |

> **Constat :** L'entraînement reste stable sur les `80` époques sans *mode collapse*, produisant une palette chromatique proche du corpus original (`KL RGB = 0.2469`). Le Discriminateur demeure légèrement dominant ($D(x) \approx 0.75$, $D(G(z)) \approx 0.05$), ce qui pourrait être amélioré via *DiffAugment* ou **WGAN-GP**.

---

## Synthèse comparative

| Critère | ConvAutoEncoder | ConvVAE | DCGAN |
| :--- | :--- | :--- | :--- |
| **Approche** | Compression déterministe | Inférence variationnelle + KL | Jeu adversarial G vs D |
| **Stabilité** | Très élevée | Très élevée | Sensible aux hyperparamètres |
| **Espace latent** | Discontinu | Continu & structuré ($\mathcal{N}(0, I)$) | Continu (sans encodeur direct) |
| **Rendu génératif** | Non adapté | Fluide, légèrement lissé | Riche en textures et couleurs |

### Retour d'expérience (Yahya Ahmane)

Ce travail pratique m'a permis d'approfondir quatre volets clés du Deep Learning génératif sous **PyTorch** :
- **Structuration modulaire** : factorisation des blocs convolutifs et séparation nette entre architectures (`models/`), notebooks d'expérimentation (`experiments/`) et sorties graphiques (`outputs/`).
- **Rôle de la régularisation KL** : l'observation directe des projections 2D montre pourquoi le *reparameterization trick* transforme un compresseur en véritable générateur.
- **Équilibre adversarial** : le pilotage simultané de `Loss_G`, `Loss_D`, $D(x)$ et $D(G(z))$ est indispensable pour diagnostiquer la convergence d'un GAN.
- **Évaluation multi-critères** : l'association d'inspections visuelles et de métriques quantitatives (BCE, KL, JS estimée, distributions RGB) permet une analyse rigoureuse.

---

## Arborescence du projet

```text
lab4_deep_learning/
├── README.md
├── requirements.txt
├── docs/
│   └── setup_guide.md                 # Guide pas-à-pas d'exécution et de déploiement
├── models/
│   ├── __init__.py
│   ├── mnist_autoencoders.py          # ConvAutoEncoder, ConvVAE, vae_loss_function
│   └── art_dcgan.py                   # Generator, Discriminator, weights_init
├── experiments/
│   ├── 01_mnist_ae_vs_vae.ipynb       # Expérience 1 : AE & VAE sur MNIST
│   └── 02_abstract_art_dcgan.ipynb    # Expérience 2 : DCGAN sur Abstract Art Gallery
└── outputs/
    ├── mnist_ae_vae/                  # Figures générées (Expérience 1)
    └── abstract_art_gan/              # Figures générées (Expérience 2)
```

### Exécution locale

```bash
pip install -r requirements.txt
jupyter notebook experiments/
```
*(Pour l'exécution sur Google Colab ou Kaggle avec GPU, consultez [`docs/setup_guide.md`](docs/setup_guide.md).)*
