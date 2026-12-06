# Deep Learning Génératif — Auto-Encoder, VAE & DCGAN (Lab 4)

<p align="left">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA"/>
  <img src="https://img.shields.io/badge/FSTT-Cycle%20Ing%C3%A9nieur%20LSI-0A66C2?style=flat-square" alt="FSTT LSI"/>
</p>

| | |
| :--- | :--- |
| **Auteur** | **Yahya Ahmane** ([@ahyahya1616](https://github.com/ahyahya1616)) |
| **Encadrant** | Pr. Lotfi ELAACHAK |
| **Établissement** | Faculté des Sciences et Techniques de Tanger (FSTT) — Université Abdelmalek Essaadi |
| **Filière / Module** | Cycle d'Ingénieur LSI — Deep Learning |
| **Plateforme** | Google Colab (GPU NVIDIA Tesla T4, PyTorch / CUDA) |

---

## Aperçu du projet

Ce dépôt regroupe l'implémentation, l'entraînement et l'analyse comparative de **trois modèles génératifs profonds** développés avec **PyTorch** dans le cadre du Lab 4 :

- **ConvAutoEncoder (AE)** sur **MNIST** (`28×28`, niveaux de gris) — Compression et reconstruction déterministe (`BCE Test = 135.26`).
- **ConvVAE (Variational Auto-Encoder)** sur **MNIST** (`28×28`, niveaux de gris) — Régularisation probabiliste de l'espace latent (`BCE Test = 137.23`, `KL = 6.83`).
- **DCGAN (Deep Convolutional GAN)** sur **Abstract Art Gallery** (`64×64`, RGB) — Synthèse d'œuvres abstraites sur `80` époques (`Loss_G : 11.26 → 4.09`, `KL RGB moy. = 0.2469`).

> **Accès rapide :** [1. AE & VAE (MNIST)](#1-auto-encoder-et-variational-auto-encoder-sur-mnist) · [2. DCGAN (Abstract Art)](#2-dcgan-sur-abstract-art-gallery) · [3. Bilan comparatif](#3-bilan-comparatif--ae-vs-vae-vs-dcgan) · [4. Retour d'expérience](#4-retour-dexpérience) · [5. Installation & Arborescence](#5-arborescence-et-reproduction)

---

## 1. Auto-Encoder et Variational Auto-Encoder sur MNIST

- **Jeu de données :** [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) — `50 000` images d'entraînement, `10 000` de validation et `10 000` de test (`28×28`, normalisées sur `[0, 1]`).
- **Notebook :** [`notebooks/Part1_AE_VAE_MNIST.ipynb`](notebooks/Part1_AE_VAE_MNIST.ipynb)
- **Implémentation :** [`src/ae_vae_models.py`](src/ae_vae_models.py)

### Architecture et configuration

Afin d'obtenir une comparaison rigoureuse, l'AE et le VAE reposent sur le même squelette convolutif (`Conv2d` + `BatchNorm2d` + `ReLU` vers un espace latent 2D, puis `ConvTranspose2d` + `Sigmoid`) :

| Hyperparamètre | ConvAutoEncoder (AE) | ConvVAE (VAE) |
| :--- | :---: | :---: |
| Paramètres entraînables | `1 648 131` | `1 648 645` |
| Dimension latente (`latent_dim`) | `2` | `2` |
| Taille de batch / Époques | `128` / `25` | `128` / `25` |
| Optimiseur | `Adam (lr=1e-3, weight_decay=1e-5)` | `Adam (lr=1e-3, weight_decay=1e-5)` |
| Fonction objectif | `BCE` moyenne par image | `BCE + 1.0 × KL Divergence` |

### Évaluation quantitative (jeu de test — 10 000 images)

| Architecture | Val Loss (Ép. 25) | Test BCE (Recon.) | Test KL | Test Total Loss |
| :--- | :---: | :---: | :---: | :---: |
| **ConvAutoEncoder** | `136.08` | **`135.26`** | — | `135.26` |
| **ConvVAE** | `144.53` *(BCE: `137.69`, KL: `6.84`)* | `137.23` | **`6.83`** | `144.07` |

### Convergence et qualité des reconstructions

<p align="center">
  <img src="results/part1_ae_vae/ae_vae_loss_curves.png" alt="Courbes d'entraînement AE et VAE" width="90%"/>
</p>
<p align="center"><em>Évolution des pertes sur 25 époques : convergence régulière sans surapprentissage, avec une KL divergence du VAE stabilisée autour de <code>6.8</code>.</em></p>

<p align="center">
  <img src="results/part1_ae_vae/ae_vae_reconstructions.png" alt="Reconstructions AE vs VAE" width="90%"/>
</p>
<p align="center"><em>Comparaison visuelle des reconstructions à partir d'un goulot d'étranglement de dimension 2 (l'AE conserve un léger avantage de <code>1.97</code> en BCE).</em></p>

### Structuration de l'espace latent et génération

<p align="center">
  <img src="results/part1_ae_vae/latent_space_comparison.png" alt="Espace latent AE vs VAE" width="90%"/>
</p>
<p align="center"><em>Projection 2D de l'espace latent : l'AE (à gauche) s'étale sans contrainte et crée des discontinuités, alors que le VAE (à droite) concentre les classes autour de <code>(0, 0)</code> selon une loi normale centrée réduite.</em></p>

| Exploration du manifold 2D (`[-2.5, 2.5]²`) | Échantillons générés ($z \sim \mathcal{N}(0, I)$) |
| :---: | :---: |
| ![Manifold 2D VAE](results/part1_ae_vae/vae_latent_manifold.png) | ![Chiffres générés VAE](results/part1_ae_vae/vae_generated_samples.png) |

**Analyse (Partie 1) :**
- L'**Auto-Encoder** excelle en compression pure (`135.26` BCE), mais ne permet pas d'échantillonner de nouvelles images de manière fiable à cause des zones vides de son espace latent.
- Le **VAE** sacrifie à peine `1.97` de BCE pour gagner un espace latent continu et structuré grâce au terme de **KL Divergence**, rendant possible l'interpolation fluide et la génération directe depuis $\mathcal{N}(0, I)$.

---

## 2. DCGAN sur Abstract Art Gallery

- **Jeu de données :** [Abstract Art Gallery](https://www.kaggle.com/datasets/bryanb/abstract-art-gallery) — `2 872` peintures abstraites RGB redimensionnées en `64×64`, augmentées par retournement horizontal aléatoire et normalisées dans `[-1, 1]`.
- **Notebook :** [`notebooks/Part2_GAN_AbstractArt.ipynb`](notebooks/Part2_GAN_AbstractArt.ipynb)
- **Implémentation :** [`src/dcgan_models.py`](src/dcgan_models.py)

### Configuration du DCGAN

- **Générateur (`Generator`)** : `3 576 704` paramètres — vecteur latent `z (100)` projeté via 5 blocs `ConvTranspose2d` + `BatchNorm2d` + `ReLU`, terminés par `Tanh` (`3×64×64`).
- **Discriminateur (`Discriminator`)** : `2 765 568` paramètres — 5 blocs `Conv2d` + `BatchNorm2d` + `LeakyReLU(0.2)` produisant un logit scalaire.
- **Initialisation & Stabilisation** : poids initialisés selon $\mathcal{N}(0, 0.02)$ (Conv) et $\mathcal{N}(1, 0.02)$ (BatchNorm), fonction de perte `BCEWithLogitsLoss` avec *label smoothing* (`0.9` sur les images réelles).
- **Optimisation** : `Adam (lr=0.0002, betas=(0.5, 0.999))` sur `80` époques (`batch_size = 64`, `44` itérations/époque).

### Métriques au fil de l'entraînement

| Époque | `Loss_D` | `Loss_G` | $D(x)$ *(Réelles)* | $D(G(z))$ *(Générées)* | Divergence JS estimée |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `01` | `0.9363` | `11.2646` | `0.718` | `0.001` | `0.2250` |
| `10` | `0.6845` | `4.6964` | `0.781` | `0.034` | `0.3509` |
| `25` | `0.7194` | `4.3661` | `0.755` | `0.044` | `0.3335` |
| `50` | `0.7197` | `3.8318` | `0.737` | `0.056` | `0.3333` |
| `60` | `0.7447` | **`3.6529`** | `0.728` | `0.055` | `0.3208` |
| `80` | `0.6786` | `4.0908` | `0.754` | `0.051` | `0.3538` |

<p align="center">
  <img src="results/part2_gan/gan_evaluation_curves.png" alt="Courbes d'évaluation DCGAN" width="90%"/>
</p>
<p align="center"><em>Dynamique du jeu adversarial : après une baisse initiale rapide de <code>Loss_G</code>, les pertes se stabilisent autour de <code>3.7 – 4.1</code> pour G et <code>0.68 – 0.75</code> pour D.</em></p>

### Évolution visuelle et validation chromatique

<p align="center">
  <img src="results/part2_gan/gan_training_progression.png" alt="Progression DCGAN" width="90%"/>
</p>
<p align="center"><em>Suivi sur un bruit latent fixe de l'époque 1 à l'époque 80 : émergence progressive des textures, contrastes et motifs abstraits.</em></p>

<p align="center">
  <img src="results/part2_gan/real_vs_generated.png" alt="Originales vs Générées" width="90%"/>
</p>
<p align="center"><em>Grille comparative : 64 œuvres originales (gauche) face à 64 créations générées par le DCGAN (droite).</em></p>

<p align="center">
  <img src="results/part2_gan/rgb_distribution_comparison.png" alt="Distributions RGB" width="90%"/>
</p>
<p align="center"><em>Alignement statistique des histogrammes R, V et B entre images réelles et générées (<strong>KL Divergence moyenne = <code>0.2469</code></strong>).</em></p>

**Analyse (Partie 2) :**
- **Absence de mode collapse** : la combinaison de l'initialisation DCGAN, des `LeakyReLU`, d'`Adam` ($\beta_1 = 0.5$) et du *label smoothing* assure une bonne diversité des palettes générées sur les 80 époques.
- **Rapport de force G / D** : le Discriminateur garde un léger avantage ($D(x) \approx 0.75$ vs $D(G(z)) \approx 0.05$), comportement courant sur un corpus limité (`2 872` images très variées). L'ajout de *DiffAugment* ou d'une formulation **WGAN-GP** constituerait une suite logique.

---

## 3. Bilan comparatif : AE vs VAE vs GAN

| Dimension | ConvAutoEncoder | ConvVAE | DCGAN |
| :--- | :--- | :--- | :--- |
| **Mécanisme** | Encodage-décodage déterministe | Encodage probabiliste + régularisation KL | Compétition adversariale Générateur / Discriminateur |
| **Stabilité** | Élevée | Élevée | Dépendante du réglage des hyperparamètres |
| **Espace latent** | Non contraint, discontinu | Continu et centré ($\mathcal{N}(0, I)$) | Continu, sans encodeur inverse natif |
| **Qualité générative** | Limitée | Cohérente mais légèrement lissée | Riche en textures et diversité visuelle |
| **Domaines adaptés** | Réduction de dimension, débruitage | Interpolation latente, génération contrôlée | Synthèse d'images complexes et artistiques |

---

## 4. Retour d'expérience

La réalisation de ce Lab 4 m'a permis de consolider plusieurs aspects essentiels de l'apprentissage profond génératif avec **PyTorch** :
1. **Conception modulaire sous PyTorch** : séparation propre des architectures dans `src/`, gestion des `DataLoader` sur GPU (`CUDA`), initialisation ciblée des couches et instrumentation des boucles d'entraînement.
2. **Intuition géométrique de la KL Divergence** : la confrontation directe des espaces latents 2D de l'AE et du VAE illustre concrètement comment le *reparameterization trick* et la pénalité KL rendent l'espace exploitable pour la génération.
3. **Pilotage d'un entraînement adversarial** : l'entraînement d'un GAN ne se résume pas à minimiser une courbe de perte ; il impose de suivre conjointement `Loss_G`, `Loss_D`, $D(x)$ et $D(G(z))$ afin d'éviter la divergence ou l'effondrement de modes.
4. **Évaluation quantitative et qualitative** : croiser l'inspection visuelle (grilles, manifolds) avec des métriques objectives (BCE, KL, JS estimée, comparaison des distributions RGB) permet de juger rigoureusement un modèle génératif.

---

## 5. Arborescence et reproduction

```text
lab4_deep_learning/
├── README.md                          # Rapport et synthèse des résultats
├── GUIDE_ETAPES.md                    # Guide méthodologique pas-à-pas
├── requirements.txt                   # Dépendances Python
├── notebooks/
│   ├── Part1_AE_VAE_MNIST.ipynb       # Expériences AE & VAE sur MNIST
│   └── Part2_GAN_AbstractArt.ipynb    # Expériences DCGAN sur Abstract Art Gallery
├── src/
│   ├── __init__.py
│   ├── ae_vae_models.py               # ConvAutoEncoder, ConvVAE, vae_loss_function
│   └── dcgan_models.py                # Generator, Discriminator, weights_init
└── results/
    ├── part1_ae_vae/                  # Figures générées (Partie 1)
    └── part2_gan/                     # Figures générées (Partie 2)
```

Pour installer les dépendances et lancer les notebooks localement :
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
*(Les notebooks peuvent également être exécutés directement sur Google Colab ou Kaggle avec accélération GPU.)*
