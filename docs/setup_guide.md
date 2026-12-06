# Guide Complet Pas-à-Pas — Terminer l'Atelier 4 (Lab 4) de A à Z

Ce guide détaille **toutes les étapes exactes** à suivre depuis la création de votre dépôt GitHub jusqu'à la remise finale du travail, afin de valider 100 % des exigences du cahier des charges (`Atelier4.md`).

---

## Vue d'ensemble des étapes

1. [Étape 1 : Créer le dépôt sur GitHub](#étape-1--créer-le-dépôt-sur-github)
2. [Étape 2 : Initialiser Git en local et faire le premier push](#étape-2--initialiser-git-en-local-et-faire-le-premier-push)
3. [Étape 3 : Exécuter la Partie 1 (AE & VAE sur MNIST) sur Kaggle ou Google Colab](#étape-3--exécuter-la-partie-1-ae--vae-sur-mnist-sur-kaggle-ou-google-colab)
4. [Étape 4 : Exécuter la Partie 2 (DCGAN sur Abstract Art Gallery) sur Kaggle (recommandé) ou Colab](#étape-4--exécuter-la-partie-2-dcgan-sur-abstract-art-gallery-sur-kaggle-recommandé-ou-colab)
5. [Étape 5 : Récupérer les résultats (graphiques + notebooks exécutés) dans le projet local](#étape-5--récupérer-les-résultats-graphiques--notebooks-exécutés-dans-le-projet-local)
6. [Étape 6 : Finaliser le `README.md` (rapport + chiffres + synthèse)](#étape-6--finaliser-le-readmemd-rapport--chiffres--synthèse)
7. [Étape 7 : Commit final, Push sur GitHub et Checklist de vérification](#étape-7--commit-final-push-sur-github-et-checklist-de-vérification)

---

## Étape 1 : Créer le dépôt sur GitHub

1. Connectez-vous sur [https://github.com](https://github.com).
2. Cliquez sur le bouton **`+`** (en haut à droite) → **New repository**.
3. Remplissez les champs :
   - **Repository name** : par exemple `LSI-DeepLearning-Lab4-AE-VAE-GAN` (ou `atelier4-deep-learning`).
   - **Description** : `Lab 4 Deep Learning (Cycle d'Ingénieur LSI) - Auto-Encoder, Variational Auto-Encoder (MNIST) & DCGAN (Abstract Art Gallery) with PyTorch`.
   - **Visibility** : **Public** (pour que le professeur puisse le consulter facilement).
   - **IMPORTANT** : Ne cochez **NI** *Add a README file*, **NI** *Add .gitignore*, **NI** *Choose a license* (car nous avons déjà créé ces fichiers localement dans `lab4_deep_learning/`).
4. Cliquez sur **Create repository**.
5. Copiez l'URL HTTPS (ou SSH) du dépôt qui s'affiche, par exemple :
   `https://github.com/ahyahya1616/lab4_deep_learning.git`

---

## Étape 2 : Initialiser Git en local et faire le premier push

Ouvrez un terminal dans le dossier `/home/yahya-ahmane/deep_learning/lab4` et exécutez :

```bash
cd /home/yahya-ahmane/deep_learning/lab4

# 1. Initialiser Git sur la branche main
git init -b main

# 2. Vérifier votre identité Git (si ce n'est pas déjà configuré)
git config user.name "Yahya Ahmane"
git config user.email "ahmaneyahya10@gmail.com"

# 3. Vérifier les fichiers qui seront suivis (vérifiez que .gitignore fonctionne)
git status

# 4. Faire le premier commit
git add .
git commit -m "Initial setup: repo structure, AE/VAE & DCGAN notebooks and models"

# 5. Lier le dépôt distant GitHub
git remote add origin https://github.com/ahyahya1616/lab4_deep_learning.git

# 6. Pousser sur GitHub
git push -u origin main
```

> **Note d'authentification GitHub** : Si Git vous demande un mot de passe en HTTPS, utilisez un **Personal Access Token (PAT)** GitHub (Settings → Developer settings → Personal access tokens) ou configurez une clé SSH.

---

## Étape 3 : Exécuter la Partie 1 (AE & VAE sur MNIST) sur Kaggle ou Google Colab

Le notebook `experiments/01_mnist_ae_vs_vae.ipynb` télécharge MNIST automatiquement. Vous pouvez l'exécuter sur **Google Colab** ou **Kaggle** (temps d'exécution : ~2–3 minutes sur GPU).

### Option A — Sur Google Colab (très rapide pour MNIST)
1. Allez sur [https://colab.research.google.com](https://colab.research.google.com).
2. Cliquez sur **File → Upload notebook** et importez `experiments/01_mnist_ae_vs_vae.ipynb`.
3. Activez le GPU : **Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save**.
4. Lancez tout le notebook : **Runtime → Run all** (`Ctrl+F9`).
5. Attendez la fin de l'exécution et **notez les métriques finales** affichées dans la cellule `Résultats sur le Test Set` (Reconstruction BCE de l'AE, Total Loss / Recon BCE / KL du VAE).
6. Téléchargez les images générées :
   - Ouvrez le panneau Fichiers (icône dossier à gauche) → `outputs/mnist_ae_vae/`.
   - Vous pouvez aussi exécuter dans une cellule temporaire :
     ```python
     !zip -r part1_results.zip outputs/mnist_ae_vae
     from google.colab import files
     files.download("part1_results.zip")
     ```
7. Téléchargez le notebook **exécuté (avec ses graphiques et outputs)** : **File → Download → Download .ipynb**.

### Option B — Sur Kaggle
1. Allez sur [https://www.kaggle.com/code](https://www.kaggle.com/code) → **New Notebook**.
2. **File → Import Notebook** → importez `experiments/01_mnist_ae_vs_vae.ipynb`.
3. Dans le panneau de droite (**Session options**) :
   - **Accelerator** : `GPU T4 x2` ou `GPU P100`.
   - **Internet** : **ON** (nécessaire pour télécharger MNIST via `torchvision`).
4. Cliquez sur **Run All**.
5. À la fin, téléchargez les 5 images depuis `/kaggle/working/outputs/mnist_ae_vae/` (ou zippez-les) et faites **File → Download Notebook**.

### Fichiers attendus pour la Partie 1
Vérifiez que vous obtenez bien ces **5 images** dans `outputs/mnist_ae_vae/` :
- `loss_curves.png`
- `reconstructions.png`
- `vae_samples.png`
- `latent_space.png`
- `vae_manifold.png`

---

## Étape 4 : Exécuter la Partie 2 (DCGAN sur Abstract Art Gallery) sur Kaggle (recommandé) ou Colab

> **Recommandation forte : utilisez Kaggle** pour la Partie 2 ! Le dataset `bryanb/abstract-art-gallery` y est nativement hébergé et s'attache en 2 clics sans configuration de clé API.

### Option A — Sur Kaggle (Recommandé)
1. Allez sur [https://www.kaggle.com/code](https://www.kaggle.com/code) → **New Notebook**.
2. **File → Import Notebook** → importez `experiments/02_abstract_art_dcgan.ipynb`.
3. **Ajoutez le dataset** :
   - Dans le panneau de droite (**Input**), cliquez sur **+ Add Input**.
   - Recherchez **`abstract-art-gallery`** (auteur : `bryanb`, URL : `kaggle.com/datasets/bryanb/abstract-art-gallery`).
   - Cliquez sur le bouton **`+`** à côté du dataset pour l'attacher au notebook.
4. **Activez le GPU** :
   - Dans **Session options → Accelerator**, sélectionnez **`GPU T4 x2`** ou **`GPU P100`**.
5. Cliquez sur **Run All** et laissez l'entraînement tourner (environ 5 à 10 minutes pour 80 époques sur GPU).
   - *Astuce* : Si vous voulez des images encore plus détaillées et avez du temps, vous pouvez passer `"epochs": 100` dans `CONFIG`. Si vous voulez un test rapide d'abord, testez `"epochs": 50`.
6. À la fin, téléchargez les images générées depuis `/kaggle/working/outputs/abstract_art_gan/` :
   ```python
   !zip -r part2_results.zip outputs/abstract_art_gan
   ```
   Puis téléchargez `part2_results.zip` depuis l'onglet Output à droite, et téléchargez le notebook exécuté (**File → Download Notebook**).

### Option B — Sur Google Colab
1. Importez `experiments/02_abstract_art_dcgan.ipynb` sur Google Colab et activez le **T4 GPU**.
2. Dans la **cellule 2** (chargement du dataset), **décommentez** les 4 lignes `kagglehub` :
   ```python
   !pip install -q kagglehub
   import kagglehub
   DATA_ROOT = kagglehub.dataset_download("bryanb/abstract-art-gallery")
   print("Dataset téléchargé dans :", DATA_ROOT)
   ```
3. Lancez **Runtime → Run all**.
4. Téléchargez `outputs/abstract_art_gan/` (zippé) et le notebook exécuté (`.ipynb`).

### Fichiers attendus pour la Partie 2
Vérifiez que vous obtenez bien ces **5 images** dans `outputs/abstract_art_gan/` :
- `dataset_samples.png`
- `evaluation_curves.png`
- `training_progression.png`
- `real_vs_fake.png`
- `rgb_histograms.png`

---

## Étape 5 : Récupérer les résultats dans le projet local

Une fois les téléchargements effectués depuis Kaggle/Colab :

1. **Remplacez les 2 notebooks** dans `lab4_deep_learning/notebooks/` par les versions **exécutées** (qui contiennent toutes les sorties texte et les graphiques déjà affichés) :
   - `lab4_deep_learning/experiments/01_mnist_ae_vs_vae.ipynb`
   - `lab4_deep_learning/experiments/02_abstract_art_dcgan.ipynb`
2. **Décompressez les images** dans les dossiers correspondants :
   - Les 5 PNG de la Partie 1 dans `lab4_deep_learning/outputs/mnist_ae_vae/`
   - Les 5 PNG de la Partie 2 dans `lab4_deep_learning/outputs/abstract_art_gan/`

Vérifiez depuis le terminal :
```bash
ls -la outputs/mnist_ae_vae/
ls -la outputs/abstract_art_gan/
```

---

## Étape 6 : Finaliser le `README.md` (rapport + chiffres + synthèse)

Ouvrez `lab4_deep_learning/README.md` et mettez à jour les éléments suivants :

1. **Votre nom et prénom** en haut du fichier (`**Étudiant :** ...`).
2. **Le tableau des résultats quantitatifs (Partie 1)** : remplacez les `TODO` par les valeurs exactes affichées sur le Test Set MNIST (`AE Recon BCE`, `VAE Recon BCE`, `VAE KL`, `VAE Total Loss`).
3. **Vérifiez les conclusions (Partie 1 & Partie 2)** : ajustez-les légèrement si vous observez un détail particulier sur vos courbes (ex. valeur exacte de la KL divergence RGB obtenue en Partie 2, époque à laquelle les formes abstraites deviennent nettes, etc.).
4. **Relisez et personnalisez la « Synthèse personnelle des apprentissages »** (exigée explicitement par le professeur dans `Atelier4.md`).

> **Optionnel** : Vous pouvez supprimer `docs/setup_guide.md` avant le push final si vous ne souhaitez pas qu'il apparaisse sur le dépôt GitHub rendu au professeur (ou l'ajouter dans `.gitignore`).

---

## Étape 7 : Commit final, Push sur GitHub et Checklist de vérification

Dans le terminal, poussez vos notebooks exécutés, vos graphiques et votre `README.md` complété :

```bash
cd /home/yahya-ahmane/deep_learning/lab4

# Vérifier les fichiers modifiés/ajoutés (aucun dataset lourd ne doit apparaître !)
git status

# Ajouter les fichiers
git add README.md experiments/ outputs/

# Créer le commit final
git commit -m "Add trained notebooks, evaluation plots, and complete Lab 4 report"

# Pousser sur GitHub
git push origin main
```

### Checklist finale avant de soumettre le lien GitHub au professeur

Ouvrez votre dépôt sur GitHub dans le navigateur et vérifiez :
- [ ] Le `README.md` s'affiche proprement et **toutes les images** (Partie 1 et Partie 2) se chargent sans lien cassé.
- [ ] Les valeurs `TODO` du `README.md` ont toutes été remplacées par vos vrais résultats.
- [ ] La **synthèse personnelle** est bien présente dans le `README.md`.
- [ ] Les deux notebooks dans `notebooks/` s'ouvrent sur GitHub avec leurs **cellules exécutées** et leurs graphiques visibles.
- [ ] Aucun fichier volumineux de dataset (`data/`, `.zip`) n'a été poussé par erreur.
- [ ] Le dépôt est bien **Public** (ou le professeur y a accès si privé).
