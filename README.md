# CNN Animals-10 : CNN entraîné de zéro vs transfert d’apprentissage

Devoir de la Partie 7 (Deep Learning, Master IA, DIT). Comparaison, sur les 10 classes d’Animals-10, d’un CNN entraîné de zéro (famille A) et d’un ResNet-18 préentraîné dont on adapte la tête (famille B), avec deux optimiseurs (SGD et Adam) pour chaque famille.

Vidéo de présentation : **À COMPLÉTER (lien)**

## 1. Objectif

Comparer deux familles de modèles sur la classification d’images d’animaux (10 classes) : convergence, surapprentissage, performances par classe et coût d’entraînement. Les conclusions s’appuient sur les mesures de ce dépôt, avec une seule graine (voir les limites).

## 2. Environnement et versions

- Plateforme : Kaggle Notebooks, GPU NVIDIA T4 (une seule carte utilisée), Python 3.13.
- PyTorch 2.11.0 (CUDA 13.0), torchvision 0.26.0, scikit-learn, numpy, pandas, matplotlib, Pillow : voir `requirements.txt`.
- Poids préentraînés : `ResNet18_Weights.IMAGENET1K_V1` (téléchargés automatiquement ; Internet activé dans la session).
- Date des exécutions : 22 décembre 2026.

## 3. Données

- Source : [Animals-10, Alessio Corrado, Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10). Version : celle disponible sur Kaggle le 22 décembre 2026 (numéro de version non relevé), montée dans `/kaggle/input/datasets/alessiocorrado99/animals10`. Date d’accès : 22 décembre 2026.
- Organisation : dossier `raw-img/` avec un sous-dossier par classe (`cane`, `cavallo`, `elefante`, `farfalla`, `gallina`, `gatto`, `mucca`, `pecora`, `ragno`, `scoiattolo`).
- 26 179 images, classes déséquilibrées : de 4 863 (`cane`) à 1 446 (`elefante`), rapport 3,36. Un classifieur qui prédirait toujours `cane` obtiendrait 18,6 % d’accuracy.
- Audit de qualité : aucune image illisible détectée par Pillow, aucun doublon exact (empreinte MD5), 2 images RGBA sur 300 testées (converties en RGB). Doublons approchés et étiquettes erronées non recherchés. Aucune image exclue. Le contrôle d’intégrité complet (≈ 35 min sur Kaggle) et la recherche de doublons ont été exécutés une fois en session interactive ; ils sont désactivés par défaut dans le notebook (`RUN_FULL_AUDIT = False`) pour garder un « Run All » rapide.
- Les données ne sont **pas** dans ce dépôt. Sur Kaggle, ajouter le dataset au notebook (il est monté dans `/kaggle/input`) puis adapter `DATA_ROOT` ; hors Kaggle, télécharger l’archive et placer `raw-img/` dans `data/animals10/`.

## 4. Protocole

- Partitions stratifiées 70 / 15 / 15, graine 42 : 18 325 images en train, 3 927 en validation, 3 927 en test. Elles sont fixées dans `artifacts/split.csv` et identiques pour toutes les expériences ; `artifacts/class_to_idx.json` donne la correspondance classe / indice.
- Prétraitement : taille 224, normalisation ImageNet (moyenne 0,485 / 0,456 / 0,406 ; écart-type 0,229 / 0,224 / 0,225).
- Augmentation (train uniquement) : RandomResizedCrop (scale 0,8–1,0), RandomHorizontalFlip, RandomRotation(10), ColorJitter (brightness 0,2 ; contrast 0,2). Validation et test : Resize(256) + CenterCrop(224), déterministes.
- Budget commun : batch 32, au plus 5 époques, arrêt anticipé avec patience 2 sur le F1 macro de validation, weight decay 1e-4, SGD avec momentum 0,9.
- Recherche de learning rate : 2 valeurs par expérience, 2 époques chacune, choix sur le F1 macro de validation. Valeurs testées : SGD 0,05 et 0,01 ; Adam 1e-3 et 3e-4. Valeurs retenues : voir le tableau de la section 8.
- Graine 42 fixée avant chaque entraînement ; modèle, optimiseur et générateur du DataLoader réinitialisés à chaque essai. `num_workers=4` (au lieu de 0) pour accélérer le chargement ; chaque worker reçoit une graine dérivée. Une graine fixe ne garantit pas des résultats identiques entre machines.
- Les métriques de train sont calculées avec augmentation.

## 5. Modèles

- **A, CNN de zéro** : 4 blocs Conv3×3 → BatchNorm → ReLU → MaxPool (32, 64, 128, 256 filtres), pooling moyen adaptatif, Dropout(0,4), couche linéaire à 10 logits. BatchNorm après la convolution, avant l’activation ; Dropout juste avant la couche finale. Paramètres entraînables : 391 466.
- **B, transfert** : ResNet-18 (`IMAGENET1K_V1`), base entièrement gelée, tête remplacée par Dropout(0,3) + Linear(512, 10). Seule la tête est entraînée ; les BatchNorm de la base sont maintenus en mode `eval()` pour conserver les statistiques ImageNet. Paramètres entraînables : 5 130 (tête linéaire 512 × 10 + 10 biais).
- Perte : `CrossEntropyLoss` sur 10 logits (pas de Softmax avant la perte).

## 6. Lancer les expériences

Dans `notebook.ipynb`, exécuter dans l’ordre : environnement et `DATA_ROOT` → exploration et partitions → transformations et DataLoaders → fonctions d’entraînement → définition des modèles → cellule des quatre expériences (A1, A2, B1, B2). Paramètres modifiables : `DATA_ROOT`, `MAX_EPOCHS`, `PATIENCE`, `NUM_WORKERS`, `RUN_FULL_AUDIT`. Les checkpoints sont écrits dans `checkpoints/` (non versionné) et les historiques dans `results/`.

## 7. Sélection et évaluation

- Meilleur checkpoint de chaque entraînement : F1 macro de validation.
- Une configuration par famille est choisie sur la validation. Les deux checkpoints sont rechargés puis évalués **une seule fois** sur le test, sans nouveau réglage.
- Rechargement : `torch.load("checkpoints/<nom>.pt")` contient `state_dict`, configuration, époque, score de validation, `class_to_idx` et prétraitement ; reconstruire le modèle avec la même fonction (`make_cnn` ou `make_resnet`) puis `load_state_dict`.

## 8. Résultats

**Expériences (validation).** À COMPLÉTER avec `results/summary.csv` : hyperparamètres, paramètres entraînables, meilleure époque, F1 macro de validation, durée.

| Expérience | Famille | Optimiseur | LR | Paramètres entraînables | Meilleure époque | F1 macro val | Durée |
|---|---|---|---|---|---|---|---|
| A1 | CNN de zéro | SGD | | | | | |
| A2 | CNN de zéro | Adam | | | | | |
| B1 | Transfert | SGD | | | | | |
| B2 | Transfert | Adam | | | | | |

**Test final (deux modèles sélectionnés).** À COMPLÉTER : loss, accuracy, précision, rappel et F1 macro ; tableau par classe ; matrices de confusion (`results/`).

## 9. Analyse

À COMPLÉTER en 2 à 3 paragraphes : vitesse de convergence, surapprentissage, classes difficiles, effet de l’optimiseur, compromis performance / coût, au moins cinq erreurs commentées. Distinguer observations et hypothèses.

## 10. Limites et pistes d’amélioration

- Une seule graine : les écarts faibles entre expériences peuvent relever du hasard.
- Recherche de learning rate limitée (2 valeurs, 2 époques) ; base gelée sans fine-tuning ; budget de 8 époques.
- Doublons approchés et étiquettes erronées non recherchés.
- Pistes : répéter avec plusieurs graines, dégeler les dernières couches du ResNet, scheduler de learning rate, augmentation ciblée sur les classes difficiles.

## 11. Structure du dépôt

```text
.
├── notebook.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/        split.csv, class_to_idx.json
└── results/          historiques CSV, summary.csv, figures légères
```

Ne sont pas versionnés : données, checkpoints (`.pt`, `.pth`), identifiants Kaggle.
