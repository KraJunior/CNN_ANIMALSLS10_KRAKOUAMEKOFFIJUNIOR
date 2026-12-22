# CNN Animals-10 : CNN entraîné de zéro vs transfert d’apprentissage

Devoir de la Partie 7 (Deep Learning, Master IA, DIT). Comparaison, sur les 10 classes d’Animals-10, d’un CNN entraîné de zéro (famille A) et d’un ResNet-18 préentraîné dont on adapte la tête (famille B), avec deux optimiseurs (SGD et Adam) pour chaque famille.

Auteur : Kra Kouamé Koffi Junior

Vidéo de présentation : **À COMPLÉTER (lien)**

**Résultat principal** : sur le test, le ResNet-18 adapté (B2) atteint un F1 macro de **0,954**, contre **0,460** pour le meilleur CNN entraîné de zéro (A2), avec au plus 5 époques chacun.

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

La cellule « Restauration des résultats du run » ne sert qu’à reprendre, sur Kaggle, la sortie d’une exécution précédente ajoutée en Input. **Pour une première exécution, ne pas la lancer.**

Tests de débogage, non comptés comme expériences : 3 époques sur environ 600 images, mémorisation d’un seul lot par le CNN (loss de 2,42 à 0,12 en 40 itérations) et vérification de la forme de sortie du ResNet-18.

## 7. Sélection et évaluation

- Meilleur checkpoint de chaque entraînement : F1 macro de validation.
- Une configuration par famille est choisie sur la validation. Les deux checkpoints sont rechargés puis évalués **une seule fois** sur le test, sans nouveau réglage.
- Rechargement : `torch.load("checkpoints/<nom>.pt")` contient `state_dict`, configuration, époque, score de validation, `class_to_idx` et prétraitement ; reconstruire le modèle avec la même fonction (`make_cnn` ou `make_resnet`) puis `load_state_dict`.

## 8. Résultats

### Expériences (validation)

| Expérience | Famille | Optimiseur | LR | Paramètres entraînables | Meilleure époque | F1 macro val | Durée |
|---|---|---|---|---|---|---|---|
| A1 | CNN de zéro | SGD | 0,01 | 391 466 | 4 | 0,4348 | 290 s |
| A2 | CNN de zéro | Adam | 3e-4 | 391 466 | 4 | **0,4464** | 292 s |
| B1 | Transfert | SGD | 0,01 | 5 130 | 1 | 0,9430 | 161 s |
| B2 | Transfert | Adam | 1e-3 | 5 130 | 3 | **0,9520** | 270 s |

La durée est celle de l’entraînement final, hors recherche de learning rate. B1 a été arrêté après 3 époques par l’arrêt anticipé.

Recherche de learning rate (F1 macro de validation, 2 époques) : A1 : 0,05 → 0,248 ; 0,01 → 0,309. A2 : 1e-3 → 0,367 ; 3e-4 → 0,412. B1 : 0,05 → 0,927 ; 0,01 → 0,943. B2 : 1e-3 → 0,9445 ; 3e-4 → 0,9434.

![Courbes de loss et de F1 macro](results/courbes.png)

### Test final (A2 et B2, sélectionnés sur la validation)

| Modèle | Loss | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---|---|---|---|---|
| A2 | 1,404 | 0,514 | 0,557 | 0,449 | 0,460 |
| B2 | 0,138 | 0,959 | 0,961 | 0,948 | 0,954 |

| Classe | A2 précision | A2 rappel | A2 F1 | B2 précision | B2 rappel | B2 F1 | Effectif |
|---|---|---|---|---|---|---|---|
| Chien | 0,386 | 0,834 | 0,528 | 0,924 | 0,988 | 0,955 | 730 |
| Cheval | 0,481 | 0,539 | 0,508 | 0,912 | 0,947 | 0,929 | 393 |
| Éléphant | 0,566 | 0,415 | 0,479 | 1,000 | 0,917 | 0,957 | 217 |
| Papillon | 0,715 | 0,703 | 0,709 | 0,981 | 0,978 | 0,979 | 317 |
| Poule | 0,525 | 0,606 | 0,563 | 0,996 | 0,963 | 0,979 | 465 |
| Chat | 0,500 | 0,052 | 0,094 | 0,987 | 0,944 | 0,965 | 250 |
| Vache | 0,434 | 0,257 | 0,323 | 0,931 | 0,871 | 0,900 | 280 |
| Mouton | 0,597 | 0,293 | 0,393 | 0,919 | 0,912 | 0,915 | 273 |
| Araignée | 0,879 | 0,494 | 0,632 | 0,988 | 0,988 | 0,988 | 723 |
| Écureuil | 0,482 | 0,294 | 0,365 | 0,971 | 0,971 | 0,971 | 279 |

![Matrices de confusion](results/confusions.png)

## 9. Analyse

**Convergence et surapprentissage.** La famille B dépasse 0,94 de F1 macro en validation dès la première époque : les filtres appris sur ImageNet sont directement utiles ici. La famille A progresse lentement et son F1 de train n’atteint que 0,42 à 0,45 après 5 époques : elle est surtout en sous-apprentissage. Sa courbe de validation est instable, avec une chute à la dernière époque (A1 : 0,435 → 0,303 ; A2 : 0,446 → 0,386) alors que le train continue de progresser. Une seule remontée de la loss ne suffit pas à conclure à un surapprentissage. En famille B, le F1 de train reste inférieur à celui de validation ; l’augmentation et le Dropout, actifs seulement à l’entraînement, l’expliquent probablement.

**Optimiseurs.** Adam obtient le meilleur score dans les deux familles, mais les écarts sont faibles (0,012 pour A, 0,009 pour B) et mesurés avec une seule graine : ils ne permettent pas d’affirmer qu’Adam est meilleur. Le learning rate pèse davantage : avec SGD à 0,05, la loss de validation de B1 monte à 1,41 contre 0,25 avec 0,01 à la deuxième époque.

**Classes difficiles et coût.** A2 prédit « chien », la classe majoritaire, pour environ 40 % des images de test alors qu’elle n’en représente que 18,6 %. Son rappel sur les chats n’est que de 5 % (189 chats sur 250 pris pour des chiens). B2 fait surtout des confusions entre grands animaux de ferme, la plus fréquente étant vache → cheval (20 cas) ; la vache est sa classe la plus faible (F1 0,900). Les époques durent à peu près le même temps (54 à 60 s hors première lecture des fichiers), ce qui suggère que le chargement des images domine. À budget comparable, le transfert est nettement préférable, avec 76 fois moins de paramètres entraînés (mais environ 11 millions de paramètres au total dans le ResNet-18, contre 0,39 million pour le CNN).

### Erreurs commentées

Images tirées au hasard parmi les erreurs de test (graine 42), visibles dans le notebook. Les causes proposées sont des hypothèses.

| Modèle | Réel → prédit | Observation | Hypothèse |
|---|---|---|---|
| A2 | Cheval → Éléphant | Cheval noir massif, de face, dans la brume | Silhouette sombre et volumineuse |
| A2 | Araignée → Chien | Petite araignée posée sur des doigts | La peau occupe l’image ; biais vers la classe majoritaire |
| A2 | Écureuil → Chien | Écureuil roux de près | Fourrure et posture proches d’un petit chien |
| A2 | Vache → Cheval | Vaches à poils longs devant un chalet | Poils longs évoquant une crinière |
| B2 | Éléphant → Chien | Éléphants de mer sur le sable | L’image n’est pas un éléphant : étiquette erronée dans le corpus |
| B2 | Éléphant → Mouton | Éléphant de mer dans un pré | Même erreur d’étiquette ; le décor évoque un pâturage |
| B2 | Araignée → Papillon | Très gros plan au microscope | Image très différente des photos habituelles |
| B2 | Cheval → Chien | Cheval blanc tacheté dans la neige | La robe tachetée évoque un dalmatien |

## 10. Limites et pistes d’amélioration

- Une seule graine : les écarts faibles entre expériences peuvent relever du hasard.
- Recherche de learning rate limitée (2 valeurs, 2 époques) ; base gelée sans fine-tuning ; budget de 5 époques.
- Doublons approchés et étiquettes erronées non recherchés systématiquement. L’examen des erreurs montre au moins deux images d’éléphants de mer classées « éléphant » ; elles n’ont pas été retirées.
- Pistes : répéter avec plusieurs graines, dégeler les dernières couches du ResNet, scheduler de learning rate, augmentation ciblée sur les classes difficiles.

## 11. Structure du dépôt

```text
.
├── notebook.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/        split.csv, class_to_idx.json
└── results/          historiques CSV, summary.csv, test_final.csv, courbes.png, confusions.png
```

Ne sont pas versionnés : données, checkpoints (`.pt`, `.pth`), identifiants Kaggle.
