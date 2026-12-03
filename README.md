# Prédiction de matchs de tennis (ATP)

Modèle de machine learning qui estime la probabilité de victoire de chaque joueur d'un match ATP, à partir de l'historique des matchs depuis 2015. Le modèle est validé en walk-forward, une année après l'autre, sur des données qu'il n'a jamais vues, et comparé aux cotes du marché.

Projet personnel, 2025 – 2026.

## Approche

### Variables (construites dans l'ordre chronologique)

Chaque match est décrit uniquement avec l'information disponible **avant** qu'il se joue. Le jeu de données est reconstruit match par match, et les statistiques des joueurs ne sont mises à jour qu'après chaque résultat, ce qui évite toute fuite du futur vers le passé.

19 variables, toutes exprimées en différence entre les deux joueurs :

| Famille | Variables |
|---|---|
| Elo | Elo global, Elo par surface. Le facteur K dépend du niveau du tournoi (Grand Chelem > Masters 1000 > ATP 500 > ATP 250) et il est majoré en finale |
| Forme | Taux de victoire global, par surface, sur les 5, 50 et 100 derniers matchs, dans le tournoi ; sets décisifs récents |
| Confrontations directes | Bilan des confrontations directes global et par surface |
| Fatigue | Jours de repos, sets joués au match précédent, matchs sur les 7 derniers jours |
| Contexte | Classement, points ATP, niveau du tournoi, tour, rapport des cotes |

### Modèle

- Classifieur **LightGBM** (binaire), régularisé : profondeur 4, `min_child_samples=50`, régularisation L1 et L2.
- **Calibration de Platt** des probabilités sur une année de validation.

### Validation walk-forward

Pour chaque année de test Y, de 2018 à 2024 :

- **entraînement** sur toutes les années avant Y−1 ;
- **calibration** sur Y−1 ;
- **test** sur Y, hors échantillon.

Les métriques utilisées sont l'AUC, le Brier score, la log loss, l'accuracy et les courbes de calibration, avec des intervalles de confiance par bootstrap.

## Résultats

| | |
|---|---|
| AUC hors échantillon par année (2018 → 2024) | ≈ 0,72 · 0,72 · 0,75 · 0,74 · 0,75 · 0,74 · 0,75 |
| Simulation face aux cotes du marché (hors échantillon) | rendement moyen −5,3 %, IC 95 % [−10,6 % ; −0,2 %] |

Le modèle classe correctement les matchs, mais **il ne bat pas le marché** : face aux cotes des bookmakers, la stratégie simulée n'est pas rentable. Le rapport des cotes est d'ailleurs la variable la plus importante du modèle. Ce résultat négatif est conservé tel quel : il fait partie des conclusions du projet.

![Validation walk-forward](walkforward_results.png)

## Structure

```
lgbmtennis.py        Construction des variables, validation walk-forward, entraînement du modèle final, graphiques
predictions.py       Prédiction d'un match à partir du modèle et des statistiques sauvegardées
api_request.py       Récupération des matchs du jour et des cotes (API tennis RapidAPI), puis prédiction
API.py               API FastAPI : /predict (un match), /getPredictions (matchs d'un jour), pages web
index.html, static/  Interface web : saisie d'un match et affichage de la prédiction
autoBet.html         Interface web : prédictions des matchs d'une journée
data/                Historique ATP, un fichier CSV par saison
```

Scripts d'exploration conservés pour référence : `predict_xgb.py`, `predict_xgb_2.py` (XGBoost), `sgdtennis.py` (SGD), `lgbmtennis_regression.py`, `tennis.py`, `accuracy.py`.

## Utilisation

```bash
pip install -r requirements.txt

# 1. Entraînement + validation walk-forward
#    (génère les modèles .pkl et walkforward_results.png)
python lgbmtennis.py

# 2. API et interface web
export RAPIDAPI_KEYS="cle1,cle2"   # requis uniquement pour les prédictions du jour
uvicorn API:app --reload
```

Ouvrir ensuite http://127.0.0.1:8000 (prédiction d'un match) ou http://127.0.0.1:8000/autoBet (matchs du jour).

Les clés RapidAPI se lisent uniquement dans la variable d'environnement `RAPIDAPI_KEYS`, avec plusieurs clés séparées par des virgules (voir `.env.example`). Aucune clé ne doit être écrite dans le code.

## Limites

- La comparaison aux cotes montre l'absence d'avantage exploitable : les mises indicatives calculées par l'interface (critère de Kelly fractionnaire) sont **expérimentales** et ne constituent pas une stratégie validée.
- Le modèle ne connaît ni les blessures, ni les abandons à venir, ni l'état de forme hors matchs officiels.
- Les noms de joueurs renvoyés par l'API en direct doivent être harmonisés avec ceux de l'historique (`NAME_FIXES` dans `api_request.py`).
