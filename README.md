# Groupe 7 – Predict Students' Dropout and Academic Success

**Membres et rôles :**
- CHUEMBOU MBAH Adrien Duval – Pipeline complet : Docker/Airflow, DAGs, suivi MLflow, champion/challenger, monitoring de la dérive, lot hebdomadaire
- Abdelhadi JAZOULI – 3e modèle (gradient boosting), présentation ; mise en place des 2 premiers modèles avec LE Quang DAT
- LE Quang DAT – Mise en place et comparaison des 2 premiers modèles (régression logistique, forêt aléatoire)

**Lien de la vidéo :** _à compléter_
**Lien du code (GitHub) :** https://github.com/AdrienDuval/academic_churn-mlops (copie aussi sur DagsHub : https://dagshub.com/AdrienDuval/academic_churn-mlops)
**Lien de l'interface MLflow (DagsHub) :** https://dagshub.com/AdrienDuval/academic_churn-mlops.mlflow

---

## Le projet en une phrase

Un pipeline Airflow qui **prépare** les données, **entraîne** un modèle suivi dans MLflow, puis **l'enregistre seulement s'il est meilleur** que le modèle actuel (le « champion »).

```
prepare_data  ──►  train  ──►  register_if_better
```

(Avec le bonus 1, deux tâches de contrôle de la dérive s'ajoutent avant, et une mise à jour de la référence après.)

![Graph du DAG après une exécution](captures/02_airflow_graph.png)

---

## Données

| | |
|---|---|
| Fichier | `data/students_dropout.csv` (séparateur `;`) |
| Lignes | 4 424 étudiants |
| Variables | 36 (profil, admission, notes des semestres, situation financière, économie) |
| Cible | `abandon` = 1 si l'étudiant a abandonné (`Target == "Dropout"`), sinon 0 |
| Cas positifs | **32,1 %** (1 étudiant sur 3 abandonne) |
| Découpage | 80 % entraînement (3 539) / 20 % test (885), stratifié, `seed=42` |

**Ce qu'on a changé dans `prepare_data.py` :**
- lecture avec `sep=";"` ;
- `df.columns.str.strip()` : un nom de colonne contient une tabulation invisible ;
- création de la cible `abandon`, puis suppression de `Target` (sinon le modèle lit la réponse) ;
- contrôles : pas de valeur manquante, que des colonnes numériques, cible bien 0/1. Si un contrôle échoue, le script s'arrête et la tâche Airflow devient rouge.

---

## Métrique

**La métrique la plus importante pour nous : le recall (rappel).**

Rater un étudiant qui va abandonner coûte plus cher qu'une fausse alerte : une fausse alerte = un conseiller parle à un étudiant qui allait bien ; un abandon raté = un étudiant perdu.

**Pour choisir le champion, on compare le F1** : il équilibre recall et précision. Un modèle qui dirait « abandon » pour tout le monde aurait un recall de 100 % mais serait inutile ; le F1 l'empêche de gagner.

---

## Résultats : les 2 runs comparés

Seul le réglage `class_weight` change entre les deux runs (régression logistique dans les deux cas).

| Run | accuracy | precision | **recall** | **f1** | roc_auc |
|---|---|---|---|---|---|
| `logreg-none` | **0,886** | **0,889** | 0,736 | 0,805 | 0,927 |
| `logreg-balanced` | 0,873 | 0,787 | **0,831** | **0,808** | 0,927 |

**Réglage retenu : `class_weight = balanced`.**
Il détecte **83 % des abandons au lieu de 74 %** (+9,5 points de recall), avec un F1 légèrement meilleur. En échange, un peu plus de fausses alertes.

![Comparaison des 2 runs dans MLflow](captures/06_mlflow_compare.png)

---

## Champion / challenger

`register_if_better` compare le F1 du nouveau modèle (challenger) à celui du modèle qui a l'alias `champion` :
- pas encore de champion → on enregistre le modèle et on lui donne l'alias `champion` ;
- challenger **strictement** meilleur → nouvelle version, l'alias passe dessus ;
- sinon → rien n'est enregistré.

| Lancement | Résultat |
|---|---|
| 1er | `no champion yet` → **`academic_churn-model` version 1, alias `champion`** |
| 2e | F1 0,8082 contre 0,8082 → **pas de nouvelle version**, le champion reste la version 1 |

**Pourquoi le 2e lancement ne crée pas de version :** mêmes données, même découpage (`seed=42`), même réglage → exactement le même F1. Égal n'est pas « meilleur », donc on ne remplit pas le registre avec une copie identique.

**1er lancement** – le modèle devient champion :

![Log de register_if_better, 1er lancement](captures/03_airflow_log_register_1.png)

**2e lancement** – pas de nouvelle version :

![Log de register_if_better, 2e lancement](captures/04_airflow_log_register_2.png)

**Le modèle dans le registre**, avec l'alias `champion` :

![academic_churn-model version 1 avec l'alias champion](captures/07_mlflow_model_champion.png)

---

## Comment lancer le projet

1. Copier `.env.example` en `.env` et y mettre son token DagsHub.
2. Mettre le fichier de données dans `data/students_dropout.csv`.
3. Lancer Airflow :
   ```
   docker compose up airflow-init
   docker compose up -d
   ```
4. Ouvrir http://localhost:8080 (`airflow` / `airflow`), activer `academic_churn_pipeline`, cliquer **Trigger**.

Paramètres du formulaire : `raw_file` (fichier à traiter), `model` (`logreg`, `rf` ou `gb`), `class_weight` (`balanced` ou `none`).

![Formulaire Déclencher avec les paramètres](captures/01_airflow_trigger_form.png)

```
dags/academic_churn_pipeline.py       le pipeline (contrôle de dérive + 3 tâches + mise à jour de la référence)
dags/academic_churn_weekly_batch.py   le lot hebdomadaire (génère un lot et lance le pipeline)
scripts/prepare_data.py               préparation + contrôles
scripts/train.py                      entraînement + suivi MLflow
scripts/register_if_better.py         champion / challenger
scripts/simulate_batch.py             fabrique un lot, avec ou sans dérive
scripts/check_drift.py                détecte la dérive (test de Kolmogorov-Smirnov)
captures/                             captures d'écran (preuves)
```

---

## Bonus réalisés

- **Bonus 3 – Choisir le modèle au lancement** : listes déroulantes `model` et `class_weight` dans le formulaire Déclencher, sans modifier le code.
  Lancement avec `model = rf` (forêt aléatoire, `balanced`) :

  | | accuracy | precision | recall | f1 | roc_auc |
  |---|---|---|---|---|---|
  | champion v1 (`logreg`) | 0,873 | 0,787 | **0,831** | **0,808** | 0,927 |
  | challenger `rf` | **0,881** | **0,881** | 0,729 | 0,798 | **0,931** |
  | challenger `gb` (gradient boosting) | 0,877 | 0,811 | 0,803 | 0,807 | 0,930 |

  **Décision de `register_if_better` :**
  - `rf` : F1 0,798 < 0,808 → **pas de nouvelle version**. Moins de fausses alertes, mais rate plus d'abandons (recall 0,73 contre 0,83).
  - `gb` : F1 0,807 < 0,808 → **pas de nouvelle version**. Très proche du champion, mais pas strictement meilleur.

  Le champion reste la régression logistique (version 1) : c'est le modèle qui détecte le plus d'abandons, et le plus simple à expliquer.

  ![Log de register_if_better avec rf](captures/09_bonus3_log_register_rf.png)

- **Bonus 1 – Monitoring de la dérive** : le DAG vérifie la dérive **avant** d'entraîner.

  ```
  check_drift ─► drift_detected ─► prepare_data ─► train ─► register_if_better ─► update_reference
                 (porte : si pas de dérive, tout ce qui suit est ignoré)
  ```

  - `simulate_batch.py` fabrique un lot de 2 000 étudiants à partir de notre fichier : `batch_ok.csv` (rien changé) et `batch_drift.csv` (**`Admission grade` baissée de 20 points**, moyenne 127 → 107).
  - `check_drift.py` compare chaque colonne du lot avec `reference.csv` (les données du dernier entraînement) avec un test de **Kolmogorov-Smirnov**. Seuil strict `0,05 / 36` pour éviter les fausses alertes dues au hasard. Résultat enregistré dans l'expérience MLflow **`academic_churn-monitoring`**.
  - Après un réentraînement, `update_reference` remplace la référence par le lot : il devient la nouvelle « normale ».

  | Lancement | `check_drift` | Suite du pipeline |
  |---|---|---|
  | `batch_ok.csv` | 0/36 colonnes en dérive → `no_drift` | Entraînement **ignoré** (tâches en *skipped*) |
  | `batch_drift.csv` | Dérive sur **`Admission grade`** (ks = 0,578, p ≈ 0) → `drift` | **Réentraînement** : F1 0,788 < 0,808 → champion v1 conservé, la référence devient `batch_drift.csv` |

  **Sans dérive** – les tâches après la porte sont ignorées :

  ![Lot sans dérive : entraînement ignoré](captures/11_bonus1_no_drift_skipped.png)

  **Avec dérive** – `check_drift` trouve la colonne modifiée :

  ![Lot avec dérive : Admission grade détectée](captures/12_bonus1_drift_check_log.png)

  **Le contrôle enregistré dans `academic_churn-monitoring`** :

  ![Contrôle de dérive dans MLflow](captures/15_bonus1_monitoring_run_drift.png)

  **Production automatique chaque semaine** : un 2e DAG, `academic_churn_weekly_batch` (`@weekly`), joue le rôle du « monde extérieur ». Chaque lundi, `generate_batch` crée un nouveau lot à partir de la référence, avec une dérive tirée au hasard (1 semaine sur 2 sans dérive ; sinon `admission`, `tuition` ou `age`), puis `trigger_pipeline` lance `academic_churn_pipeline` sur ce lot. Le pipeline décide seul : dérive → réentraînement, sinon rien. `max_active_runs=1` empêche deux lancements de se marcher dessus (ils partagent `reference.csv`).

  | Semaine | Lot généré | `check_drift` | Résultat |
  |---|---|---|---|
  | 1 | `batch_..._tuition.csv` | Dérive sur `Tuition fees up to date` | Réentraînement, F1 0,767 < 0,808 → champion v1 conservé |
  | 2 | `batch_..._none.csv` | 0/36 → `no_drift` | Entraînement ignoré |

  Le modèle réentraîné sur le lot (1 600 lignes seulement) n'a pas battu le champion : `register_if_better` a donc gardé la version 1. Le pipeline réagit bien à la dérive, mais ne remplace le modèle que s'il est vraiment meilleur.

---

## Difficultés rencontrées et solutions

| Difficulté | Solution |
|---|---|
| `git clone` refusé (authentification) | Utiliser le **token** DagsHub à la place du mot de passe |
| Page Airflow vide au démarrage (`ERR_EMPTY_RESPONSE`) | Attendre que les conteneurs passent `healthy` (pip installe les paquets à chaque démarrage) |
| Git Bash transforme `/opt/airflow/...` en `C:/Program Files/Git/opt/...` | Lancer les `docker compose exec` depuis **PowerShell** |
| Le DAG disparaît d'Airflow après une mise en veille du PC | Horloge du conteneur décalée → `docker compose restart airflow-dag-processor` |
| Erreur `The key 'run_id' ... is reserved` | `run_id` est un nom réservé par Airflow → argument renommé `mlflow_run_id` |
| `Unable to find a logged_model ... under run` | MLflow 3 range le modèle à part (id `m-...`) → enregistrement avec `models:/<model_id>` au lieu de `runs:/<run_id>/model` |
