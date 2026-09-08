# Automatisation ARAC — points, limites, alertes

Ce dossier (`arac_automation/`) fournit une base modulaire et configurable pour
automatiser trois tâches récurrentes sur un système ARAC :

1. **Création des points** (`points.py`) — charge des enregistrements depuis
   une source (CSV, Excel, base de données ou API) et construit des `Point`
   validés (id, nom, type, valeur nominale, coordonnées, champs additionnels).
2. **Ajustement des limites** (`limits.py`) — calcule les seuils haut/bas par
   point à partir de règles configurables (`limite = nominal ± X %`, ou
   limites fixes), avec une règle par défaut en secours.
3. **Traitement des alertes** (`alerts.py`) — compare des valeurs mesurées aux
   limites calculées, classe chaque dépassement par gravité (critical / major
   / minor selon des seuils configurables), génère un rapport CSV, écrit un
   flux JSON exploitable par un dashboard, journalise, et peut envoyer un
   email (SMTP) si activé.

Chaque tâche est une classe indépendante pilotée par un unique fichier de
config YAML (`config.example.yaml`), avec logs (console + fichier rotatif) et
gestion d'erreurs (les enregistrements invalides sont journalisés et ignorés
plutôt que de faire échouer tout le run).

Les **identifiants de points en double** dans une source sont en revanche
traités comme une erreur de qualité de données : par défaut
(`points.on_duplicate: error`) l'import s'arrête. Pour un import plus
tolérant, `skip` conserve la première occurrence et ignore les suivantes,
`keep_last` remplace par la dernière. Le mapping de colonnes
(`id_column`, `nominal_value_column`, `required_fields`) doit désigner les
noms réellement présents dans la source ; les noms d'exemple `point_id` /
`nominal_value` dans `required_fields` sont réécrits automatiquement si vous
changez seulement les colonnes mappées.

## Essayer immédiatement (données d'exemple, dépendances stdlib uniquement)

```bash
pip install -r requirements-arac-automation.txt
python -m arac_automation.cli --config config.example.yaml run-all \
    --values arac_automation/sample_data/values_sample.csv
```

Cela va : créer les points depuis `sample_data/points_sample.csv`, calculer
leurs limites selon les règles de l'exemple, comparer aux valeurs de
`values_sample.csv`, et écrire `reports/alerts_report.csv` +
`reports/dashboard_alerts.json` + les logs dans `logs/arac_automation.log`.

Commandes individuelles disponibles : `create-points`, `adjust-limits`,
`process-alerts` (voir `python -m arac_automation.cli --help`).

```bash
pytest tests/test_arac_automation.py
```

## Questions ouvertes à répondre pour finaliser l'intégration

Ce squelette a été construit sans pouvoir échanger en direct avec vous (tâche
lancée automatiquement/planifiée). Il est fonctionnel et testable tel quel
avec des fichiers CSV, mais **trois familles de questions** restent à
trancher pour le coller exactement à votre système ARAC :

### 1. Format exact des données
- Quelles sont les colonnes réelles de votre export de points (CSV/Excel) ou
  le schéma de votre table/API ? Les noms utilisés ici (`point_id`, `name`,
  `type`, `nominal_value`, `unit`, `x`/`y`/`z`) sont des hypothèses.
- Système de coordonnées utilisé (repère 2D/3D, unité, référentiel) ?
- Y a-t-il des champs obligatoires supplémentaires spécifiques à ARAC
  (zone, ligne de production, code équipement, etc.) ?

### 2. Environnement technique
- Quel logiciel ARAC précisément (nom/éditeur/version) ? A-t-il une API REST,
  un SDK, ou faut-il passer par sa base de données directement ?
  `data_sources.py` prévoit déjà les 4 cas (CSV/Excel/DB/API) mais
  l'authentification et le format des payloads réels sont à préciser.
- Si API : méthode d'authentification (token bearer, clé API, OAuth) ?
  Le chargeur GET actuel lit **une seule page** ; la pagination n'est pas
  implémentée (à ajouter si l'API ARAC page les résultats).
- Si base de données : moteur (PostgreSQL, SQL Server, Oracle...) et
  droits d'écriture disponibles pour créer/modifier des points et limites ?
- Existe-t-il déjà un mécanisme ARAC natif de import/export en masse à
  réutiliser plutôt que de réécrire les points un par un ?

### 3. Format de sortie souhaité
- Pour les alertes : un simple fichier CSV/log suffit-il, ou faut-il une
  intégration email (SMTP interne — hôte/port/compte à fournir) ?
  Si l'email est activé, `encryption` vaut `starttls` (défaut), `ssl` ou
  `none` ; les identifiants manquants (`${ENV:...}` non définis) font
  échouer le run immédiatement plutôt qu'au moment de l'envoi.
- Existe-t-il un dashboard existant (Grafana, PowerBI, interface ARAC
  native) ? Le module écrit aujourd'hui un JSON générique
  (`reports/dashboard_alerts.json`) qu'il faudra adapter au format attendu
  par cet outil, ou remplacer par un appel API si le dashboard en expose un.
  Un run sans alerte **vide** ce fichier (et le CSV de rapport) pour ne
  pas laisser un état périmé.
- Faut-il archiver l'historique des alertes (base de données, fichier daté),
  ou seulement l'état courant ?

Une fois ces réponses connues, `data_sources.py` (mapping des colonnes),
`config.example.yaml` (règles de limites réelles, seuils de gravité,
destinataires email) et `alerts.py::_write_dashboard_feed` sont les points
d'ajustement principaux.
