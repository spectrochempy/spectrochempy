[Maintainers](README.md)

# Procédure de publication

## Prérequis

### Secrets GitHub nécessaires

Les secrets suivants doivent être définis dans
[Settings → Secrets and variables → Actions](https://github.com/spectrochempy/spectrochempy/settings/secrets/actions)
du dépôt `spectrochempy/spectrochempy` :

| Secret | Usage |
|--------|-------|
| `ANACONDA_API_TOKEN` | Publication sur Anaconda.org (compte `spectrocat`) — core + plugins |
| `RELEASER_APP_PRIVATE_KEY` | Clé privée de la GitHub App `spectrochempy-releaser` (préparation des releases core via PR draft, et contournement des règles pour les pushes/tags de release plugin) |

| Variable | Usage |
|----------|-------|
| `RELEASER_APP_ID` | App ID de la GitHub App `spectrochempy-releaser` |

> **Note PyPI** : le package **core** (`spectrochempy`) et les **plugins**
> utilisent tous [Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
> (OIDC) via respectivement `build_package.yml` et `publish_plugins.yml`.
> Aucun secret API token n'est requis pour la publication sur PyPI ou TestPyPI.
>
> Vérifier que chaque plugin a bien un Trusted Publisher configuré sur
> PyPI et TestPyPI (paramètres du projet → Publishing → Add a new publisher) :
> owner `spectrochempy`, repository `spectrochempy`, workflow `publish_plugins.yml`,
> environment laissé vide.

### Règles de protection GitHub (rulesets) utilisées par les workflows de release

La branche `master` est protégée par un **branch ruleset** au niveau du dépôt.

Les PR ordinaires doivent satisfaire les checks requis configurés et les
règles de review. La GitHub App `spectrochempy-releaser` est ajoutée à la
liste de *bypass* du ruleset avec le niveau **Always allow**.

Ce bypass est nécessaire car `release_plugin.yml` crée un commit de bump de
version et le pousse directement sur `master` avant de créer le tag de
release.

Pour les **releases core**, le workflow `prepare_new_release.yml`
s'authentifie désormais aussi avec cette GitHub App, mais dans un mode plus
strict : l'app crée la branche `release/X.Y.Z` et ouvre la PR de release en
**draft, sans auto-merge**. La fusion elle-même reste soumise aux checks
et aux reviews normaux du dépôt ; elle n'utilise pas de bypass humain. Cette
authentification via GitHub App évite aussi le mode `approval-required`
associé aux PR créées avec le seul `GITHUB_TOKEN`.

La création et la suppression de tags sont protégées par des **tag rulesets**
séparés. La GitHub App `spectrochempy-releaser` doit également figurer dans
la liste de bypass de ces rulesets.

> **Important** : ne pas conserver simultanément une ancienne **Branch
> protection rule** (legacy) sur `master`. Les règles de dépôt sont
> cumulatives, et une legacy rule continuerait de bloquer l'application de
> release même si celle-ci contourne le branch ruleset.

### Vérification après modification des règles

Avant de lancer une release plugin :

- [ ] Confirmer que le ruleset **Protect master** est actif
- [ ] Confirmer que `spectrochempy-releaser` a le niveau **Always allow**
      dans la liste de bypass
- [ ] Confirmer que le tag ruleset de création permet à
      `spectrochempy-releaser` de créer des tags
- [ ] Confirmer que le tag ruleset de suppression permet à
      `spectrochempy-releaser` de supprimer des tags
- [ ] Confirmer qu'aucune legacy branch protection rule ne cible encore
      `master`
- [ ] Confirmer que la release est déclenchée depuis `master`

> La configuration ci-dessus a été validée par une release plugin complète
> réussie (bump sur `master`, création de tag, GitHub Release, publication
> PyPI).

Avant de lancer une release core :

- [ ] Confirmer que la GitHub App `spectrochempy-releaser` est installée sur
      le repo avec les permissions nécessaires pour créer/éditer une PR et
      la maintenir en draft sans auto-merge

### Comptes externes

- **Zenodo (finales core uniquement)** : l'intégration GitHub → Zenodo doit être activée sur le dépôt
  ([instructions Zenodo](https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content)).
  Une Release GitHub du **core** (tag `spectrochempy-vX.Y.Z`) déclenche automatiquement l'archivage DOI.
  Les releases plugins (tag `spectrochempy-XXX-vX.Y.Z`) ne doivent **pas** être archivées par Zenodo
  (voir [Zenodo and plugin releases](#zenodo-and-plugin-releases)).

## Vérifications préalables des services externes

Avant de lancer une release (core ou plugin), vérifier l'état des
services externes.

### Zenodo

**Avant une release du core :**

1. Aller sur la [page GitHub de Zenodo](https://zenodo.org/account/settings/github/)
2. Ouvrir l'onglet **GitHub** (premier onglet, par défaut)
3. Chercher `spectrochempy/spectrochempy` dans la liste des dépôts
4. Vérifier que le bouton à droite indique **On** (vert) — pas **Off** (grisé)
5. Si le dépôt est grisé (Off), cliquer sur le bouton pour le réactiver (On)
6. Si le dépôt est déjà On mais que l'intégration semble ne pas
   fonctionner (par exemple après une phase de releases plugins), on peut
   **toggle** (Off → On) pour forcer Zenodo à reconnaître le dépôt
7. Vérifier l'onglet **Errors** (deuxième onglet) : aucune erreur active
   (pas de croix rouge)
8. Vérifier que `CITATION.cff` et `zenodo.json` sont valides (les versions
   sont correctes)

**Avant une release de plugins :**

- Vérifier que l'intégration GitHub est **Off** (grisée) dans Zenodo
  (voir [Zenodo and plugin releases](#zenodo-and-plugin-releases))

### Anaconda.org

- L'organisation `spectrocat` contient le package attendu :
  ```bash
  anaconda show spectrocat/spectrochempy
  ```
  ```bash
  anaconda show spectrocat/spectrochempy-nmr
  anaconda show spectrocat/spectrochempy-iris
  anaconda show spectrocat/spectrochempy-tensor
  anaconda show spectrocat/spectrochempy-carroucell
  ```

- **Première release d'un plugin** : si le package n'existe pas encore sur
  Anaconda, vérifier que `ANACONDA_API_TOKEN` a les droits de création de
  nouveaux packages sur l'organisation `spectrocat`.

  → Si la création automatique échoue, créer le package manuellement avec le
  fichier `.conda` construit par CI, puis relancer la release :
  `anaconda upload -l main <fichier>.conda`.

  Le `ANACONDA_API_TOKEN` utilisé par le workflow doit avoir les droits
  de **création** de nouveaux packages sur l'organisation `spectrocat`.

---

## Conservation des versions Read the Docs

À la publication effective d'une release stable du core, l'événement GitHub
`release: published` déclenche `sync_rtd_versions.yml`. Le brouillon ne déclenche
pas cette étape : son tag n'existe pas encore. Si la publication est automatisée
dans GitHub Actions, utiliser un jeton GitHub App ou PAT pour propager cet
événement aux autres workflows, plutôt que le seul `GITHUB_TOKEN`. Cette étape
conserve les dix dernières releases, triées par version, et une seule URL
par release. Les URL déjà actives et construites sont privilégiées. Les alias
`latest` et `stable`, la version par défaut et la cible de `stable` sont protégés.
Les préversions, les versions de PR et les tags de plugins ne participent pas
à cette fenêtre. Une cible protégée hors fenêtre arrête la synchronisation.

Configurer le secret GitHub Actions **`SCPY_RTD_API_TOKEN`** sur
`spectrochempy/spectrochempy` avec un jeton de l'API Read the Docs autorisé à
modifier les versions du projet `spectrochempy`. Ce n'est pas le jeton GitHub
`SCPY_RTD_GITHUB_TOKEN` de l'ancien consommateur d'artefacts. Un jeton personnel
RTD possède les permissions de son utilisateur : sa création et son stockage
dans GitHub demandent une configuration explicite du mainteneur.

Le script demande la resynchronisation des références RTD, active et rend
visibles les versions retenues, puis vérifie cette activation avant de rendre
les anciennes versions et doublons inactifs. Une désactivation retire leur
HTML publié ; les sources, les tags et les noms d'URL sont conservés. Une
réactivation ultérieure déclenche une reconstruction. Le script ne patiente
pas jusqu'à la fin des compilations RTD.

Pour vérifier ou reprendre la synchronisation sans relancer une release :

```bash
gh workflow run sync_rtd_versions.yml -R spectrochempy/spectrochempy -f apply=false
```

Examiner le plan JSON, puis appliquer la politique avec `-f apply=true`.
Le lancement manuel utilise la simulation par défaut. Une absence de jeton,
un inventaire incomplet ou un échec d'activation arrête le job sans commencer
la désactivation des anciennes versions. Une relance reprend les changements
restants sans reconstruire les versions déjà actives et visibles.

La production documentaire reste en mode natif sur RTD : préexécution des
notebooks, puis rendu HTML. Le workflow d'artefacts documentaires est désactivé
dans GitHub et n'a plus de déclencheur automatique dans ses sources.

## Validation des artefacts de release (workflow de validation)

Un workflow dédié **valide les artefacts localement construits** sans rien
publier et sans utiliser de secret :

`.github/workflows/validate_release_artifacts.yml` + le script partagé
`.github/workflows/scripts/validate_release_artifacts.py`.

### Rôle

- Vérifier que les artefacts **que nous publierions** sont cohérents et
  installables (metadata, contenu des archives, smoke test).
- Ce premier jalon est uniquement le **validateur** de la future
  architecture **« build once → validate → publish »**. Les artefacts construits
  ne sont pas encore conservés entre les jobs ; leur téléversement comme
  artefacts GitHub Actions viendra dans une PR ultérieure.
- Aucune étape du workflow ne publie ni ne téléverse d'artefact, et aucun
  secret n'est requis (permissions réduites à `contents: read`).

### Déclencheurs

| Déclencheur | Comportement |
| --- | --- |
| `pull_request` / `push` | Valide avant publication des artefacts Python du **core** reconstruits pour cette exécution (wheel + sdist) |
| `workflow_dispatch` | Valide le core en Python ; option `validate_conda` pour le package Conda ; option `include_plugins` pour les plugins officiels |
| `release: published` | Effectue un contrôle post-déclenchement des artefacts reconstruits du core (+ Conda si tag core, plugins officiels si plugins) |

Les exécutions sur une pull request ou sur `master` précèdent une publication,
mais elles reconstruisent leurs propres artefacts. L'événement
`release: published` démarre ce workflow et le workflow de publication
indépendamment : ce contrôle intervient donc après le déclenchement et ne peut
pas empêcher l'autre workflow de publier. Ce premier jalon ne sécurise pas
encore la publication elle-même ; ce sera le rôle de l'architecture ultérieure
qui conservera puis transmettra les mêmes artefacts entre construction,
validation et publication.

### Utilisation

Le script s'utilise aussi bien localement qu'en CI :

```bash
# Artefacts Python (wheel + sdist)
python .github/workflows/scripts/validate_release_artifacts.py \
  python --package spectrochempy --version 0.12.8 --dist dist/

# Package Conda (.conda ou .tar.bz2)
python .github/workflows/scripts/validate_release_artifacts.py \
  conda --package spectrochempy-nmr --version 0.1.11 \
  --artifact output/spectrochempy-nmr-0.1.11-0_0.conda

# Les deux
python .github/workflows/scripts/validate_release_artifacts.py \
  all --package spectrochempy --version 0.12.8 \
  --dist dist/ --artifact output/spectrochempy-0.12.8-0_0.conda
```

La commande `all` exige au moins une des options `--dist` ou `--artifact`.

Options utiles :

- `--no-deps` : installe le wheel dans un venv partageant les packages de
  l'environnement de base (`--system-site-packages`) pour un smoke test
  hors-ligne rapide. Sans cette option, un venv isolé résout les dépendances
  depuis PyPI.
- `--json` / `--markdown` : sorties structurées (le Markdown est destiné à
  `$GITHUB_STEP_SUMMARY`), ou `--json-output FILE` / `--markdown-output FILE`
  pour écrire dans un fichier.
- `--module` : module à importer pour le smoke test (défaut : dérivé du nom
  du package, ex. `spectrochempy-nmr` → `spectrochempy_nmr`).

La lecture des archives internes d'un paquet `.conda` v2 nécessite Python
3.14 ou le paquet Python `zstandard`. Le workflow installe explicitement ce
dernier dans son environnement de validation Conda.

Le code de sortie est `0` si toutes les vérifications passent, `1` sinon
(failures). Les warnings ne font pas échouer la validation.

### Ce que le validateur vérifie

1. **Découverte** : wheel + sdist présents dans `dist/`, noms et versions
   conformes (avertissement en cas d'artefacts multiples ou de version
   inattendue).
2. **Métadonnées** : `METADATA` / `PKG-INFO` / `info/index.json` lisibles,
   cohérence nom/version entre wheel et sdist, `Requires-Dist` déclarés.
3. **Contenu des archives** : pas de path traversal (`../`), pas de chemins
   absolus, pas de fichiers sensibles (`.env`, clés, `.netrc`), pas de
   symlinks dans le wheel.
4. **Signature wheel** : `twine check --strict` ; `twine` est obligatoire pour
   une validation Python complète et son absence fait échouer le validateur.
5. **Installation + smoke test** : venv isolé, `pip install`, import du
   module et comparaison de la version de distribution installée, lue avec
   `importlib.metadata.version()`, à la version attendue.
6. **Rebuild depuis le sdist** : reconstruit un wheel depuis le sdist et
   compare les métadonnées (cohérence reproductible du build).
7. **Conda** : extension, nom/version et `info/index.json`, y compris dans les
   archives internes `info-*.tar.zst` et `pkg-*.tar.zst` du format `.conda`,
   puis installation de l'artefact local exact, import et comparaison de la
   version de distribution installée à la version attendue. La résolution des
   dépendances peut consulter `conda-forge` et `spectrocat`.

### Règles de sécurité

- Aucun `shell=True` : tous les `subprocess` passent par des listes
  d'arguments.
- Aucun répertoire `env`/`$HOME` utilisé comme `workdir`.
- Les chemins extraits des archives sont validés avant toute manipulation.
- Les fichiers temporaires (venv, rebuild, canal conda local) sont créés via
  `tempfile.mkdtemp` et nettoyés.
- Aucune commande de publication et aucune utilisation de secrets. Selon les
  options, `pip` peut consulter PyPI et l'installation Conda peut consulter
  `conda-forge` et `spectrocat`/Anaconda.org pour résoudre les dépendances.

### Tests

Les tests unitaires du script se trouvent dans
`tests/test_core/test_scripts/test_validate_release_artifacts.py` (découverte,
métadonnées, contenu, CLI, rapport JSON/Markdown, sécurité). Ils suivent le
même motif que `test_conda_publish.py` (chargement du script via
`importlib.util`).

---

## Release du core

> **Note Zenodo** : avant une release finale du core, vérifier que l'intégration
> GitHub est active dans Zenodo. Si elle a été désactivée pour une phase
> de release plugin, la réactiver (voir
> [Zenodo and plugin releases](#zenodo-and-plugin-releases)).

Le workflow de préparation exécute deux contrôles de compatibilité distincts :

- `check_plugin_core_compatibility.py` vérifie les contraintes des plugins
  officiels dont les sources restent dans `plugins/`.
- Un job séparé, en lecture seule, construit le wheel core avec la version
  demandée, résout normalement la distribution NMR publiée
  sur PyPI, exécute `pip check` et les tests core-side de consommation. Ce job
  précède la création de la branche de release ; un échec bloque la préparation.

Le paramètre `bypass_plugin_check` ne contourne que le contrôle des plugins
monorepo ; il ne désactive pas la validation des distributions autonomes.

### 1. Vérifier l'état de `master`

```bash
git fetch upstream
git switch master
git merge --ff-only upstream/master
git status
```

La branche doit être propre et à jour. Les checks CI doivent tous passer.

### 2. Lancer le workflow

Depuis l'interface GitHub :

1. Aller dans **Actions** → **Prepare a new release**
2. Cliquer **Run workflow**
3. Renseigner les paramètres :

```
versionString = X.Y.Z                          # stable finale (ex: 1.0.0)
versionString = X.Y.ZrcN                       # release candidate (ex: 1.0.0rc1)
confirm_zenodo_enabled = true                  # finale seulement, après vérification Zenodo
```

> **Format de version accepté** : `X.Y.Z` (stable) ou `X.Y.ZrcN`
> (release candidate, ex. `1.0.0rc1`). Le tag git canonique correspondant
> est `spectrochempy-vX.Y.Z` ou `spectrochempy-vX.Y.ZrcN`. Le workflow
> `prepare_new_release.yml` valide le format avant tout traitement et
> dérive automatiquement le tag, le flag « prerelease » GitHub, le fichier
> de release notes (`vX.Y.ZrcN.rst`), la version de développement suivante
> et le classifieur PyPI via le script partagé
> `.github/workflows/scripts/release_version.py`.

> **Important** : avant de préparer une finale, vérifier que l'intégration
> GitHub → Zenodo est **On** (voir [Zenodo](#zenodo) ci-dessus).
> La case `confirm_zenodo_enabled` doit être cochée pour que le workflow
> démarre pour une finale — cela garantit que Zenodo est prêt à archiver la
> future release. Une RC ne requiert pas cette confirmation : seules les
> versions finales doivent être déposées sur Zenodo.

### 3. Déroulement automatisé

Le workflow :

- Crée une branche `release/X.Y.Z`
- Met à jour les fichiers suivants :
  - `docs/sources/whatsnew/latest.rst`
  - `CITATION.cff`
  - `zenodo.json`
- Ouvre une **Pull Request en draft** vers `master` avec le token de la GitHub App
- Désactive l'auto-merge et remet en draft une PR existante avant de mettre à
  jour sa branche ; une fusion exige une décision explicite du mainteneur

Chaque release candidate contient les notes cumulées depuis le début du cycle,
avec les changements ajoutés depuis la candidate précédente. La liste des
changelogs affiche uniquement la candidate courante : RC2 remplace RC1 dans
cette liste, sans modifier le fichier historique ni le tag RC1. Lors de la
préparation de la version stable `X.Y.Z`, le générateur reprend la dernière
consolidation et les éventuels ajouts, sans dupliquer les entrées des RC
précédentes. La liste stable ou de développement ne montre pas les RC.

### 4. Vérifier la PR de release

Dans la Pull Request :

- Vérifier les fichiers modifiés (release notes, CITATION.cff, zenodo.json)
- Le titre doit être : `REL: Release version X.Y.Z`
- Vérifier que les versions sont correctes
- Si des dépendances ont changé, vérifier `pyproject.toml` et
  `environments/environment_build.yml` également
- Vérifier que la PR reste en **draft**, sans auto-merge, jusqu'à la résolution
  des retours de revue et la décision de release
- Les workflows de construction et de validation utilisent la version exacte
  d'une branche `release/X.Y.Z` ou `release/X.Y.ZrcN`. Le validateur peut aussi
  recevoir `versionString` lors d'un déclenchement manuel

### 5. Autoriser la fusion après revue

- Ne pas merger manuellement la PR par bypass si les checks ne sont pas verts
- Une revue indépendante doit approuver le head exact et tous les checks requis
  doivent réussir ; toute modification du head exige une nouvelle revue
- Le mainteneur peut alors sortir la PR du draft et autoriser explicitement sa
  fusion, sans contourner les règles du dépôt
- Cette fusion déclenche automatiquement le workflow
  **Publish a draft new release**

### 6. Draft Release GitHub

Le workflow `publish_draft_new_release.yml` crée une **Draft Release** avec :

- Tag : `spectrochempy-vX.Y.Z`
- Titre : `SpectroChemPy vX.Y.Z`
- Corps : lien permanent vers le fichier de notes relu dans le commit exact
  de la release ; la page GitHub n'est donc jamais créée sans description

La création d'un brouillon ne déplace **aucune branche documentaire**. Seul
`sync_rtd_versions.yml`, déclenché par `release.published`, peut les modifier :

- une RC publiée avance `prerelease` sans déplacer `stable` ; une ancienne RC
  rejouée ne fait jamais reculer cette branche ;
- une finale publiée crée l'archive numérique `X.Y.Z` une seule fois et avance
  `stable` ; une archive existante à un autre commit est refusée ;
- les mises à jour utilisent un push atomique avec leases explicites et
  vérification d'ascendance. Une concurrence fait échouer le push complet ;
- les versions sont lues dans les métadonnées du commit tagué et comparées selon
  PEP 440, jamais déduites du plus grand tag du dépôt ;
- les builds RTD sont déclenchés explicitement par API, sans dépendre d'un
  webhook de push généré par `GITHUB_TOKEN`.

Le workflow compare l'événement et la release encore publique sur GitHub.
Le flag `prerelease` doit correspondre au tag canonique ; draft, tag invalide,
release remplacée ou reclassifiée sont refusés avant publication.

Aller sur la
[page des releases](https://github.com/spectrochempy/spectrochempy/releases)
pour vérifier la Draft.

### Récupérer un brouillon absent après fusion

Si le workflow échoue avant de créer le brouillon, corriger le workflow pour
les prochaines releases. Un **Re-run** conserve le commit et la définition du
workflow de l'exécution initiale : il ne récupère pas une correction fusionnée
plus tard. La fusion d'une PR de correction ordinaire ne déclenche pas non
plus le job réservé aux branches `release/`.

Pour récupérer RC1, vérifier d'abord dans les Releases du dépôt qu'aucun
brouillon ni release `spectrochempy-v1.0.0rc1` n'existe déjà. Si un tag
existe, vérifier qu'il pointe vers le commit RC1 ci-dessous ; arrêter en cas
de divergence. Créer ensuite uniquement le brouillon sur ce commit exact :

```bash
gh release create spectrochempy-v1.0.0rc1 \
  --repo spectrochempy/spectrochempy \
  --target 801979cbd643300409e048eeb1ab02a44bcb266c \
  --title "SpectroChemPy v1.0.0rc1" \
  --draft --prerelease
```

Cette commande est une action manuelle de récupération, pas une étape de
validation de la PR. Vérifier le brouillon et compléter ses notes avant
l'étape de publication ci-dessous. Ne pas créer une nouvelle branche de
release pour cette récupération : son commit de fusion changerait la cible
RC1. Pour une autre version, adapter explicitement version, commit et statut
de préversion.

Une récupération manuelle d'un brouillon ne déplace aucune branche. Après sa
publication effective, relancer si nécessaire le workflow de synchronisation
sur le même événement publié : ses contrôles d'immuabilité, d'ascendance et de
leases restent obligatoires. Ne pas avancer `stable` depuis un brouillon.

### 7. Publier la Release GitHub

- Éditer la Draft Release si nécessaire (ajouter des notes)
- Cliquer **Publish release**
- La publication déclenche automatiquement le workflow
  **Build and publish packages** qui publie sur :

  - **PyPI** : version exacte du tag, RC comprise, après validation des artefacts
  - **Anaconda.org** : label `prerelease` pour les RC, `main` pour les finales ;
    contrôle du nom, de la version embarquée, de SHA-256 et des labels, sans
    `--force`. Un artefact identique déjà publié est conservé ; une différence
    fait échouer la relance au lieu d'écraser la version
  - **Zenodo** : finales seulement, via l'intégration GitHub

### Modèle actuel de documentation versionnée

Read the Docs est le canal de validation et de publication de la documentation.
La configuration `.readthedocs.yaml` construit la documentation avec Python 3.13,
`pandoc`, l'installation editable `.[docs]`, les plugins locaux et
`python docs/make.py html --warning-is-error -j auto`.

Il n'existe plus de workflow GitHub Actions de publication documentaire ni de
déploiement `gh-pages`. Les tags Git du core conservent le format canonique
`spectrochempy-vX.Y.Z`. Les tags plugins (`spectrochempy-<plugin>-vX.Y.Z`)
ne doivent pas créer de version documentaire stable séparée.

Les versions documentaires de Read the Docs proviennent des **branches** et des
**tags** du dépôt :

| Version RTD | Source | Mise à jour |
|---|---|---|
| `latest` | branche `master` | à chaque push sur `master` |
| `stable` | **branche** `stable` | avancée après publication d'une finale (cf. §6) |
| `prerelease` | **branche** `prerelease` | avancée après publication d'une RC ; jamais utilisée par défaut |
| `X.Y.Z` | **branche** d'archive `X.Y.Z` | créée une fois au commit de release, jamais déplacée |
| `spectrochempy-vX.Y.Z` | tag du core | archives historiques, jamais réécrites |

Deux points importants :

- Une branche `stable` réelle **prime sur l'alias automatique** `stable` de
  Read the Docs : RTD ne déplace donc jamais `stable` de lui-même, quel que
  soit le format des tags. C'est le workflow de release qui l'avance.
- Les tags du core (`spectrochempy-vX.Y.Z`) ne sont pas reconnus comme versions
  sémantiques par RTD. L'archive consultable d'une version est la **branche**
  `X.Y.Z`, pas un tag. Ne pas créer de tag alias `X.Y.Z`.

### Release candidate (RC) du core

Pour publier une **release candidate** (ex. `1.0.0rc1`, avant la finale
`1.0.0`) :

1. Lancer **Prepare a new release** avec `versionString = X.Y.ZrcN`
   (validé par `release_version.py`, cf. format ci-dessus).
2. Le workflow de publication crée une **Draft Release** marquée
   **prerelease** (flag automatique dérivé de la version) :
   - Tag : `spectrochempy-vX.Y.ZrcN`
   - Titre : `SpectroChemPy vX.Y.ZrcN`
3. Publier la Draft comme d'habitude — la publication déclenche PyPI. PyPI
   reçoit une version `X.Y.ZrcN` (PEP 440, plus récente que les dev
   mais plus vieille que la finale). Conda reçoit la RC sur
   `spectrocat/label/prerelease` uniquement ; `main` reste réservé aux finales.
4. Zenodo **ignore automatiquement les prereleases GitHub** : aucune
   archive DOI n'est produite pour l'RC (comportement de l'intégration
   Zenodo). Ce n'est pas une erreur.
5. Le workflow publié avance la branche `prerelease` et demande explicitement
   son build RTD natif via API. La page affiche le numéro RC et un avertissement.
   La branche et le sélecteur `stable` restent inchangés. Après une finale, la
   version RTD `prerelease` du même cycle est masquée dans le sélecteur sans
   suppression de ses liens ; une candidate d'un cycle ultérieur reste visible.
6. Pour la finale `1.0.0`, relancer simplement le workflow avec
   `versionString = 1.0.0`. La release finale est une release stable,
   qui obtient le tag `spectrochempy-v1.0.0` et son archive Zenodo.
7. Après la publication de la finale, le classifieur PyPI passe à
   `5 - Production/Stable` (dérivé par `release_version.py`) — les RC et
   les versions 0.x restent en `4 - Beta`.

L'index des changelogs n'affiche les RC que dans une vue RC, pour le cycle
correspondant et jusqu'à la candidate demandée. Dès qu'une finale existe pour
ce cycle, elle remplace ses candidates dans la liste. Les vues stables et de
développement ne listent aucune RC, y compris les anciens cycles. Les fichiers
de notes RC restent archivés : le générateur les utilise pour construire le
changelog final cumulatif et les anciens liens restent accessibles.

Avant la première utilisation, vérifier sur le dashboard RTD que `latest`
pointe sur `master`, que `stable` pointe sur la branche protégée `stable` et
que le défaut n'est pas `prerelease`. Le workflow vérifie ces mappings sans
les modifier et exige le secret `SCPY_RTD_API_TOKEN`. Le canal `prerelease` et
les archives numériques doivent être des versions de type branche.
L'activation et les builds utilisent l'[API RTD v3](https://docs.readthedocs.com/platform/stable/api/v3.html).
La création de branches avec `GITHUB_TOKEN` ne suffit donc pas à elle seule.

Sur les vues de release, RTD vérifie que le checkout correspond au commit de
la branche protégée et installe le Core éditable avec sa version exacte. Une
contrainte épingle ce Core lors de l'installation du NMR publié ; son identité
et `pip check` sont contrôlés après les plugins. L'installation ne peut pas
remplacer silencieusement le Core par une autre version.

Installation volontaire d'une RC publiée :

```bash
python -m pip install "spectrochempy==1.5.0rc1"
conda install -c spectrocat/label/prerelease -c spectrocat -c conda-forge spectrochempy=1.5.0rc1
```

Les tests locaux avec services simulés ne prouvent pas la configuration du
dashboard, les permissions ou un build hébergé réussi. Avant publication,
vérifier `/prerelease/`, le numéro installé, le bandeau, les exemples et les
plugins sur le candidat exact ; la finale doit être requalifiée séparément.

`latest.rst` ne doit pas être modifié manuellement : il est régénéré depuis
`docs/sources/whatsnew/changelog.rst` par le hook pre-commit.

---

## Vérifications post-release

Après publication, vérifier que tout est accessible :

```bash
# PyPI
pip index versions spectrochempy
pip install spectrochempy==X.Y.Z

# Anaconda
anaconda show spectrocat/spectrochempy

# Version installée
python -c "import spectrochempy; print(spectrochempy.__version__)"
```

Vérifier également que le DOI Zenodo a été mis à jour sur la
[page Zenodo](https://zenodo.org/communities/spectrochempy).

Vérifier enfin la documentation sur Read the Docs :

- le build Read the Docs de la branche `stable` a réussi ;
- `stable` sert bien la version qui vient d'être publiée, et non la
  précédente ;
- la branche d'archive `X.Y.Z` est visible dans le sélecteur de versions ; si
  elle reste *Inactive*, l'activer dans l'interface RTD (la découverte d'une
  branche ne l'active pas automatiquement) ;
- `latest` suit toujours `master` ;
- les versions antérieures ne sont accessibles que si leur version RTD a été
  **activée** : la découverte d'une branche ou d'un tag ne les active pas, et
  elles renvoient 404 tant qu'elles restent *Inactive*.

Ces vérifications sont des opérations d'interface Read the Docs et ne
demandent aucune modification de tag. Ne pas créer de tag alias `X.Y.Z` :
l'archive consultable d'une version est une **branche** (cf. « Modèle actuel
de documentation versionnée »).

---

## plugin_version_status.py — le moteur de décision central

Le script `.github/workflows/scripts/plugin_version_status.py` est le
composant central qui détermine l'état de publication des plugins.

### Rôle

- Trouve le dernier tag de release d'un plugin (`spectrochempy-XXX-v*`)
- Détecte les changements depuis ce tag dans les fichiers distribués
  (`src/`, `pyproject.toml`, `recipe.yaml`, `meta.yaml`, `README.md`,
  `LICENSE`, `MANIFEST.in`)
- Compte le nombre de commits pertinents depuis le dernier tag
- Calcule une version de développement (`next_patch.devN`) selon PEP 440
- Détermine si le plugin doit être publié (`has_changes`)

### Script unique, trois workflows

Un seul script est utilisé par trois workflows, ce qui garantit que la
logique de détection des changements reste cohérente :

| Workflow | Usage du script |
|----------|----------------|
| `plugin_release_status.yml` | `--all-official --summary` — Affiche un tableau read-only dans le résumé du workflow |
| `release_plugin.yml` | `--all-official --summary` — Affiche le même tableau comme confirmation avant release |
| `publish_plugins.yml` | `--plugin <name> --apply-dev-version --github-output --json` — Injecte la version de développement et expose les métadonnées |
| `test_plugin_recovery.yml` | `resolve-recipe` + `validate-release` — Test CI vertical du fallback master-fallback (PerkinElmer 0.1.4), aucune publication |

### Pourquoi pas de logique dupliquée dans les workflows

Les workflows YAML n'ont pas besoin de recalculer les versions ou de
détecter les changements : ils déléguent tout au script Python. Cela évite
les divergences entre la logique de statut (read-only) et la logique de
build/publication.

### Première release d'un plugin

Quand un plugin n'a encore aucun tag de release :

- `plugin_version_status.py` retourne `latest_tag: ""` et
  `has_changes: true` (car tous les fichiers du plugin sont considérés
  comme nouveaux)
- La version de base est lue depuis `pyproject.toml`
- La version de développement est calculée comme `X.Y.Z.dev<N>` (où
  `X.Y.Z` est la version du fichier et `<N>` le nombre de commits
  depuis le début)
- Le tableau de statut affiche :no_entry: `no previous plugin tag`

### Tests dédiés

Le script a des tests unitaires dans
`tests/test_core/test_scripts/test_plugin_version_status.py` qui
couvrent :

- `test_parse_plugin_tag` — parsing des tags plugins spécifiques
- `test_next_patch_dev_version_is_newer_than_latest_stable` — calcul de
  `next_patch.devN`
- `test_release_relevant_paths_excludes_tests_and_docs` — filtrage des
  chemins pertinents
- `test_apply_dev_version_updates_plugin_metadata` — application de la
  version de développement

---

## Décider si un plugin nécessite une release

Avant de publier un plugin, comparer les changements depuis son dernier
tag publié.

### Workflow automatique (recommandé)

Le workflow **Check plugin release status** (`plugin_release_status.yml`)
s'exécute automatiquement à chaque push sur `master` et peut aussi être
déclenché manuellement depuis Actions → **Check plugin release status** →
**Run workflow**.

Il utilise `plugin_version_status.py --all-official --summary` pour
produire un tableau de synthèse dans le *workflow summary* (onglet
Summary du run) listant les plugins officiels avec :

- Statut (unchanged / modified / no previous tag)
- Dernier tag publié
- Nombre de commits ayant touché les fichiers distribués modifiés du plugin
- Nombre de fichiers distribués modifiés
- Version de développement calculée pour les builds non-release

Ce tableau permet de décider en un coup d'œil si un plugin mérite une
nouvelle release.

> **Attention** : le workflow ne vérifie pas la *nature* des changements
> (un changement de métadonnées distribuées comme `pyproject.toml` ou
> `recipe.yaml` peut suffire à marquer le plugin comme modifié). Utiliser la
> commande `git log` ci-dessous pour inspecter le détail si nécessaire.

### Trouver le dernier tag

```bash
git tag --list 'spectrochempy-XXX-v*' --sort=-v:refname
git log --oneline spectrochempy-XXX-v0.1.1..HEAD -- plugins/spectrochempy-XXX
```

### Vérifier la dernière version publiée

```bash
pip index versions spectrochempy-XXX
anaconda show spectrocat/spectrochempy-XXX
```

### Qu'est-ce qui justifie une nouvelle release ?

Un plugin mérite une nouvelle release si **des fichiers distribués** ont
changé depuis le dernier tag :

- `src/` (code livré aux utilisateurs)
- `pyproject.toml` (métadonnées, dépendances, entry points)
- `recipe.yaml` (recette conda)
- Fichiers inclus dans le package via `include` / `MANIFEST.in`
- Dépendances ajoutées, supprimées ou modifiées
- Compatibilité avec la nouvelle version du core
- Bug runtime corrigé

### Qu'est-ce qui ne justifie PAS une release ?

Un changement limité à l'un des éléments suivants ne nécessite
généralement pas de publication :

- Tests uniquement
- Documentation interne au dépôt
- CI / workflows GitHub
- Refactoring sans impact utilisateur

### Numérotation des versions

- **Ne jamais réutiliser** une version déjà publiée sur PyPI ou conda.
- Si `0.1.1` existe déjà et que le plugin a changé, publier `0.1.2`.
- Les builds de développement calculent automatiquement `next_patch.devN`
  depuis le dernier tag plugin et le nombre de commits ayant touché les
  fichiers distribués qui diffèrent encore du tag. Exemple : après
  `spectrochempy-XXX-v0.1.3`, avec 12 commits pertinents, la version de build
  est `0.1.4.dev12`.
- `next_patch.devN` est volontaire : selon PEP 440, `0.1.3.dev12` serait plus
  ancien que `0.1.3`, alors que `0.1.4.dev12` est bien plus récent que la
  dernière stable.
- Avant de choisir une version, vérifier :
  - [PyPI](https://pypi.org/project/spectrochempy-XXX/#history)
  - Anaconda : `anaconda show spectrocat/spectrochempy-XXX`
  - Tags GitHub : `git tag --list 'spectrochempy-XXX-v*'`

---

## Release des plugins

> **Important Zenodo** : avant de publier des plugins, désactiver
> l'intégration GitHub dans Zenodo (voir
> [Zenodo and plugin releases](#zenodo-and-plugin-releases)).
> La réactiver uniquement pour la prochaine release du core.

### Workflow

Si nécessaire, lancer d'abord **Actions** → **Check plugin release status**
pour vérifier quels plugins ont changé depuis leur dernier tag publié.

Ensuite, depuis **Actions** → **Release an official plugin**, exécuter le
workflow depuis la branche `master` avec les paramètres :

```
plugin_name: spectrochempy-XXX
version: X.Y.Z
confirm_zenodo_disabled: true   # ← doit être coché
```

> Le workflow refuse de démarrer si `confirm_zenodo_disabled` n'est pas coché.
> Cela garantit que l'intégration Zenodo a été désactivée avant la publication.

> **Note** : avant les étapes de bump, le workflow affiche un tableau
> dans le *step summary* listant tous les plugins officiels et leur
> statut (modifié depuis le dernier tag, inchangé, ou sans tag
> préexistant). Ce tableau est purement informatif : il aide le
> mainteneur à identifier quels autres plugins pourraient nécessiter
> une release, sans bloquer ni modifier la publication en cours.

### Déroulement

1. Le workflow **Release an official plugin** (`release_plugin.yml`) :
   - Vérifie que le workflow est déclenché depuis `master`
   - Vérifie que le plugin est dans la liste officielle
   - Bump la version dans `pyproject.toml`, `recipe.yaml` et `__init__.py`
   - Si la version était déjà à jour (cas de la **première release** d'un
     plugin, où la version a déjà été commitée sur `master`), le workflow
     détecte qu'aucun changement n'est nécessaire et **saute les étapes
     de commit et de push** — le tag et la Release sont créés depuis le
     HEAD existant
   - Pousse le commit sur `master` (via la GitHub App) uniquement si un
     bump de version a eu lieu
   - Crée le tag `spectrochempy-XXX-vX.Y.Z`
   - Crée une Release GitHub
   - **Désactive le flag "Latest"** de la Release plugin, afin que la
     page d'accueil du dépôt continue d'afficher la dernière release du
     **core** comme "Latest" (cf. [GitHub "Latest" release handling](#github-latest-release-handling))
2. La Release GitHub déclenche automatiquement :
   - `publish_plugins.yml` → publication **PyPI**
   - `build_package.yml` → publication **Anaconda.org** (label `main`)

### Cas particulier : première release d'un plugin

Lors de la première release d'un plugin :

- La version du plugin est généralement déjà présente dans
  `pyproject.toml`, `recipe.yaml` et `__init__.py` depuis le commit
  d'ajout du plugin
- Le workflow détecte que toutes les sources de version sont déjà à jour
  et **saute l'étape de commit** (`git diff --cached --quiet`)
- Les étapes de rebase et de push sont également sautées
- Le tag et la Release GitHub sont créés normalement

Ce comportement est intentionnel : il évite de créer un commit vide de
bump de version quand la version cible est déjà en place.

### GitHub "Latest" release handling

Parce que le core et les plugins partagent le même dépôt GitHub, une
release plugin peut être automatiquement marquée comme **Latest** par
GitHub, prenant la place de la dernière release du core sur la page
d'accueil du dépôt.

Le workflow `release_plugin.yml` désactive automatiquement le flag
"Latest" après chaque création de release plugin (via
`gh release edit <tag> --latest=false`).

La release du core reste donc toujours celle affichée comme **Latest**
dans l'interface GitHub. Ce comportement est automatique et ne nécessite
aucune intervention manuelle.

### Vérification

```bash
pip install spectrochempy-XXX==X.Y.Z
anaconda show spectrocat/spectrochempy-XXX
```

### Publication Conda des plugins : garanties et récupération

#### Comment la publication Conda fonctionne-t-elle pour les plugins ?

Lorsqu'une release de plugin est publiée (tag `spectrochempy-XXX-vX.Y.Z`),
le workflow `build_package.yml` détecte automatiquement le tag plugin et
publie le paquet Conda sur le label `main` d'Anaconda.org (`spectrocat`).

Le mécanisme de découverte utilise le marqueur `[tool.spectrochempy]
official-plugin = true` dans `pyproject.toml` pour identifier les plugins
officiels.  Ce même marqueur est utilisé par `publish_plugins.yml` (PyPI)
et `plugin_release_status.py` (tableau de statut).

Avant la construction, le job de release exécute désormais
`conda_publish.py validate-release` **sur le checkout exact du tag** :
les versions de `pyproject.toml`, de `__init__.py` (lorsqu'il déclare une
version) et de la recette conda (`recipe.yaml` / `meta.yaml`) doivent
toutes correspondre à la version du tag, sinon la publication est
bloquée (`exit 1`) ou l'évaluation échoue (`exit 2`).

L'upload utilise `conda_publish.py upload-conda` qui refuse de remplacer
une version déjà publiée sur le label `main` **sauf** dérogation explicite
(`--allow-override`), vérifie le nom/version exact de l'artifact
(`<plugin>-<version>-…`), n'appelle `anaconda upload --force` que dans ce
cas de dérogation, et confirme l'apparition du label via l'API `/files`
après l'upload.

#### Vérification post-release

Après chaque release de plugin, vérifier la présence sur les trois
registraires :

```bash
# GitHub
gh release view spectrochempy-XXX-vX.Y.Z --repo spectrochempy/spectrochempy

# PyPI
pip install spectrochempy-XXX==X.Y.Z

# Conda
anaconda show spectrocat/spectrochempy-XXX
```

Ou utiliser le workflow automatisé **Verify plugin release consistency**
(`verify_plugin_release_consistency.yml`) qui produit un tableau comparatif
GitHub / PyPI / Conda pour les versions récentes stables des plugins
officiels (`conda_publish.py check-all`, basé sur `git tag`).  Par défaut,
la fenêtre est limitée aux **3 dernières versions stables par plugin**,
sélectionnées par **ordre semver** (0.1.10 > 0.1.9, jamais lexicographique) :
les tags core, dev et prerelease (`rc`, `devN`) sont exclus.  Un plugin
ayant moins de 3 tags stables voit toutes ses versions vérifiées.
`check-all --full-history` rétablit l'analyse de **tous** les tags
historiques (utile pour un audit complet, mais prioritaire sur un état de
réparation exhaustif).  Le résumé du workflow rapporte la fenêtre contrôlée
et le nombre de versions hors périmètre.

Il est déclenché manuellement et sur un planning hebdomadaire (lundi
03:00 UTC).  Avec la fenêtre récente-only, les manques historiques hors
fenêtre ne rendent plus la branche rouge : seules les incohérences **dans
la fenêtre** (versions récentes) font échouer le job.  Une ancienne version
manquante encore visible dans la fenêtre n'est en revanche **pas** un
bloqueur de release rc1 : seuls comptent pour la publication les manques
sur les versions qui accompagneront la release (voir la procédure release).

#### En cas d'échec de publication Conda

Si la publication PyPI a réussi mais que la publication Conda a échoué
(le paquet n'est pas sur `spectrocat/main`) :

1. **Ne pas créer une nouvelle version** pour masquer l'échec de
   publication.  La version existante sur PyPI et GitHub est correcte ;
   seul le paquet Conda est manquant.

2. **Ne pas recréer ou déplacer un tag existant.**

3. **Ne pas republier sur PyPI.**

4. Utiliser temporairement les paquets PyPI :
   ```bash
   pip install spectrochempy-XXX==X.Y.Z
   ```

5. Pour publier rétroactivement le paquet Conda manquant, utiliser le
   workflow **Repair plugin Conda publication**
   (`repair_conda_plugin_release.yml`) :

   - **Entrer uniquement le plugin et la version `X.Y.Z`** (jamais le tag
     complet) : le tag canonique `spectrochempy-XXX-vX.Y.Z` est *dérivé*
     puis **vérifié** contre les tags réels du dépôt avant tout checkout.
     Lors de la construction, le checkout est effectué sur
     `refs/tags/<tag>` explicite, jamais sur une entrée utilisateur.
   - Toutes les valeurs d'opérateur (plugin, version, flags) sont
     injectées dans les scripts shell **uniquement via `env:`**, jamais
     par interpolation GitHub `${{ inputs.* }}` directe dans les blocs
     `run:`.  Cette garantie structurelle empêche toute injection shell
     depuis le texte saisi par l'opérateur.
   - Le plugin est sélectionné dans une **liste fermée** des plugins encore maintenus dans le monorepo
     (carroucell, iris, perkinelmer, tensor).
   - Sélectionner le mode dry-run par défaut pour valider la construction
   - Vérifier l'artifact produit
   - Relancer avec `dry_run=false` et `confirm_upload=true` pour publier
   - **La recette utilisée est résolue** (`recipe_origin=tag` ou
     `recipe_origin=master-fallback`) et reportée dans le résumé; le
     workflow valide la release depuis le **checkout exact du tag**
     (outillage stocké depuis `master` avant le détachement du tag) et
     refuse de remplacer une version déjà publiée sur `main` sauf à
     cocher explicitement `allow_override=true` (dérogation documentée,
     ignorée en dry-run)
   - Le workflow utilise un environnement GitHub dédié (`conda-publish`)
     avec approbation obligatoire

6. Vérifier la publication avec `anaconda show spectrocat/spectrochempy-XXX`.

#### Récupération des tags sans recette (PerkinElmer)

`spectrochempy-perkinelmer` n'a historiquement **jamais eu** de recette
conda dans ses tags (0.1.1 → 0.1.4), donc `unpack_recipe` n'y trouve ni
`recipe.yaml` ni `meta.yaml`.  Pour ces tags, le workflow bascule sur la
recette **canonique de `master`** (`recipe_origin=master-fallback`) :

1. La recette `plugins/<plugin>/recipe.yaml` de `master` est utilisée
   comme recette de récupération.
2. La version du tag y est **injectée de façon déterministe**
   (`inject_recipe_version`, champ `context.version`) ; `package.version`
   reste la référence Jinja `${{ version }}`, donc l'artifact construit est
   exactement `<plugin>-<version>-…`.
3. La borne `spectrochempy` de la section `run` est **alignée sur le
   `pyproject.toml` du tag lui-même** (`align_recipe_requirement`), pas sur
   celle de `master` : la recette de récupération ne peut pas déclarer une
   borne de core que le tag contredirait.  Si le tag ne déclare pas de
   dépendance `spectrochempy`, la borne de `master` est conservée, de façon
   déterministe.

> **Politique de borne : recette master vs pyproject.**  Les recettes Conda
> officielles et le `pyproject.toml` de chaque plugin déclarent désormais la
> même politique `spectrochempy >=0.12,<2` (borne basse 0.12, borne haute
> exclusive 2.x qui admet les release candidates 1.0.0rcN et les finales
> 1.x).  La recette master et le pyproject expriment ainsi une
> compatibilité identique.  Le `master-fallback` aligne la recette de
> récupération sur la borne **pyproject du tag** (ex. `>=0.12,<0.13` pour les
> tags historiques antérieurs à cet alignement), garantissant que l'artifact
> construit est compatible avec le code réel du tag.

4. La recette de récupération est écrite dans `plugins/<plugin>/recipe.yaml`
   du checkout du tag, puis consommée exactement comme une recette qui
   existerait dans le tag.

`resolve_recipe` **ne bascule jamais silencieusement** :

- `origin="tag"` : une recette existe dans le tag — elle est utilisée
  telle quelle (sa cohérence de version est ensuite contrôlée par
  `validate-release`, échec bloquant en cas de désaccord).
- `origin="master-fallback"` : aucune recette dans le tag, recette de
  `master` disponible.
- **Erreur bloquante** : aucune recette dans le tag **et** aucune recette
  `master` (le plugin est retiré de master, par exemple).  Un tag sans
  recette ne peut pas être « réparé » en silence avec une recette
  inconnue.  `conda_publish.py resolve-recipe` sort avec le code 2 dans
  ce cas.

Pour tester ce fallback en CI sans toucher aux tags historiques, le
workflow dédié `test_plugin_recovery.yml` construit réellement le paquet
`spectrochempy-perkinelmer-v0.1.4` via le chemin `master-fallback` :
extraction du contenu du vrai tag (`git archive`), résolution de la recette,
vérification de l'origine `master-fallback` et du contenu (borne alignée
`>=0.12,<0.13`), build `rattler-build`, vérification de l'artifact exact
`spectrochempy-perkinelmer-0.1.4-*`, sans aucune publication.  Ce workflow
se déclenche sur les PR touchant `conda_publish.py`,
`repair_conda_plugin_release.yml`, `plugins/spectrochempy-perkinelmer/**`
ou le workflow lui-même.  Jamais supprimer ou déplacer les tags 0.1.1 →
0.1.4 (sources historiques).

#### Rôle de `conda_publish.py`

Le script `.github/workflows/scripts/conda_publish.py` fournit des
fonctions réutilisables pour :

- Valider le format des tags plugins (`verify-tag`)
- Dériver et vérifier le tag canonique `spectrochempy-XXX-vX.Y.Z` depuis
  un plugin et une version seuls (`derive-tag`) — une version autre que
  `X.Y.Z` stricte (préfixe `v`, nom de plugin, tag complet, espaces,
  métacaractère shell) est rejetée avant toute commande shell
- Vérifier le marqueur de plugin officiel (`is-official`) — un
  `pyproject.toml` illisible provoque une erreur (`exit 2`), jamais un
  « non officiel » silencieux
- Vérifier la cohérence d'une release sur GitHub / PyPI / Conda
  (`check-release` ; `check-all` — par défaut limité aux 3 dernières
  versions stables par plugin, `--full-history` pour tous les tags)
- Valider une release sur le checkout du tag (`validate-release`, bloquant)
- Résoudre la recette à construire pour une réparation (`resolve-recipe`),
  avec bascule `master-fallback` pour les tags sans recette — émet
  `recipe_path`/`recipe_file`/`recipe_origin` au format `GITHUB_OUTPUT`
- Publier un artifact Conda en toute sécurité (`upload-conda` — refuse le
  remplacement sans dérogation, `--force` uniquement en cas de dérogation)
- Confirmer une publication (`verify-conda`, poll des labels) et lire
  l'état d'une version (`conda-state`)
- Lister les plugins officiels (`list-official`)

Une indisponibilité de PyPI ou d'Anaconda.org (réseau, timeout, 5xx) est
distinguée d'une version réellement absente (`ServiceUnavailableError` /
verdicts `pypi_unavailable` / `conda_unavailable`) : on ne peut pas
conclure « version manquante » quand le registraire est injoignable.

Ces fonctions sont utilisées par les workflows de vérification et de
récupération, et sont testées dans
`tests/test_core/test_scripts/test_conda_publish.py`.

#### Cause racine historique et versions manquantes

L'échec historique de publication Conda (ex. `spectrochempy-carroucell
v0.1.7`) provenait du job `discover-conda-plugins` de `build_package.yml`
qui vérifiait le marqueur `[tool.spectrochempy] official-plugin = true` via
un `python3 -c "import tomllib ..."` inline **sans installer Python 3.11**.
Sur l'image runner (Python 3.10 par défaut), `import tomllib` échouait
systématiquement, et l'erreur était masquée par `2>/dev/null` : tous les
plugins étaient alors ignorés (« not declared official ») alors que le
marqueur était bien présent dans le tag.  La publication PyPI, elle,
réussissait car le job de découverte de `publish_plugins.yml` installe bien
Python 3.11.

Le job de découverte utilise désormais `conda_publish.py is-official`
(module testé) avec `actions/setup-python` 3.11, et un échec du check
fait échouer le job au lieu d'être silencieusement ignoré.  Depuis la
vérification cartographiée ci-dessous, la publication est de plus
validée de façon **bloquante** depuis le tag et ne peut plus écraser une
version publiée (voir « Comment la publication Conda fonctionne-t-elle »
au-dessus).

Vérifié le 2026-09-10 via `conda_publish.py check-all` : les versions
stables suivantes existent sur GitHub et PyPI mais **ne sont pas sur
`spectrocat/main`** (à publier avec le workflow de récupération) :

| Plugin | Versions manquantes sur Conda `main` |
|--------|---------------------------------------|
| `spectrochempy-carroucell`   | `0.1.7`, `0.1.8` |
| `spectrochempy-hypercomplex` | `0.1.7`, `0.1.8` |
| `spectrochempy-iris`         | `0.1.7`, `0.1.8` |
| `spectrochempy-nmr`          | `0.1.8`, `0.1.10`, `0.1.11` |
| `spectrochempy-tensor`       | `0.1.4`, `0.1.5` |
| `spectrochempy-perkinelmer`  | toutes (aucun paquet Conda ; récupérées via `master-fallback`, recette de récupération ajoutée) |

`spectrochempy-perkinelmer` n'a jamais eu de `recipe.yaml`/`meta.yaml`
**dans ses tags historiques**.  Depuis que la recette de ce plugin est
présente sur `master` (avec la borne standard `spectrochempy >=0.10`), les
old tags peuvent être récupérés via le `master-fallback` décrit plus haut
(`conda_publish.py resolve-recipe`).

---

## Zenodo and plugin releases

### Contexte

SpectroChemPy est un monorepo contenant le core et plusieurs plugins
officiels. Zenodo est connecté au dépôt GitHub
`spectrochempy/spectrochempy` et archive automatiquement toutes les
GitHub Releases si l'intégration est active.

### Problème

Lors de la publication des plugins, Zenodo crée des entrées pour les tags
plugin (`spectrochempy-iris-v0.1.1`, `spectrochempy-nmr-v0.1.1`, …). Ces
entrées sont incorrectes car :

- Elles archivent le dépôt monorepo complet avec les métadonnées globales
  de SpectroChemPy (titre, description, auteurs)
- Elles créent des DOI pour des releases qui ne représentent pas des
  versions du core
- Le titre Zenodo affiche "SpectroChemPy…" mais avec la version du plugin

### Politique

- **Zenodo doit être réservé aux releases du core SpectroChemPy** (tags
  `spectrochempy-vX.Y.Z`).
- **Les releases plugins ne doivent pas être archivées dans Zenodo** tant
  que les plugins restent dans le monorepo.
- Si un plugin nécessite son propre DOI à long terme, il devra soit être
  déplacé dans un dépôt séparé, soit utiliser une procédure Zenodo
  manuelle/spécifique à ce plugin. Sinon, les plugins ne doivent pas créer
  d'entrées Zenodo séparées.

### Procédure opérationnelle

1. **Avant de publier des plugins**, désactiver temporairement
   l'intégration GitHub du dépôt `spectrochempy/spectrochempy` dans Zenodo
   :
   - Aller sur [zenodo.org → GitHub](https://zenodo.org/account/settings/github/)
   - Chercher le dépôt `spectrochempy/spectrochempy` dans la liste
   - Vérifier que le bouton à droite indique **Off** (grisé) ; ou passer
     sur **Off** s'il indique **On**
   - Vérifier que la croix rouge est absente (l'état grisé signifie
     désactivé, pas en erreur)
2. **Publier les plugins** via le workflow **Release an official plugin**
   - Le workflow demande de cocher `confirm_zenodo_disabled` — le faire
     uniquement après avoir désactivé Zenodo
   - Si la case n'est pas cochée, le workflow échoue immédiatement avec
     un message explicite
3. **Vérifier PyPI et Anaconda.org** :
   ```bash
   pip install spectrochempy-XXX==X.Y.Z
   anaconda show spectrocat/spectrochempy-XXX
   ```
4. **Ne réactiver Zenodo** que pour la release du core suivante :
   - Aller sur [zenodo.org → GitHub](https://zenodo.org/account/settings/github/)
   - Chercher le dépôt `spectrochempy/spectrochempy`
   - Vérifier que le bouton à droite indique **On** (vert) ; ou passer
     sur **On** s'il indique **Off**
   - Vérifier que la croix rouge est absente

> **Rappel** : l'état Zenodo doit toujours être **On** pendant une
> release du core et **Off** pendant une release de plugins.
> Ne jamais laisser Zenodo actif pendant une release plugin.

---

## Ordre recommandé

1. **Release du core** → attendre la fin des builds CI
2. **Vérifier PyPI** : `pip install spectrochempy==X.Y.Z`
3. **Vérifier Anaconda** : `anaconda show spectrocat/spectrochempy`
4. **Vérifier Zenodo** : le DOI doit pointer vers la nouvelle version du
   core
5. **Désactiver Zenodo** (voir
   [Zenodo and plugin releases](#zenodo-and-plugin-releases))
6. **Release des plugins** (dans cet ordre) :
   - `spectrochempy-nmr`
   - `spectrochempy-iris`
   - `spectrochempy-tensor`
   - `spectrochempy-carroucell`

> **Note** : `spectrochempy-cantera` est actuellement **expérimental**
> et n'est pas publié automatiquement par les workflows CI. Sa publication
> doit être faite manuellement si nécessaire.

---

## Maintainer checklist

### Avant toute release

- [ ] Vérifier que les secrets GitHub nécessaires sont valides :
      - Core : `ANACONDA_API_TOKEN`, `RELEASER_APP_PRIVATE_KEY` + `RELEASER_APP_ID` (Trusted Publishing PyPI ne nécessite pas de token secret)
      - Plugins : `ANACONDA_API_TOKEN`, `RELEASER_APP_PRIVATE_KEY` + `RELEASER_APP_ID` (Trusted Publishing PyPI ne nécessite pas de token secret)
- [ ] Vérifier l'état des services externes (Zenodo, PyPI, Anaconda.org)
- [ ] Lancer les tests CI sur la branche cible
- [ ] Vérifier que le Colab smoke test passe (`install_on_colab.yml`)

### Release du core

- [ ] Vérifier que l'intégration GitHub → Zenodo est active
      (aller sur https://zenodo.org/account/settings/github/ → onglet GitHub →
      `spectrochempy/spectrochempy` doit être **On** ; si besoin,
      toggle Off → On pour forcer la prise en compte)
- [ ] Vérifier que le workflow `build_package.yml` est configuré comme
      Trusted Publisher sur PyPI et TestPyPI (paramètres du projet
      `spectrochempy` sur PyPI → Trusted Publishers → GitHub repository
      `spectrochempy/spectrochempy`, workflow `build_package.yml`,
      environment `pypi`)
- [ ] Vérifier que la PR de release reste en draft, sans auto-merge
- [ ] Lancer **Prepare a new release** avec la version X.Y.Z
- [ ] Vérifier la PR de release (CITATION.cff, zenodo.json, whatsnew)
- [ ] Pour une stable suivant des RC, vérifier que `vX.Y.Z.rst` consolide les
      notes de toutes les `vX.Y.ZrcN.rst`
- [ ] Après revue du head exact et checks verts, autoriser la fusion → attendre la Draft Release
- [ ] Vérifier la Draft Release, puis publier
- [ ] Vérifier PyPI : `pip install spectrochempy==X.Y.Z`
- [ ] Vérifier Anaconda : `anaconda show spectrocat/spectrochempy`
- [ ] Vérifier Zenodo : le DOI pointe vers la nouvelle version
- [ ] Vérifier que le build Read the Docs attendu est réussi et publié

### Release des plugins

- [ ] Vérifier le ruleset *Protect master* actif avec bypass `spectrochempy-releaser`
- [ ] Vérifier que `spectrochempy-releaser` a le bypass dans les tag rulesets (création et suppression)
- [ ] Vérifier qu'aucune legacy branch protection rule ne cible encore `master`
- [ ] Vérifier que la GitHub App `spectrochempy-releaser` est installée sur le repo
- [ ] Désactiver l'intégration GitHub → Zenodo
- [ ] Lancer **Release an official plugin** avec `confirm_zenodo_disabled=true`
- [ ] Vérifier que le workflow termine sans erreur (commit sauté si version déjà à jour)
- [ ] Vérifier que le flag "Latest" a bien été désactivé sur la Release GitHub du plugin
      (aller sur https://github.com/spectrochempy/spectrochempy/releases →
      vérifier que la release plugin n'affiche pas le badge "Latest")
- [ ] Vérifier PyPI : `pip install spectrochempy-XXX==X.Y.Z`
- [ ] Vérifier Anaconda : `anaconda show spectrocat/spectrochempy-XXX`
- [ ] Si le paquet Conda est absent de `main`, lancer **Repair plugin Conda publication**
      en mode dry-run pour diagnostiquer, puis publier après review
- [ ] Répéter pour chaque plugin (nmr → iris → tensor → carroucell)
- [ ] Réactiver l'intégration GitHub → Zenodo (avant la prochaine release core)

### Conda plugin builds

- [ ] Le label Conda `main` reçoit uniquement les releases finales stables du
      core et les releases stables du seul plugin concerné. Les prereleases et
      paquets de développement restent des artefacts CI temporaires.
- [ ] Sur les pushes et pull requests, `build_package.yml` construit les
      plugins conda comme **vérification de compatibilité**. Ces paquets restent
      des artefacts CI et ne sont pas publiés sur Anaconda.org.
- [ ] L'échec de ces builds plugins de validation n'est **pas bloquant** — le
      build step utilise `continue-on-error: true` pour les événements qui ne
      sont pas des releases plugins
- [ ] Causes possibles d'échec non-bloquant :
      - Contrainte de version du core dans `recipe.yaml` pas encore mise à
        jour (ex: `>=0.10,<0.11` alors que le core est maintenant `0.11.0`)
      - Problème de résolution de dépendances conda avec le nouveau core
- [ ] Si l'échec est bloquant pour une **release plugin** (tag
      `spectrochempy-XXX-vX.Y.Z`), corriger `recipe.yaml` avant de publier

### TestPyPI cleanup

- [ ] Les pushes sur `master` publient automatiquement le core sur TestPyPI
- [ ] Les publications plugins vers TestPyPI ne remplacent pas les versions
      existantes (le workflow utilise `skip-existing: true`)
- [ ] Si une version a été publiée sur TestPyPI puis modifiée, supprimer
      manuellement l'ancienne version sur
      [TestPyPI](https://test.pypi.org/manage/projects/)
- [ ] Ne pas confondre TestPyPI et PyPI lors des vérifications

### Colab verification

- [ ] Le workflow `install_on_colab.yml` ne s'exécute plus automatiquement
      sur les branches (`push` supprimé) — uniquement sur les PR marquées
      `needs-colab` ou en `workflow_dispatch` manuel
- [ ] Avant une release, lancer le `workflow_dispatch` manuel depuis
      **`master`** (ou la branche courante de release) pour valider la
      compatibilité Colab
- [ ] Les deux modes (`core-only` et `with-plugins`) doivent passer
- [ ] En cas d'échec, vérifier les dépendances Colab (numpy, matplotlib, etc.)
      et les contraintes réseau

### Zenodo / plugins

- [ ] Ne jamais laisser Zenodo actif pendant une release plugin
- [ ] Vérifier qu'aucune entrée Zenodo parasite n'a été créée après une
      release plugin
- [ ] Si des entrées plugins existent dans Zenodo, les supprimer
      (voir `emergency-recovery.md`)

---

## Interdictions en cas d'échec de publication

Lorsqu'un échec de publication est détecté (par exemple un paquet présent
sur PyPI mais absent de Conda) :

1. **Ne jamais créer une nouvelle version** uniquement pour corriger un
   échec de publication.  La version existante est correcte sur GitHub et
   PyPI ; seul le canal de distribution manquant doit être réparé.

2. **Ne jamais recréer ou déplacer un tag existant.**  Les tags sont
   immuables et leur déplacement romprait les liens depuis PyPI, les
   documents citant la version, et les caches des utilisateurs.

3. **Ne jamais republier un paquet sur PyPI** sous la même version.  PyPI
   est immuable : une version publiée ne peut pas être remplacée.

4. **Ne jamais modifier une Release GitHub existante** pour corriger un
   échec de publication externe.  La Release GitHub est un point d'entrée
   readonly une fois publiée.

5. **Utiliser les mécanismes de récupération dédiés** (workflow
   `repair_conda_plugin_release.yml`) pour republier uniquement sur le
   canal Conda manquant.

### Recommandation temporaire

Tant que les versions Conda historiques ne sont pas toutes réparées, les
utilisateurs doivent privilégier les paquets PyPI :

```bash
pip install spectrochempy-XXX==X.Y.Z
```

Cette recommandation sera levée une fois que le workflow
**Verify plugin release consistency** confirme l'alignement des versions
récentes sur GitHub, PyPI et Conda (fenêtre par défaut : 3 dernières
versions stables par plugin).  L'historique complet reste auditable via
`check-all --full-history` (uniquement en audit manuel, hors CI de
branche).

---

## TODO — Documentation modulaire (chantier futur)

- Séparer plus clairement les docs `latest`, les docs stables et les docs
  plugins
- Éviter de reconstruire inutilement des versions inchangées (build complet
  même quand seuls quelques fichiers RST ont changé)
- Rendre le version selector moins dépendant des détails de tagging
  (actuellement lié aux répertoires `X.Y.Z` dans le HTML)
