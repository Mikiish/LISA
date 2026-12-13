# LISA v0.2 — Prototype 0

Ce dossier conserve le premier prototype. Depuis la racine du dépôt LISA, exécuter `cd proto0` avant les commandes de ce guide et des documents associés.

LISA exécute un bloc Transformer causal écrit en composants événementiels. Deux workers GGML CPU calculent les tenseurs. Le pilote local optionnel `gpt-oss:20b` peut choisir une priorité valable pour plusieurs activations.

La [synthèse de la première exploration](docs/synthese-prototype.md) suit un token de son arrivée à sa sortie, tire le bilan des essais de placement et donne les points d’entrée du code pour en poursuivre l’analyse.

Le [bloc à quatre têtes](examples/block-four.lisa) permet de distribuer les projections et de conserver les caches K/V dans les deux processus CPU. La commande `python3 -m lisa resident` exécute cinq tokens avec deux têtes par propriétaire. Le [protocole et les essais de placement](docs/resident-kv.md) décrivent comment comparer une requête déplacée et un préfixe exporté, puis reproduire l'expérience sur quatre flux.

La [campagne H16 sur lien instable](docs/resident-h16.md) compare le débit de ce bloc, les appels à `gpt-oss:20b` et les transferts de caches aux politiques de localité et de fin estimée.

## Du composant au bloc

Le [programme du bloc](examples/block.lisa) assemble deux instances de `Head`, chacune avec ses deux caches, dans `MultiHead2`, puis combine ce résultat avec un `GatedMLP` dans un bloc à deux résidus pré-normalisés. Les sorties des composants se raccordent directement aux ports du parent. L’inspection conserve l’instance qui a produit chaque règle. Pour les cinq tokens de la [fixture](examples/block-five.json), les workers exécutent 135 opérations. Les deux têtes utilisent l’ordre de concaténation h0, h1.

```bash
bash scripts/build-worker.sh
python3 -m lisa inspect examples/block.lisa
python3 -m lisa run --program examples/block.lisa --fixture examples/block-five.json \
  --policy locality --trace build/block.trace.json --results build/block.outputs.json
python3 -m lisa verify build/block.outputs.json --program examples/block.lisa --fixture examples/block-five.json
python3 -m lisa replay build/block.trace.json --program examples/block.lisa --stats
python3 -B -m unittest discover -s tests
```

Le résultat d’un programme composé contient `outputs`, l’empreinte SHA-256 du source aux fins de ligne normalisées et celle des données FP32 effectives de la fixture. La vérification contrôle les deux empreintes et compare chaque composante à l’oracle batch indépendant. Le [composant Head isolé](examples/head.lisa) permet la même comparaison avec l’ancienne tête.

## Expérience d’ordonnancement du bloc

Le [banc à deux workers de vitesses différentes](docs/heterogeneous-workers.md) compare la localité, la fin estimée et `gpt-oss:20b` en H4/H16 sur un lien stable, dégradé ou coupé. Il conserve les sorties GGML réelles et mesure le coût des consultations sur la XTX. Le rapport donne les résultats sur cinq tokens et le bilan de ressources pour le batch.

**H16 fixe est la référence pour le bloc Transformer.** Le [banc à quatre flux concurrents](docs/batch-link.md) mesure les tokens par seconde et les consultations du pilote lorsque le lien modifie le placement préféré.

```bash
python3 examples/codex_pilot.py --program examples/block.lisa --fixture examples/block-five.json \
  --horizon 16 --trace build/block-pilot.trace.json --results build/block-pilot.outputs.json
python3 scripts/benchmark_block.py build/block-campaign
python3 scripts/benchmark_block.py build/block-campaign --audit-only
```

La campagne mesure les politiques fixes `locality` et `oldest`, puis les six permutations des horizons 4, 8 et 16, avec un pilote préchauffé. Un répertoire neuf crée une campagne. Une nouvelle invocation dans le même répertoire revérifie les essais terminés et reprend les essais manquants. Les résumés envoyés au pilote indiquent, par instance, le nombre de tâches prêtes, la première position et le minimum d’octets distants pour chaque worker libre. Le pilote choisit `locality`, `oldest` ou donne priorité à une des deux têtes ou au MLP. Le coordinateur conserve les observations détaillées pour valider chaque décision.

Le CSV restitue les placements, le trafic des pipes hors en-têtes, les octets provenant de l’autre worker par instance et les refus. La colonne `renewals_changing_next_pair` dénombre les renouvellements pour lesquels l’ancienne priorité aurait choisi une autre paire sur la même observation. Elle mesure l’effet immédiat du changement de consigne.

### Résultats sur les cinq tokens

| Politique | Appels par essai | Temps médian | Octets provenant de l’autre worker par essai (moyenne) |
|---|---:|---:|---:|
| Localité fixe, un essai | 0 | 0,15 s | 396 |
| Plus petit indice fixe, un essai | 0 | 0,14 s | 956 |
| H4, six essais | 34 | 46,20 s | 1 103 |
| H8, six essais | 17 | 18,94 s | 1 067 |
| H16, six essais | 9 | 11,78 s | 988 |

Les vingt inférences ont produit les mêmes sorties FP32 et le même volume physique de données tensorielles dans les pipes (14 200 octets envoyés, 3 240 reçus). L’écart absolu maximal face à l’oracle vaut 1,37 × 10⁻⁷. Au pic de onze activations prêtes, la sonde séparée a utilisé 240 tokens de prompt et 250 pour la réponse, sur un contexte de 4 096.

Sur H4, 45 renouvellements ont eu lieu alors qu’une opération du MLP était prête. Neuf ont changé le choix immédiatement suivant, économisant au total 96 octets sur ces décisions par rapport à la priorité précédente appliquée au même état. Pour H16, aucun des neuf renouvellements correspondants n’a modifié le choix immédiat. Les effets ultérieurs dépendent aussi de l’ordre des retours des workers.

L’[archive de réception](examples/traces/block-v02.zip) contient les décisions, résultats, traces et mesures. L’audit hors ligne vérifie les empreintes, chaque activation et les sorties numériques.

```bash
python3 -m zipfile -e examples/traces/block-v02.zip build/block-recorded
python3 scripts/benchmark_block.py build/block-recorded --audit-only
```

## Exemple initial à une tête

LISA exécute une tête d’attention causale sur un flux de tokens. Le programme déclare les dépendances entre événements. Le noyau Python détermine quelles règles sont prêtes et deux processus C++ exécutent les opérations tensorielles. Un pilote peut donc lancer les scores dès que Q et le préfixe de clés sont prêts, même pendant le calcul de V.

Commencer par le [programme d’attention](examples/attention.lisa) et sa [trace à la main sur deux tokens](docs/language.md#trace-à-la-main-sur-deux-tokens). La trace part de deux vecteurs de base et aboutit aux sorties `[2,4]` et `[4,6]`.

## Construire et exécuter sous Ubuntu

Depuis `proto0/`, utiliser Python 3.10+, Git, Make et un compilateur C++20. Sous Ubuntu 24.04, les paquets `python3`, `git`, `build-essential` et `cmake` suffisent pour la compilation et les tests CPU. La première compilation récupère le répertoire `ggml/` de llama.cpp à la révision `017c3a785bf2118947b3593f5f7696d4225f0306`. Si CMake manque sous Linux x86-64, le script télécharge avec `curl` une distribution de Kitware vérifiée par SHA-256.

Dans VS Code, ouvrir le dossier `proto0/`. Lancer `bash scripts/build-worker.sh` une première fois pour préparer GGML, le cache CMake dans `build/native/`, la base de compilation C++ `compile_commands.json` et l’exécutable `build/lisa-worker`.

```bash
python3 -m lisa validate examples/attention.lisa
bash scripts/build-worker.sh
python3 -m lisa run --policy keys-first --window 2 \
  --trace build/keys-first.json --results build/keys-first.outputs.json
python3 -m lisa verify-demo build/keys-first.outputs.json
python3 -m lisa replay build/keys-first.json
python3 -B -m unittest discover -s tests -v
```

Le jeu d’essai contient cinq tokens de dimension huit, des projections Q/K de dimension trois et V de dimension deux. Les tenseurs d’entrée et les workers utilisent FP32. La référence Python indépendante projette toute la séquence, applique le masque causal et accumule en double précision. `verify-demo` compare chaque composante avec `atol=1e-5` et `rtol=1e-4`. Pour changer la longueur, passer le même `--length N` aux commandes `run` et `verify-demo`.

| Politique | Ordonnancement |
|---|---|
| `deterministic` | Lance une activation à la fois, dans un ordre reproductible. |
| `keys-first` | Place Q, K, le préfixe K et les scores sur `w0`. La branche V et la sortie utilisent `w1`. |
| `values-first` | Privilégie V parmi les règles prêtes et inverse le placement des deux branches. |
| `stdio` | Publie les choix admissibles sur stdout et lit une décision par ligne sur stdin. |

La suite de tests suspend momentanément un worker Linux pour imposer les deux ordres de fin. Elle vérifie les sorties des deux exécutions, la conservation du préfixe lorsqu’un token futur change, la perte d’un processus et le traitement simultané de plusieurs inférences.

## Piloter les workers CPU avec un modèle

Le pilote utilise par défaut `gpt-oss:20b` via Ollama en effort `low`. Sous Ubuntu, démarrer Ollama avec ce modèle installé sur le service local `127.0.0.1:11434`. Le pilote et le contrôle de résidence en VRAM utilisent le client HTTP de Python. Les workers GGML calculent sur CPU. Pour tester séparément PyTorch ROCm sur une carte AMD, suivre la [procédure de calcul local](../.agents/skills/lisa-local-compute/SKILL.md).

Pour choisir un autre pilote local, consulter `ollama list` et passer son nom complet avec son étiquette à `--model`. Le pilote utilise Ollama pour les noms de forme `nom:étiquette` et Codex pour les noms sans étiquette. Il demande l’effort `low` à GPT-OSS et désactive la réflexion explicite pour les autres modèles Ollama. Les campagnes historiques utilisent toujours `gpt-oss:20b`.

Sous WSL2, si la connexion TCP locale échoue, le pilote essaie le service Windows via `curl.exe`. Une requête déjà transmise ne déclenche aucun nouvel envoi par ce mécanisme.

```bash
python3 examples/codex_pilot.py --horizon 4 \
  --trace build/live-five.json --results build/live-five.outputs.json
python3 -m lisa replay build/live-five.json
python3 -m lisa verify-demo build/live-five.outputs.json

python3 examples/codex_pilot.py --model qwen3:4b --horizon 16 \
  --program examples/block.lisa --fixture examples/block-five.json \
  --trace build/qwen.trace.json --results build/qwen.outputs.json
python3 -m lisa verify build/qwen.outputs.json --program examples/block.lisa --fixture examples/block-five.json
python3 -m lisa replay build/qwen.trace.json --program examples/block.lisa
```

Pour utiliser Luna, ajouter `--model gpt-6-luna` avec un CLI Codex authentifié. L’option `--codex` accepte le chemin du binaire. Les pilotes reçoivent uniquement les métadonnées des activations et des workers. Les tokens, les poids et les valeurs des tenseurs transitent par les pipes des workers. Le coordinateur écrit les sorties numériques dans `--results`.

Les premiers essais CPU sur la tête d’attention utilisaient `--horizon 4`. Le modèle donne alors une priorité pour les quatre prochains lancements acceptés. À chaque observation, le pilote classe les couples actuellement admissibles et le noyau valide le couple retenu. Un refus annule la priorité en cours. Avec `--horizon 1` (valeur par défaut de la CLI), le modèle choisit individuellement les 40 couples activation–worker des cinq tokens. Les consultations sont journalisées sur stderr et le bilan sur stdout.

| Priorité | Ordre de sélection |
|---|---|
| `locality` | Moins d’octets FP32 à transférer depuis l’autre worker, puis plus petit indice de token. |
| `oldest` | Plus petit indice de token, puis moins d’octets à transférer. |
| `keys` | Préférence à Q, K, préfixe K, scores et poids. À préférence égale, appliquer l’ordre de `oldest`. |
| `values` | Préférence à V, préfixe V et sortie. À préférence égale, appliquer l’ordre de `oldest`. |

Les ex æquo suivent l’ordre des activations dans l’observation, puis le nom du worker. Les alias de cache se propagent sans consommer d’activation de l’horizon.

L’essai de réception avec `--model gpt-6.2-sol` a réparti 40 opérations entre les deux workers (20 chacun), avec 12 opérandes transmis d’un processus à l’autre. On peut inspecter le [journal des décisions et des retours](examples/traces/codex-five.json), le rejouer ou vérifier les [sorties FP32](examples/traces/codex-five.outputs.json) sans appeler Codex.

Une décision peut par exemple prendre la forme `{"observation":3,"activation":"demo:0:k","worker":"w0"}`. Le noyau accepte le choix si la révision est courante, la règle prête et le worker libre. En cas de refus, il émet `rejected` puis propose de nouveau l’observation. Le journal enregistre les décisions acceptées et l’ordre dans lequel les entrées, fins de flux et retours des workers ont été appliqués. La commande `replay` vérifie ce déroulement avec l’empreinte du programme. La comparaison numérique se fait séparément avec `verify-demo`.

Pendant que le pilote réfléchit, un worker peut terminer son calcul. Le résultat attend dans la file du coordinateur. Le worker redevient disponible pour le pilote dès que le noyau applique ce retour. Cette distinction permet de rejouer une exécution sans reproduire les délais des processus.

## Fournir ses données

`python3 -m lisa run --program programme.lisa --fixture donnees.json` lit un objet avec deux champs. `parameters` associe chaque paramètre à ses valeurs en ordre ligne par ligne. `runs` associe chaque identifiant d’inférence à la liste ordonnée de ses tokens. Les dimensions viennent du fichier DSL. Un tableau vide représente un flux de longueur zéro.

La fenêtre limite le nombre de positions admises simultanément par flux. Les caches, l’historique et les tenseurs intermédiaires sont conservés en mémoire pour cette version. Le coordinateur héberge une copie des résultats et sérialise les opérandes à chaque envoi. Le champ `location` indique le producteur. Le compteur `cross_worker_operands` compte les opérandes produits par un worker puis envoyés à l’autre. Cette première frontière de distribution utilise deux processus CPU sur la même machine.
