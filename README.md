# LISA v0.1

LISA exécute une tête d’attention causale sur un flux de tokens. Le programme déclare les dépendances entre événements. Le noyau Python détermine quelles règles sont prêtes et deux processus C++ exécutent les opérations tensorielles. Un pilote peut donc lancer les scores dès que Q et le préfixe de clés sont prêts, même pendant le calcul de V.

Commencer par le [programme d’attention](examples/attention.lisa) et sa [trace à la main sur deux tokens](docs/language.md#trace-à-la-main-sur-deux-tokens). La trace part de deux vecteurs de base et aboutit aux sorties `[2,4]` et `[4,6]`.

## Construire et exécuter sous Linux ou WSL

Depuis la racine du dépôt, avec Python 3.10+, Git, Make et un compilateur C++20. La première compilation récupère le répertoire `ggml/` de llama.cpp à la révision `017c3a785bf2118947b3593f5f7696d4225f0306`. Le script utilise CMake installé, ou télécharge sous Linux x86-64 une distribution de Kitware vérifiée par SHA-256 avec `curl`. Les fichiers de compilation restent dans `build/`.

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

## Faire piloter une inférence par Codex

Depuis un terminal Linux où le CLI Codex est authentifié, exécuter la commande suivante. Si le binaire Linux est installé hors du PATH, passer son chemin absolu à `--codex`.

```bash
python3 examples/codex_pilot.py --codex codex --model gpt-6.2-sol \
  --trace build/live-five.json --results build/live-five.outputs.json
python3 -m lisa replay build/live-five.json
python3 -m lisa verify-demo build/live-five.outputs.json
```

Chaque décision utilise une invocation native `codex exec` en effort `low`. Prévoir 40 décisions acceptées pour cinq tokens, soit huit opérations par position. Les deux règles de récurrence transmettent directement la référence immuable au cache suivant. Chaque invocation reçoit la liste des activations prêtes, les identifiants de tenseurs, leurs formes et leur producteur, les workers libres et l’état des flux. Les tokens, les poids et les résultats numériques transitent sur les pipes binaires des workers. Le coordinateur écrit les sorties dans le fichier donné à `--results`.

Une décision peut par exemple prendre la forme `{"observation":3,"activation":"demo:0:k","worker":"w0"}`. Le noyau accepte le choix si la révision est courante, la règle prête et le worker libre. En cas de refus, il émet `rejected` puis propose de nouveau l’observation. Le journal enregistre les décisions acceptées et l’ordre dans lequel les entrées, fins de flux et retours des workers ont été appliqués. La commande `replay` vérifie ce déroulement avec l’empreinte du programme. La comparaison numérique se fait séparément avec `verify-demo`.

Pendant que le pilote réfléchit, un worker peut terminer son calcul. Le résultat attend dans la file du coordinateur. Le worker redevient disponible pour le pilote dès que le noyau applique ce retour. Cette distinction permet de rejouer une exécution sans reproduire les délais des processus.

## Fournir ses données

`python3 -m lisa run --program programme.lisa --fixture donnees.json` lit un objet avec deux champs. `parameters` associe chaque paramètre à ses valeurs en ordre ligne par ligne. `runs` associe chaque identifiant d’inférence à la liste ordonnée de ses tokens. Les dimensions viennent du fichier DSL. Un tableau vide représente un flux de longueur zéro.

La fenêtre limite le nombre de positions admises simultanément par flux. Les caches, l’historique et les tenseurs intermédiaires sont conservés en mémoire pour cette version. Le coordinateur héberge une copie des résultats et sérialise les opérandes à chaque envoi. Le champ `location` indique le producteur. Le compteur `cross_worker_operands` compte les opérandes produits par un worker puis envoyés à l’autre. Cette première frontière de distribution utilise deux processus CPU sur la même machine.
