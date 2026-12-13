# LISA — Bilan de la première exploration

LISA part d’une question d’inférence distribuée. Si deux machines possèdent des morceaux différents de l’état d’un Transformer et avancent à des vitesses différentes, comment exprimer le calcul pour qu’elles puissent faire du travail utile dès que leurs données sont prêtes ?

**Le prototype établit qu’on peut écrire l’attention une seule fois, changer l’ordre des opérations et leur placement, et retrouver les mêmes sorties.** Sur le dernier banc, quatre flux partagent deux processus de calcul et conservent chacun huit caches privés. Le choix du placement a un effet mesurable sur le débit. Un résultat moins attendu concerne le pilote : une règle qui estime le temps de fin a battu le modèle local dans chacun des six essais pilotés du dernier banc, tout en déplaçant moins de préfixes.

Le périmètre atteint est celui d’un **bloc Transformer causal en inférence**. Les « tokens » des essais sont des vecteurs numériques fournis en entrée. Le prototype calcule un vecteur de sortie par position. La génération de texte de bout en bout demanderait notamment une conversion du texte en entrées numériques, des poids entraînés, une projection sur le vocabulaire et une boucle de sélection du prochain token. La distribution physique va aujourd’hui jusqu’à deux processus CPU sur le même hôte. L’hétérogénéité des machines et les coupures de réseau relèvent du banc de simulation. [Programme du bloc](../examples/block-four.lisa) · [Conditions de l’expérience finale](resident-h16.md)

## Du token à l’activation

Un **flux** est une inférence identifiée, avec ses entrées et son état propres. Un **port** nomme une valeur attendue à une position du flux. Lorsqu’une opération termine, le noyau publie sur son port de sortie un événement qui porte une référence immuable au résultat. Une **activation** est une occurrence concrète d’une règle dont toutes les entrées sont disponibles. Ainsi, « calculer les scores de la tête 0 du flux A à la position 2 » est une activation que n’importe quel placement admissible doit réaliser une seule fois.

Voici trois règles du composant d’attention. `t` est la position courante, comptée à partir de zéro. `q` est la requête du token et `prefix_k` contient les clés des positions 0 à `t`.

```text
on q(t, query), prefix_k(t, ks)   emit scores(t, scaled_dot(query, ks))
on scores(t, s)                   emit weights(t, softmax(s))
on weights(t, p), prefix_v(t, vs) emit output(t, weighted_sum(p, vs))
```

Le déroulement explique pourquoi la représentation événementielle importe.

1. **À l’arrivée du vecteur à l’entrée de la tête**, trois projections indépendantes deviennent possibles. Dans le bloc complet, cette entrée est le résultat de la première normalisation du token. Q décrit ce que le token recherche, K sert à mesurer sa correspondance avec une requête et V contient l’information à combiner dans la sortie. Chaque tête possède ses propres poids de projection.
2. **Lorsque la nouvelle clé et le cache hérité sont tous deux prêts**, une règle ajoute la ligne. Une projection K du token suivant peut finir en avance et attendre encore l’ajout de la position courante. La règle `emit keys(next(t), ks)` transmet la référence à ce préfixe comme état initial de la position suivante. V suit une récurrence indépendante. Si Q est déjà prête, la première règle de l’extrait peut lancer les scores, même si la projection V n’a pas commencé.
3. **Les scores pondèrent le passé accessible.** Pour chaque clé du préfixe, la tête calcule son produit scalaire avec Q, divisé par la racine de la dimension des clés. Le softmax transforme ces scores en poids de somme un. La dernière règle attend ces poids et le préfixe V, puis forme la somme pondérée des valeurs. La longueur de la vue impose la causalité, y compris si un autre worker a déjà avancé sur le token suivant.

Un exemple tient sur deux tokens. Prenons Q et K nulles, et deux valeurs successives `[2,4]` et `[6,8]`. Au premier token, l’unique valeur reçoit tout le poids et la sortie vaut `[2,4]`. Au second, les deux scores sont égaux : la sortie vaut `[4,6]`. Finir V avant Q change ce que les workers peuvent lancer entre-temps. Modifier la deuxième valeur change la seconde sortie tout en préservant la première. [Trace à la main](language.md#trace-à-la-main-sur-deux-tokens) · [Essais d’ordres de fin et de causalité](../tests/test_acceptance.py)

### Ce que garantit le noyau

Le compilateur vérifie les formes, l’existence et l’unicité des producteurs et l’absence de cycles à une même position. Il développe les composants en règles primitives et garde leur chemin d’instance. À l’exécution, la jointure associe les valeurs par **flux, position et port nommé**. Une clé arrivée avant la requête garde son rôle de clé. Un événement peut servir à plusieurs règles. Représenter la même entrée deux fois avec la même référence laisse l’état inchangé. Une référence contradictoire provoque une erreur. [Langage et composition](language.md) · [Noyau](../lisa/kernel.py)

Le coordinateur observe les activations prêtes et les workers libres. Le choix porte sur un couple `(activation, worker)`. Le noyau vérifie la révision de l’observation, la disponibilité du worker et les dépendances avant le lancement. Un retour accepté publie un nouvel événement. Un résultat physique peut donc être arrivé pendant que le pilote réfléchit et devenir visible au prochain traitement des retours. Le journal enregistre cet ordre de publication.

Une fenêtre, généralement de deux positions **par flux**, borne les tokens admis simultanément. Elle avance lorsque toutes les règles d’une position ont produit leur résultat. `end(run, N)` annonce la longueur et laisse finir le travail en cours, y compris la publication des derniers caches. Un flux vide termine avec ses états initiaux. Une dépendance manquante sur un flux fermé est signalée lorsqu’aucun événement ni calcul restant ne peut le débloquer. [Contrats et cas limites du noyau](../tests/test_kernel.py)

## De la tête isolée au bloc à quatre têtes

| Programme | Travail effectué pour un token | Activations par token |
|---|---|---:|
| [Tête causale](../examples/attention.lisa) | Trois projections, deux ajouts de lignes, scores, softmax et somme pondérée | 8 |
| [Bloc à deux têtes](../examples/block.lisa) | Deux têtes indépendantes, concaténation, projection de sortie, connexions résiduelles et MLP | 27 |
| [Bloc à quatre têtes](../examples/block-four.lisa) | Quatre têtes indépendantes, trois concaténations en arbre et le même type de bloc résiduel | 45 |

Le bloc final reçoit huit composantes. Il normalise l’entrée par RMSNorm puis la donne aux quatre têtes. Chacune projette Q et K en dimension 3 et V en dimension 2. Les sorties de `h0` et `h1` peuvent déjà être concaténées pendant que `h2` et `h3` travaillent. Les deux paires sont réunies dans l’ordre fixe `h0, h1, h2, h3`, puis projetées par une matrice 8 × 8. Le bloc ajoute l’entrée à ce résultat, normalise la somme et applique un MLP à porte de largeur 12. Dans le MLP, deux projections partent en parallèle : la première passe par SiLU, puis est multipliée composante par composante par la seconde. Une projection ramène le résultat en dimension 8 avant la dernière addition résiduelle. Le graphe développé contient 53 règles. Huit sont des alias temporels appliqués directement par le noyau, ce qui laisse 45 opérations numériques. Les commandes de transport sont comptées séparément. Quatre flux de cinq tokens donnent ainsi **900 activations et 20 vecteurs de sortie**. [Bloc complet](../examples/block-four.lisa) · [Oracle batch indépendant](../lisa/oracle.py)

## Où vivent les données

Les workers sont deux processus C++ persistants reliés à Python par des pipes binaires. Ils exécutent les primitives FP32 sur CPU à l’aide de GGML, extrait d’une révision épinglée de `llama.cpp`. Le pilote externe reçoit les métadonnées nécessaires au placement. Les valeurs des entrées, des poids et des résultats restent sur le chemin de calcul. Dans la première version, Python conservait les tenseurs et renvoyait tous les opérandes à chaque lancement. Cette version sert encore de référence. [Construction du worker](../scripts/build-worker.sh) · [Pilote de référence](../lisa/driver.py)

Le mode **résident** change le stockage de K et V. Au démarrage, chaque couple *flux, chemin complet de tête* reçoit un propriétaire fixe. Par défaut, `w0` possède `h0` et `h2`, et `w1` possède `h1` et `h3`. Ce choix est extérieur au DSL. L’*owner* conserve et prolonge deux tampons FP32. Un autre worker peut calculer une projection K ou V et lui envoyer la nouvelle ligne. L’ajout renvoie un accusé avec la longueur, la largeur et la génération. Une référence identifie une vue de longueur donnée dans la session du propriétaire. La vue des trois premières clés reste valable après l’ajout de la quatrième. [Gestionnaire résident](../lisa/resident.py) · [Protocole des workers](../lisa/workers.py)

**Exemple mesuré.** Au token 2 de `h0`, Q se trouve sur `w1` et les trois clés sur `w0`. Q contient 3 flottants, soit 12 octets. Le préfixe K en contient 3 × 3, soit 36 octets. Les deux workers sont disponibles.

| Où calculer les mêmes scores ? | Donnée qui change logiquement de worker | Octets de préfixe sur les pipes | Total physique pour cette activation |
|---|---|---:|---:|
| Sur `w0`, près de K | Q, 12 o | 0 o | 84 o |
| Sur `w1`, près de Q | K, 36 o | 36 o vers Python et 36 o vers `w1` | 200 o |

Les totaux de 84 et 200 octets incluent les en-têtes, Q et les scores renvoyés. En lecture locale, GGML accède directement à la vue du cache. En lecture distante, le coordinateur réserve ensemble les deux canaux avant l’export, puis libère celui du propriétaire dès réception du préfixe. Cette réservation évite que deux lectures croisées attendent chacune le canal déjà retenu par l’autre. Le consommateur utilise la copie pour une activation. Une nouvelle lecture distante de la même version déclenche un nouvel export. À la fin de chaque flux, le coordinateur libère ses huit caches natifs et attend les accusés de libération. Les tenseurs ordinaires continuent de transiter par Python. [Mesures des trames et essais de placement](resident-kv.md)

## Ce que les expériences d’agencement ont appris

**Le coût d’une décision compte autant que son placement.** Les premiers essais ont fait choisir à Codex, puis à Luna et à `gpt-oss:20b`, une activation et un worker à la fois. Cinq tokens sur une tête demandaient déjà 40 décisions. À un appel par activation, les essais locaux ont pris 182,13 s avec Luna via Codex CLI et 52,72 s avec `gpt-oss:20b` via Ollama, chargement inclus, pour des sorties identiques. Il s’agit d’un essai par modèle. Ce résultat a motivé le choix du modèle local pour explorer le coût du pilotage. Le relevé de développement est dans `build/pilots-20261204-220520/comparison.json`. La trace de réception Codex est aussi fournie avec le dépôt. [Journal initial](../examples/traces/codex-five.json)

Avec un **horizon** H, le modèle choisit une priorité valable pour H lancements acceptés. Le coordinateur réévalue les activations admissibles à chaque lancement. Un bail H16 peut ainsi envoyer le prochain calcul sur un autre worker sans nouvel appel au modèle. Sur le bloc à deux têtes de 135 activations, H4, H8 et H16 ont demandé respectivement 34, 17 et 9 appels. Les temps médians de bout en bout sur six essais par horizon ont été de 46,20 s, 18,94 s et 11,78 s. H4 donne plus d’occasions de changer une décision. Même en différé, le temps du modèle reste une ressource consommée. Sur le scénario D amplifié à deux têtes, H4 a utilisé 25 appels de plus que H16 pour une médiane de 1,46 s de calcul cumulé économisé et 124 octets distants supplémentaires. [Résultats du bloc à deux têtes](../README.md#résultats-sur-les-cinq-tokens) · [Traces des horizons](../examples/traces/block-v02.zip)

**Une coupure ne suffit pas à justifier un rappel du modèle.** Les scénarios A à D ont isolé l’effet d’un worker quatre fois plus rapide, d’un lien dégradé et d’une coupure. Puis, sur quatre flux et deux têtes, un essai a renouvelé H16 avant l’échéance lorsque le changement de débit modifiait le meilleur couple estimé. Sur 19 anticipations, un seul worker était libre à chaque fois et le modèle a changé quatre fois le lancement immédiat. Le gain médian apparié de débit a été de +0,23 % avec une coupure et de −2,75 % avec trois. Cela explique le maintien de H16 fixe comme référence expérimentale. La question d’un rappel lorsque plusieurs destinations sont libres reste ouverte. [Scénarios A–D](heterogeneous-workers.md) · [Essais de renouvellement anticipé](batch-link.md)

**Sur le bloc résident, la fin estimée a offert le meilleur compromis mesuré.** La localité choisit le couple qui minimise les octets à recevoir d’un autre worker. La fin estimée tient aussi compte de la vitesse du worker libre et de l’attente dans la file du lien, en supposant que le débit observé se maintienne. Le pilote H16 peut choisir une de ces priorités ou privilégier une branche du bloc. Un même bail couvre les quatre flux.

| Politique | Débit avec 1 coupure | Débit avec 3 coupures | Appels par lot | Préfixes KV déplacés, 1 / 3 coupures |
|---|---:|---:|---:|---:|
| Localité | 0,05806 | 0,05602 | 0 | 0 / 0 o |
| Fin estimée | **0,10643** | **0,09946** | **0** | 148 / 152 o |
| `gpt-oss:20b` H16 | 0,08998 | 0,08420 | 57 | 484 / 484 o |

Le débit est en **tokens par seconde sur l’horloge simulée**. Les quatre flux de cinq tokens sont identiques entre politiques. Chaque témoin déterministe a été exécuté une fois par profil. Les chiffres H16 sont des médianes de trois essais par profil. Les octets de la dernière colonne comptent une traversée logique du préfixe. Les nouvelles lignes envoyées à leur propriétaire sont mesurées séparément : par exemple, même avec zéro export de préfixe, la localité a déplacé 788 octets de lignes par lot.

La fin estimée a confié **695 activations sur 900 au worker rapide**, contre 510 pour la localité. Elle a pu exploiter cet écart de capacité avec seulement 9 à 10 lectures distantes de préfixes. H16 a dépassé la localité de 50 à 55 % sur le débit médian, tout en restant environ 15 % derrière la fin estimée. Les consultations sur la RX 7900 XTX ont occupé environ 31 secondes par lot. Le modèle choisissait dans un menu de priorités déjà programmées, dont la fin estimée elle-même. L’expérience mesure donc la valeur du choix et du renouvellement d’une stratégie dans ce menu, avec le coût de la consultation. Les dix lots ont produit les mêmes 160 valeurs FP32 bit à bit, avec un écart absolu maximal de 2,874 × 10⁻⁷ face à l’oracle Python en double précision. [Résultats, dispersion et méthode](resident-h16.md) · [Dix journaux et CSV](../examples/traces/resident-h16.zip)

## Ce qu’on peut conclure, et ce qui reste ouvert

- **La liberté d’ordonnancement est effective.** Les essais déplacent réellement des calculs entre processus, inversent les propriétaires et retardent volontairement un score jusqu’à ce que sa vue soit historique. Les sorties et les intermédiaires vérifiés restent cohérents. Le découpage par événements fournit aussi le vocabulaire pour expliquer une attente : donnée absente, version attendue, owner occupé ou lien indisponible.
- **Minimiser le trafic et terminer le lot au plus tôt sont deux objectifs distincts.** Garder chaque lecture auprès du cache réduit les transferts de préfixes. L’essai des quatre têtes montre combien on peut gagner en autorisant quelques transferts vers un worker plus rapide. La fin estimée est un témoin exigeant pour évaluer un futur pilote. Ces essais ne lui confèrent aucune garantie d’optimalité globale.
- **Les chiffres caractérisent un scénario contrôlé.** Les tenseurs et les trames sont réels, comme les appels Ollama. Les deux workers utilisent le même binaire local. Pour le dernier banc, le calcul a été amplifié par 10 000 sur le worker de référence et le second modélisé quatre fois plus rapide. Le lien suit un calendrier prédéfini avec une file partagée. Les coûts par forme sont calibrés à l’avance. Les paramètres et entrées d’hôte sont réputés disponibles sur les deux workers. Le débit publié ne prédit donc pas celui d’une installation sur plusieurs machines.
- **Le prototype révèle encore deux dépendances centrales.** Python choisit quand publier les résultats et relaie les lectures distantes. Chaque cache dépend d’un propriétaire fixe. Si un processus est perdu, le lot s’arrête explicitement. La découverte de pairs, la migration et la reprise sur un réseau décentralisé restent à construire. La fenêtre borne le nombre de positions en travail, tandis que les caches, les références du journal et les résultats ordinaires peuvent croître avec la longueur du flux.
- **Le domaine numérique exploré est volontairement petit.** Les quatre flux partagent l’ordonnanceur et les poids. Leurs entrées sont fournies à l’avance et leurs opérations restent des primitives individuelles. L’exploration du batching tensoriel, de noyaux fusionnés, de longues séquences et de workers CPU/GPU réellement hétérogènes reste ouverte. De même, le modèle de pilotage est extérieur au bloc. Le bootstrap d’agents d’inférence autonomes reste un objectif ultérieur.

## Carte de lecture du code

Pour reconstruire le fonctionnement complet, suivre le même score `block.attn.h0.scores` de la définition au journal. Les points d’entrée ci-dessous évitent d’avoir à déduire l’architecture de la chronologie des expériences.

| Question | Première lecture | Ce qu’il faut suivre |
|---|---|---|
| Comment un fichier devient-il exécutable ? | [language.py](../lisa/language.py), [components.py](../lisa/components.py), [exemple](../examples/block-four.lisa) | `parse`, développement des instances, validation des règles et des formes, qualification des noms. |
| Qui peut publier, lancer et terminer ? | [kernel.py](../lisa/kernel.py), [test_kernel.py](../tests/test_kernel.py) | Dans `Runtime`, suivre `Ref` et `Job` à travers `offer → observe → dispatch → complete`, alias, fenêtre, fin et erreurs. |
| Comment démarre un essai ? | [CLI](../lisa/__main__.py), [fixture.py](../lisa/fixture.py), [driver.py](../lisa/driver.py) | `run` utilise le chemin matérialisé. `Execution` admet les entrées, pilote les processus et alimente le journal. |
| Qui possède les données ? | [resident.py](../lisa/resident.py), [workers.py](../lisa/workers.py), [worker.cpp](../native/worker.cpp) | `resident` passe par `ResidentExecution`. Suivre un ajout puis une lecture via `WorkerPool` jusqu’à `KvState` et au calcul GGML. |
| Qui décide d’un placement ? | [Pilote interactif](../examples/codex_pilot.py), [transport du modèle](../lisa/pilot_models.py), [priorités](../lisa/priority.py), [politique résidente](../lisa/resident_policy.py) | Interface JSON par ligne, adaptateurs Codex/Ollama, sélection du couple admissible et renouvellement du bail. Le workflow d’agents Codex qui aide **à développer le dépôt** est configuré séparément dans [AGENTS.md](../../AGENTS.md). |
| Comment est calculé le débit ? | [Horloge](../lisa/sim_clock.py), [simulation résidente](../lisa/resident_sim.py), [banc final](../scripts/benchmark_resident.py) | `Landscape` modélise le service du lien. `simulate_resident` programme les publications. Le script fixe calibration, politiques, calendrier et répétitions. L’ancien chemin matérialisé passe par [simulation.py](../lisa/simulation.py). |
| Comment vérifier une affirmation ? | [oracle.py](../lisa/oracle.py), [audit résident](../lisa/resident_audit.py), [tests d’intégration](../tests/test_resident_block.py) | `verify` compare les valeurs à une référence batch FP64. `replay` reconstruit les événements logiques. L’audit de campagne vérifie aussi décisions, durées et octets. |

### Un parcours reproductible, sans appel au pilote

Depuis le dossier `proto0/` sous Linux, ces commandes développent le graphe, exécutent un cas de lecture distante et vérifient séparément ses sorties et son journal. La première compilation utilise la révision GGML indiquée dans le script de construction.

```bash
python3 -m lisa inspect examples/block-four.lisa
bash scripts/build-worker.sh
python3 -m lisa resident --policy forced-remote --trace build/synthese.trace.json --results build/synthese.outputs.json
python3 -m lisa verify build/synthese.outputs.json --program examples/block-four.lisa --fixture examples/block-four-five.json
python3 -m lisa replay build/synthese.trace.json --program examples/block-four.lisa
```

Dans la trace obtenue, retrouver `demo:2:block.attn.h0.scores` dans `events` pour voir sa décision et sa publication, puis dans `resident.activations` pour examiner ses deux échanges physiques. Pour reproduire la comparaison sur lien instable, l’archive de la dernière campagne fournit déjà les réponses du modèle et leurs durées. Lors de la campagne initiale, les **133 tests** sont passés sous WSL et le rejeu hors ligne des dix lots a reproduit leur CSV octet pour octet. [Procédure d’audit de l’archive](resident-h16.md#reproduction-sous-linux)
