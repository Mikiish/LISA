# Quatre têtes et deux propriétaires de caches KV

Le programme `block-four.lisa` applique quatre têtes distinctes au même token normalisé. Chaque tête projette 8 composantes en 3 pour Q et K, et en 2 pour V. Les sorties de `h0, h1` et celles de `h2, h3` peuvent se réunir indépendamment. La concaténation finale de largeur 8 alimente la projection de sortie, puis le bloc résiduel et son MLP de largeur 12. Il y a 45 opérations numériques par token. Les alias `next(t)` sont résolus dans le noyau.

À l'ouverture d'un flux, `w0` reçoit les caches de `h0` et `h2`, et `w1` ceux de `h1` et `h3`. L'option `--mirrored` inverse cette affectation. Le chemin complet de l'instance et le nom du flux identifient la tête. Une projection peut s'exécuter sur l'autre worker. Pour K et V, seule sa nouvelle ligne est envoyée au propriétaire pour ajout. Les deux caches progressent indépendamment.

Le processus C++ conserve les lignes dans un tampon FP32 par cache. Une référence identifie le propriétaire, sa session, le cache, sa génération et la longueur visible. L'ajout renvoie un accusé contenant la nouvelle longueur, la largeur et la génération. Une lecture locale donne à GGML une vue du préfixe demandé. Pour une lecture distante, le coordinateur réserve les deux canaux ensemble, récupère ce préfixe auprès du propriétaire et l'envoie avec l'autre opérande au worker de calcul. Le propriétaire redevient disponible dès la réponse à l'export. Le consommateur utilise la copie pour une seule activation. La fin du flux entraîne la libération des deux caches de chaque tête.

## Reproduire les essais sous Linux

```bash
bash scripts/build-worker.sh
python3 -m lisa resident --policy route-query --trace build/local.json --results build/local.out.json
python3 -m lisa resident --policy forced-remote --trace build/distant.json --results build/distant.out.json
python3 -m lisa verify build/distant.out.json --program examples/block-four.lisa --fixture examples/block-four-five.json

python3 -m lisa resident --policy historical --four-streams --trace build/lot.json --results build/lot.out.json
python3 -m lisa verify build/lot.out.json --program examples/block-four.lisa --fixture examples/block-four-five.json --four-streams
python3 -m lisa replay build/lot.json --program examples/block-four.lisa
```

Le mode `split` place les opérations des têtes chez leurs propriétaires. Les modes `route-query` et `forced-remote` font produire Q de la tête 0 au token 2 chez l'autre worker et attendent pour ce score que les deux placements soient disponibles. Le premier calcule les scores chez le propriétaire de K. Le second calcule les mêmes scores chez le producteur de Q. Le mode `free` alterne les workers admissibles et sérialise ses lancements pour fournir un témoin reproductible. Les modes `crossed` et `historical` exercent respectivement des demandes réciproques et la lecture d'une version antérieure après un nouvel ajout. `--four-streams` lance quatre rotations des mêmes tokens, avec une fenêtre d'admission par flux.

## Lire la trace

Le journal logique `events` conserve l'ordre des événements pour le rejeu. La section `resident` enregistre les transferts issus des trames réellement envoyées et reçues. Chaque activation conserve ses échanges dans `legs`. Les échanges de contrôle figurent dans `control_legs`. Dans chaque direction, `kv_bytes` désigne la charge FP32 des caches (lignes ajoutées ou préfixes exportés et relayés), `tensor_bytes` les autres opérandes et résultats, et `header_bytes` le reste de la trame, préfixe de longueur compris. Une projection ordinaire revient à Python par le pipe même si sa prochaine utilisation est sur le même worker. Les observations et le journal de transport contiennent les formes, les emplacements et les volumes. Les valeurs numériques figurent dans le fichier de résultats.

## Mesures du jalon

Pour le score de `h0` au token 2, Q provient de `w1` dans les deux essais. Le noyau compte les 12 octets de Q comme transfert logique entre workers uniquement si le calcul part sur `w0`. Sur les pipes, Python fournit le vecteur Q de 12 octets et reçoit les trois scores de 12 octets dans les deux placements. Le tableau compte tous les échanges nécessaires à cette seule activation, depuis le choix du placement jusqu'au résultat.

| Placement du score | Préfixe K vers Python | Préfixe K vers le calcul | Q et scores | En-têtes et contrôle | Total physique |
|---|---:|---:|---:|---:|---:|
| Chez `w0`, propriétaire de K | 0 o | 0 o | 24 o | 60 o | 84 o |
| Chez `w1`, producteur de Q | 36 o | 36 o | 24 o | 104 o | 200 o |

| Essai | Activations | Échanges requête/réponse | Préfixes exportés vers Python |
|---|---:|---:|---:|
| Têtes chez leur propriétaire | 225 | 241 | 0 o |
| Q déplacée vers le cache | 225 | 241 | 0 o |
| K déplacé vers Q | 225 | 242 | 36 o |
| Propriétaires inversés, K déplacé | 225 | 242 | 36 o |
| Placement libre déterministe | 225 | 261 | 600 o |
| Deux lectures croisées | 225 | 243 | 72 o |
| Quatre flux avec lecture historique | 900 | 968 | 144 o |

Chaque essai mono-flux a produit les mêmes 40 valeurs FP32 bit à bit. Sur quatre flux, l'écart maximal des 160 valeurs de sortie avec l'oracle batch FP64 atteint **2,88 × 10⁻⁷** (borne arrondie vers le haut). Chaque lecture historique de K a transmis trois lignes alors que le propriétaire en conservait déjà quatre. Les 32 caches ont reçu un accusé de libération. Les sept journaux logiques ont été rejoués. L'archive contient les journaux, les sorties et le récapitulatif des compteurs. [Traces de réception](../examples/traces/resident-four.zip)

Le calcul s'effectue dans deux processus GGML CPU locaux sous Linux. Une perte de processus termine le lot qui utilise cette paire. Les trames complètes sont limitées par le protocole à une charge de 32 Mio, y compris les opérandes envoyés ensemble. Une rupture pendant un échange peut laisser une entrée sans décompte final. H16 reste la référence pour la prochaine campagne de pilotage sur cette charge.
