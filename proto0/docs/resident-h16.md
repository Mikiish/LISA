# Pilotage H16 du bloc à quatre têtes

Quatre flux de cinq tokens, chacun avec une fenêtre de deux positions, partagent deux workers GGML CPU. Les flux utilisent quatre rotations des mêmes entrées. Pour chaque flux, w0 possède les caches de h0 et h2, et w1 ceux de h1 et h3. Le lot comporte 900 activations et se termine après la libération des 32 caches. [Programme](../examples/block-four.lisa) · [Données](../examples/block-four-five.json)

## Conditions de comparaison

Le scénario D reprend le débit nominal de 767,42 octets/s et les coupures de la campagne à deux têtes. Une coupure commence à 8,67 s et se termine à 18,68 s. La variante à trois coupures ajoute les intervalles 35,36–45,37 s et 62,05–72,05 s. Le lien bidirectionnel ne sert qu'un transfert à la fois et garde les transferts en file pendant les coupures. Chaque opérande distant non vide ajoute une latence équivalente à huit octets de service. Les entrées initiales et les paramètres sont supposés disponibles sur les deux workers. [Profil historique](batch-link.md)

Les processus calculent réellement les tenseurs FP32. L'horloge du scénario fixe le moment où le noyau peut utiliser un résultat. Le coût de chaque opération dépend de sa forme concrète. Il provient de la médiane de neuf allers-retours natifs après échauffement, mesurés sur le nouveau bloc. Le calcul est amplifié par 10 000 sur w0, et w1 est modélisé quatre fois plus rapide. La calibration du calcul et le calendrier de lien restent identiques pour les trois politiques. Les commandes de création et de libération des caches sont comptées sur les pipes et ont une durée simulée nulle.

La **localité** choisit le couple activation/worker qui demande le moins d'octets distants. La **fin estimée** minimise la durée calculée avec la vitesse du worker libre, la file du lien et son débit observé. Les décisions voient le régime courant du lien. Seule l'horloge qui exécute les décisions connaît les dates des prochaines coupures.

**H16 fixe** utilise un seul bail pour les quatre flux. À chaque renouvellement, le modèle reçoit des métadonnées sur les placements disponibles, les octets à transférer et les délais estimés. Il choisit la localité, la fin estimée, une tête particulière ou les opérations partagées. Cette priorité s'applique aux 16 prochains lancements acceptés. Une consultation suspend les décisions du coordinateur et le travail déjà lancé peut progresser. La durée réelle de toutes les tentatives de décision est facturée sur l'horloge du scénario. L'appel de préchauffage est exclu. Lors de la campagne publiée, le pilote sous WSL interrogeait le service Ollama de Windows qui exécutait `gpt-oss:20b` sur la RX 7900 XTX.

Pour une lecture distante, le coordinateur réserve les deux canaux. Le modèle garde le propriétaire occupé jusqu'à la livraison du préfixe puis le libère pendant le calcul du consommateur. Le réseau simulé facture une traversée. Sur les pipes réels, la trace compte séparément le préfixe qui arrive chez Python et sa retransmission. Une projection K ou V réalisée sur le worker opposé envoie une seule nouvelle ligne au propriétaire pour ajout. Ces lignes sont comptabilisées séparément des lectures de préfixes.

## Résultats

La fin estimée a obtenu le meilleur débit sur les deux profils. Le tableau donne les mesures par lot de 20 tokens. Les témoins déterministes sont exécutés une fois par profil. Pour H16, chaque colonne donne sa médiane sur trois exécutions. Le débit est calculé jusqu'à la fin du lot sur l'horloge simulée, en incluant le temps réel du pilote.

| Coupures | Politique | Débit (tokens/s) | Appels | Lectures distantes de préfixe | Préfixes K+V transférés | Nouvelles lignes K+V transférées |
|---|---|---:|---:|---:|---:|---:|
| 1 | Localité | 0,05806 | 0 | 0 | 0 o | 788 o |
| 1 | Fin estimée | 0,10643 | 0 | 10 | 148 o | 808 o |
| 1 | gpt-oss H16 | 0,08998 | 57 | 22 | 484 o | 804 o |
| 3 | Localité | 0,05602 | 0 | 0 | 0 o | 788 o |
| 3 | Fin estimée | 0,09946 | 0 | 9 | 152 o | 808 o |
| 3 | gpt-oss H16 | 0,08420 | 57 | 19 | 484 o | 800 o |

Le débit médian H16 dépasse celui de la localité de 55,0 % avec une coupure et de 50,3 % avec trois. La fin estimée confie 695 opérations sur 900 au worker rapide dans chaque profil, contre 510 pour la localité. Elle obtient ce placement en déplaçant peu de préfixes. Les transferts sur les deux pipes représentent 296 et 304 octets de préfixes par lot pour la fin estimée, et 968 octets médians pour H16. Les en-têtes et les lignes d'ajout sont exclus de ces volumes de préfixes.

| Profil H16 | Débits observés (tokens/s) | Volume logique des préfixes par lot | Temps médian de consultation par lot |
|---|---:|---:|---:|
| Une coupure | 0,08719–0,09097 | 288–596 o | 30,56 s |
| Trois coupures | 0,07986–0,08507 | 260–568 o | 31,64 s |

Chacun des six lots H16 a consommé 57 appels pour 900 lancements, dont un dernier bail utilisé pour quatre activations. Les 342 réponses de décision ont été acceptées. Chaque essai H16 est resté en dessous de la fin estimée pour le débit et a transféré davantage de préfixes KV. Les dix lots ont produit les mêmes 160 valeurs FP32 bit à bit, avec un écart absolu maximal de 2,874 × 10⁻⁷ face à l'oracle. Le rejeu hors ligne vérifie les choix effectifs, les durées, les compteurs des trames et la libération des caches. [Archive des dix lots, décisions et CSV](../examples/traces/resident-h16.zip)

## Reproduction sous Linux

Sous Ubuntu, les essais pilotés utilisent Ollama sur `127.0.0.1:11434`. Le préchauffage vérifie que le modèle réside entièrement en VRAM. Les étapes `controls` et `audit` fonctionnent sans Ollama.

```bash
bash scripts/build-worker.sh
python3 scripts/benchmark_resident.py build/resident-new --stage controls
python3 scripts/benchmark_resident.py build/resident-new
python3 scripts/benchmark_resident.py build/resident-new --stage audit
```

Le répertoire conserve la calibration et chaque lot terminé. Le CSV donne les mesures par essai, y compris les décomptes K et V séparés, les deux directions physiques et le temps de consultation. Pour vérifier exactement les mesures publiées, extraire l'archive dans un répertoire vide puis lancer son audit.

```bash
python3 -m zipfile -e examples/traces/resident-h16.zip build/resident-recorded
python3 scripts/benchmark_resident.py build/resident-recorded --stage audit
```
