# H16 et renouvellement anticipé sur quatre flux

Quatre flux de cinq tokens débutent ensemble, avec les mêmes poids et des caches privés. Le premier reçoit les cinq tokens de référence dans leur ordre d’origine, les suivants après une rotation de une, deux ou trois positions. Chaque flux dispose d’une fenêtre de deux positions. Les 540 activations du lot se partagent les mêmes deux workers et un seul bail de pilotage. Les 20 sorties représentent 160 valeurs FP32.

Les processus GGML CPU exécutent les opérations. L’horloge du scénario fixe la disponibilité des résultats et le coût de traversée du lien. Le worker w1 est quatre fois plus rapide que w0 dans ce modèle. La calibration est celle de la [campagne mono-flux](heterogeneous-workers.md), à l’échelle ×10 000. Sur D, le lien s’interrompt à 8,67 s et revient à 18,68 s. B reprend les mêmes vitesses avec un lien stable. Chaque essai piloté interroge réellement `gpt-oss:20b` sur la RX 7900 XTX, avec le modèle préchauffé et son temps de réponse facturé sur l’horloge simulée.

## Règle de renouvellement

Le pilote fixe renouvelle sa priorité au bout de 16 dispatches acceptés, quel que soit le flux. Le pilote adaptatif suit la même règle. Entre deux échéances, quand le débit diffère de celui observé à la dernière consultation, le coordinateur classe deux fois les couples admissibles par fin estimée. Il utilise les mêmes tâches, workers libres, coûts de calcul et octets en file, en faisant varier uniquement le débit et la latence qui en dépend.

Si chaque hypothèse fournit un gagnant de durée finie et que le couple gagnant change, le coordinateur consulte le modèle et repart pour 16 dispatches. Tant que le nouveau débit donne le même gagnant, le bail continue. Une échéance normale et un changement de lien au même instant donnent une seule consultation. La réponse du modèle reste libre : celui-ci peut conserver sa priorité ou choisir un autre lancement que le témoin de fin estimée.

La comparaison a lieu quand il y a une activation à lancer et un worker libre. Une coupure entièrement traversée entre deux observations laisse donc le bail en cours si le débit est déjà revenu à sa valeur de référence. Les deux pilotes reçoivent le même format de requête et le même objectif de fin de lot.

Le journal conserve les deux placements prédits, le nombre de dispatches restants et la décision effective du pilote. Cela permet de distinguer un changement de destination d’un réordonnancement de deux tâches prêtes sur le même worker. L’audit recalcule chaque déclenchement et chaque absence de déclenchement à partir du journal, puis rejoue les choix avec leurs durées mesurées.

## Mesure

Le débit est le nombre de tokens terminés sur tous les flux (20) divisé par le temps simulé jusqu’à la fin du lot, caches finaux compris. Un appel refusé compte dans le coût du pilote. Un renouvellement anticipé peut décaler ou remplacer une échéance ultérieure. Le rapport distingue donc le nombre d’anticipations et le nombre total d’appels.

Les deux pilotes alternent leur ordre de passage sur six paires en D. En B, une paire vérifie le comportement sur lien stable. Après trois essais adaptatifs sans anticipation sur D, un second profil a été ajouté pour tester une instabilité plus fréquente. Ses trois coupures commencent à 8,67, 35,36 et 62,05 s, durent chacune 10,01 s et suivent un calendrier fixé avant les quatre nouvelles paires. Les résultats des deux profils sont présentés séparément. La politique de fin estimée est déterministe et s’exécute une fois par profil. Le CSV donne aussi le temps pendant lequel les deux workers calculent simultanément pour des flux différents sur l’horloge du scénario.

## Débit et consultations mesurés

Chaque cellule donne le débit médian du lot en tokens/s, puis le nombre d’appels au pilote par lot. Les deux témoins pilotés sur lien stable n’ont été exécutés qu’une fois chacun.

| État du lien | Fin estimée | H16 fixe | H16 avec renouvellement anticipé |
|---|---:|---:|---:|
| Stable | 0,2485 · 0 appel | 0,1987 · 34 | 0,2062 · 34 |
| Une coupure | 0,2429 · 0 appel | 0,2035 · 34 | 0,2044 · 34–35 |
| Trois coupures | 0,2170 · 0 appel | 0,1952 · 34 | 0,1893 · 35–36 |

| Profil | Débits H16 fixes observés | Débits adaptatifs observés | Variation relative appariée de l’adaptatif |
|---|---:|---:|---:|
| Une coupure, six paires | 0,1947–0,2044 | 0,1979–0,2063 | médiane +0,23 %, de −2,99 % à +5,49 % |
| Trois coupures, quatre paires | 0,1931–0,2057 | 0,1719–0,2044 | médiane −2,75 %, de −16,43 % à +5,18 % |

La variation appariée est calculée dans chaque paire avant de prendre la médiane. Sur lien stable, chaque pilote consulte le modèle indépendamment de l’autre. Les réponses et leurs durées peuvent varier entre les deux essais. Les débits diffèrent de 3,76 % malgré des règles de placement et de renouvellement identiques sur ce profil. Les écarts sur les profils instables sont des mesures de bout en bout avec cette variabilité.

Sur le profil à une coupure, les quatre anticipations ont changé une fois le prochain lancement par rapport à la priorité précédente. Sur le profil à trois coupures, les quinze anticipations l’ont changé trois fois. À chacune des **19 anticipations**, un seul worker était libre. Le changement de préférence portait donc sur l’activation à lui confier. Les 11 lots adaptatifs ont utilisé **383 appels** contre **374** pour les 11 lots H16 fixes. Une partie des anticipations a déplacé l’échéance suivante sans ajouter d’appel au total du lot.

La fin estimée a obtenu le meilleur débit sur chaque profil. H16 fixe reste le point de comparaison avec modèle. Cette expérience ne met pas en évidence de gain de débit reproductible lié aux rappels anticipés.

## Un renouvellement au rétablissement du lien

Lors de la cinquième répétition à une coupure, le lien est rétabli quand le coordinateur reprend une décision à 18,82 s. Il reste 15 dispatches au bail. Sur la même frontière, la fin estimée sous l’ancien débit privilégie le préfixe des valeurs de la tête 1 du flux 1. Sous le débit rétabli, elle privilégie le préfixe des clés de la tête 0 du flux 0. Les deux calculs désignent w1.

Le pilote abandonne alors la priorité donnée à la tête 1 et choisit la fin estimée. Le lancement effectif passe du préfixe des clés de la tête 1 au préfixe des clés de la tête 0 du flux 0, sur w1. C’est le seul des quatre appels anticipés du profil à une coupure où la nouvelle consigne a changé le prochain lancement.

## Reproduction sous Linux

Le lot reprend les coûts de la campagne mono-flux pour reproduire son horloge simulée. Dans `calibration.json`, `worker_sha256` identifie le binaire de calibration et `execution_worker_sha256` celui qui exécute le lot. Pour changer de binaire en cours de campagne, démarrer dans un nouveau répertoire. L’audit des archives antérieures utilise l’empreinte unique d’origine et compare les sorties FP32 bit à bit.

```bash
bash scripts/build-worker.sh
python3 scripts/benchmark_heterogeneous.py build/batch-new --batch --stage controls
python3 scripts/benchmark_heterogeneous.py build/batch-new --batch
python3 scripts/benchmark_heterogeneous.py build/batch-new --batch --stage audit
```

Les [traces et le CSV du lot](../examples/traces/batch-link-five.zip) contiennent 25 exécutions, 13 500 dispatches et 757 appels de décision, tous acceptés. Chaque exécution produit les mêmes 160 valeurs FP32, avec une erreur absolue maximale de 3,28 × 10⁻⁷ face à l’oracle. Le rejeu depuis l’archive vérifie les sorties, les décisions et les chronologies, puis reproduit le CSV octet pour octet.

```bash
python3 -m zipfile -e examples/traces/batch-link-five.zip build/batch-recorded
python3 scripts/benchmark_heterogeneous.py build/batch-recorded --batch --stage audit
```
