# Deux workers et un lien instable

L’expérience exécute les cinq tokens de `examples/block-five.json`, avec une fenêtre de deux positions et 135 activations. Deux processus GGML CPU produisent les tenseurs FP32. Une horloge virtuelle détermine à quel instant le coordinateur peut recevoir chaque résultat. Le pilote réel est `gpt-oss:20b` via Ollama en effort `low` sur la RX 7900 XTX.

## Terrains et unités

| Terrain | Vitesse de w0, w1 | Lien entre les producteurs et consommateurs |
|---|---|---|
| A | 1, 1 | Stable |
| B | 1, 4 | Stable |
| C | 1, 1 | Bon → dégradé → bon |
| D | 1, 4 | Bon → coupé → bon |

Une calibration commune mesure neuf allers-retours chauds vers w0 par primitive et par forme, puis en conserve la médiane. Elle inclut le pipe local et le calcul GGML. Pour le jeu mesuré le 5 décembre 2026, la médiane des 35 signatures est de 66,717 µs. Le temps de calcul attribué à une activation est son coût calibré multiplié par l’échelle et divisé par la vitesse du worker. Les deux processus exécutent le même binaire. Les différences de vitesse sont simulées.

Une unité de temps vaut 66,717 µs à ×1. Le lien transporte 512 octets par unité en régime bon, 4 en régime dégradé et 0 pendant une coupure. Chaque opérande distant non vide coûte une latence correspondant à 8 octets, puis sa taille FP32. Les deux directions partagent une file FIFO. La coupure conserve la progression des transferts en vol. Le rétablissement reprend au point atteint. Les opérandes locaux et ceux de l’hôte sont disponibles sans coût de réseau simulé. Le trafic physique des pipes reste compté séparément dans le rapport de chaque cas.

Sur le calendrier d’évaluation, le changement de régime a lieu après 13 unités et le rétablissement après 28. Les tests de développement utilisent aussi un calendrier à 9 et 22 unités. Les dates, les futures fins de calcul et le nom du scénario sont absents des observations du modèle. La télémétrie fournit le débit courant, les vitesses, la file, les tâches prêtes par branche et les conséquences immédiates des placements proposés.

## Ce que décide le pilote

- **Localité** minimise les octets à recevoir d’un autre worker, puis privilégie le token le plus ancien.
- **Fin estimée** choisit le couple admissible qui devrait terminer le premier si la capacité actuelle du lien se maintient. La file, la taille du message et la vitesse du worker entrent dans le calcul.
- **H4 et H16** consultent Ollama tous les quatre ou seize lancements acceptés. Le modèle peut sélectionner l’une des deux stratégies précédentes ou privilégier une branche prête du bloc, avec un placement par fin estimée. Le noyau valide chaque activation. L’objectif communiqué est le temps de fin des cinq tokens.

L’horizon porte sur la durée de la **priorité**. À chaque lancement, même en H16, le coordinateur réévalue les couples disponibles. Une priorité de fin estimée peut donc changer de worker dès la coupure. H4 donne au modèle des occasions supplémentaires de changer de stratégie ou de branche.

L’exécution **brute** mesure les conséquences de l’agencement avec un délai de décision nul sur l’horloge virtuelle. L’exécution **nette** consulte de nouveau le modèle et facture la durée réelle de chaque appel, reprises comprises. Le calcul et le lien progressent pendant l’appel. Comme dans le coordinateur de production, le placement issu de l’observation est engagé avant la publication des retours en attente. L’ordre peut donc diverger entre brut et net. Les temps virtuels excluent le démarrage des processus et la vérification des résultats.

Les témoins et les deux horizons parcourent A–D à l’échelle calibrée. Sur D, les échelles ×1 000 et ×10 000 étirent le calcul, les transferts et la panne ensemble, avec la consultation à sa durée mesurée. L’inversion du worker rapide vérifie l’effet du départage par identifiant. Le cas D ×10 000 avec w1 rapide comprend trois exécutions nettes par horizon. Les autres cellules comportent une exécution par condition.

## Comparaison à l’échelle calibrée

| Terrain | Localité | Fin estimée | H16 brut | H4 brut | H16 net | H4 net |
|---|---:|---:|---:|---:|---:|---:|
| A | 5,315 ms | 5,246 ms | 5,271 ms | 5,258 ms | 4,54 s | 20,01 s |
| B | 3,174 ms | 2,245 ms | 2,353 ms | 2,246 ms | 5,26 s | 21,32 s |
| C | 5,828 ms | 6,023 ms | 5,727 ms | 5,288 ms | 4,28 s | 19,06 s |
| D | 4,118 ms | 2,604 ms | 3,543 ms | 2,875 ms | 4,44 s | 19,42 s |

Sur B, la fin estimée confie 109 activations au worker rapide et 26 au lent. La localité leur en confie respectivement 93 et 42. Sur C, H4 obtient le meilleur temps brut de cet essai tout en transférant 572 octets, contre 400 pour la localité. Réduire les octets et terminer tôt sont deux objectifs distincts.

Les appels du modèle durent déjà plus longtemps que la totalité de l’incident de C ou D à ×1. Le pilote des exécutions nettes observe le régime bon à chaque consultation dans ces deux cas. À ×10 000, la même coupure dure 10,01 secondes, de 8,67 à 18,68 secondes. Le pilote peut y renouveler sa priorité.

## Quand le modèle rattrape-t-il la localité ?

Temps nets simulés sur D, avec w1 rapide. Les consultations sont réelles.

| Échelle | Localité | Fin estimée | H16 | H4 |
|---|---:|---:|---:|---:|
| ×1 | 0,00412 s | 0,00260 s | 4,44 s | 19,42 s |
| ×1 000 | 4,12 s | 2,60 s | 10,03 s | 21,19 s |
| ×10 000 | 41,18 s | 26,04 s | 36,85 s | 44,92 s |

À ×10 000, H16 bat la localité dans les trois essais (34,60 à 39,05 s), H4 termine en 44,21 à 48,70 s. La fin estimée reste la plus rapide. Avec **w0 rapide**, la localité bénéficie du départage des égalités en faveur de w0 et descend à 30,77 s. H16 termine à 31,77 s et H4 à 51,02 s dans cet essai inversé. La fin estimée reste à 26,04 s. Le point de croisement observé dépend donc aussi du placement initial et du départage.

![Gain net relatif à la localité sur D](heterogeneous-gain.png)

Un ratio supérieur à 1 indique un gain sur la localité. Chaque point représente une échelle effectivement testée. À ×10 000, les points des pilotes indiquent les médianes et les segments verticaux l’étendue des trois essais.

### Une décision pendant la coupure

Extrait du premier essai H4 net à ×10 000, w1 rapide. Les temps sont en secondes sur l’horloge du scénario.

| Observation | Lien vu | Priorité choisie | Activation et placement | Fin physique |
|---:|---|---|---|---:|
| 7,62 | Bon | Fin estimée | Concaténation des têtes du token 0 sur w1 | 8,50 |
| 8,98 | Coupé | Localité | Résidu du token 0 sur w1, 0 octet distant | 9,76 |
| 10,10 | Coupé | Fin estimée | SiLU de la branche gate sur w1, 0 octet distant | 10,72 |
| 19,16 | Rétabli | Fin estimée | Sortie de la tête 1 du token 1 sur w1, 8 octets distants | 19,75 |

À 8,98 s, l’ancienne priorité aurait lancé le même résidu. À 10,10 s, elle aurait lancé la projection `up` sur w1. H4 a bien changé l’ordre de deux opérations admissibles. L’effet sur la durée totale se lit dans la comparaison des exécutions complètes.

## H4 en batch

Voici les ressources consommées sur D ×10 000 avec w1 rapide. Pour H4 et H16, chaque colonne donne sa propre médiane sur trois essais nets.

| Politique | Appels | Service du pilote | Calcul cumulé des workers | Octets distants |
|---|---:|---:|---:|---:|
| Localité | 0 | 0 s | 46,66 s | 724 |
| Fin estimée | 0 | 0 s | 38,63 s | 564 |
| H16 | 9 | 5,75 s | 41,84 s | 724 |
| H4 | 34 | 20,08 s | 40,37 s | 848 |

H4 a consulté pendant la coupure 2, 5 puis 6 fois, contre 0, 1 puis 1 en H16. Les renouvellements ont changé le couple immédiatement suivant cinq fois par essai H4, contre zéro ou une fois en H16. Les 25 consultations supplémentaires ont libéré environ **1,46 seconde de calcul cumulé** en médiane et consommé **14,33 secondes supplémentaires de service du pilote**. Le trafic médian a augmenté de 124 octets. La fin estimée a obtenu un coût de calcul et un trafic plus faibles que les deux pilotes.

Pour du batch, H4 mérite un essai si une ressource rare se libère grâce à la réaffectation, ou si plusieurs inférences peuvent amortir une même consigne. Les secondes de service incluent l’aller-retour Ollama ; elles mesurent l’occupation de la chaîne de pilotage et ne donnent pas une mesure d’énergie. Un seul flux de cinq tokens a été mesuré ici. Le débit d’un lot de flux concurrents et le bénéfice d’une consigne commune demanderaient un essai en charge. La prochaine comparaison pertinente serait une priorité H16 renouvelée à la demande lors d’un changement de lien ou de charge qui modifie les placements admissibles.

## Reproduction sous Linux

Les essais pilotés nécessitent le modèle local chargé ou disponible dans Ollama. Les commandes de contrôle et d’audit utilisent uniquement les workers CPU.

```bash
bash scripts/build-worker.sh
python3 scripts/benchmark_heterogeneous.py build/hetero-new --stage controls
python3 scripts/benchmark_heterogeneous.py build/hetero-new
python3 scripts/benchmark_heterogeneous.py build/hetero-new --stage audit
```

Le banc reprend les cas déjà enregistrés et les revérifie. Chaque cas conserve le calendrier, le journal du noyau, les instants de lancement, de fin physique et de publication, les consultations, les sorties et les compteurs. L’audit rejoue les choix avec leurs durées enregistrées, recalcule indépendamment le service du lien, vérifie les sorties avec l’oracle batch et compare les 40 valeurs FP32 bit à bit. Le CSV rapporte aussi la somme des secondes de calcul par worker et des secondes d’attente de transfert par activation. Ces sommes peuvent inclure des intervalles simultanés.

Les [traces de la campagne](../examples/traces/heterogeneous-five.zip) contiennent 50 exécutions, dont 32 pilotées, 688 consultations acceptées et les relevés d’offload ROCm. Les sorties partagent la même empreinte FP32 et l’erreur absolue maximale face à l’oracle est de 1,372 × 10⁻⁷. Cette commande reproduit le CSV de la campagne depuis les traces.

```bash
python3 -m zipfile -e examples/traces/heterogeneous-five.zip build/hetero-recorded
python3 scripts/benchmark_heterogeneous.py build/hetero-recorded --stage audit
```
