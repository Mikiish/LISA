---
name: lisa-orchestrator
description: Organiser les travaux non triviaux de LISA en recherche mathématique, architecture, DSL, primitives, API, tenseurs, concurrence et protocoles distribués. Choisir les spécialistes, coordonner les dépendances et obtenir une revue indépendante des changements critiques.
---

# Orchestrer un travail dans LISA

Le principal porte la décision et l’intégration. Garder une tâche locale si un seul intervenant peut la terminer efficacement. Pour une tâche divisible, construire dans le plan de travail un graphe acyclique aussi petit que possible. Identifier pour chaque nœud le livrable consommé par ses successeurs. Une ambiguïté qui change le contrat devient un nœud de décision en amont.

## Distribuer le travail

1. Rédiger un mandat par nœud délégué avec le [protocole commun](references/task-protocol.md). Choisir le profil dans la [table de routage](references/routing-policy.md).
2. Lancer simultanément les nœuds prêts dont les entrées sont acquises et les écritures disjointes, dans la limite configurée et celle du client. Deux lectures peuvent se chevaucher. Si une lecture exige une version finale ou si deux écritures visent le même fichier, ajouter une dépendance ou confier le travail à un seul auteur.
3. Utiliser le rôle personnalisé natif avec un contexte neuf et les entrées explicites du mandat. Si le client expose seulement les paramètres de modèle et d’effort, lire la fiche TOML choisie, transmettre ses instructions et le mandat, puis utiliser explicitement ses deux réglages dans un nouveau contexte. Signaler ce repli. Si aucun mécanisme ne permet le réglage voulu, indiquer l’écart et poursuivre les nœuds réalisables. Réserver toute nouvelle délégation au principal.
4. À chaque résultat, vérifier les critères, libérer les successeurs et ajuster les dépendances. Une hypothèse réfutée peut invalider un nœud déjà terminé. Pour une escalade, passer au profil supérieur le point bloquant, les tentatives et les pièces utiles. Libérer le premier créneau avant de relancer. Fermer les agents terminés lorsque le client le permet.

## Revoir et intégrer

Une décision qui change la sémantique du DSL, un contrat public, un invariant de sûreté ou de progression, ou la correction numérique d’une primitive est critique. Appliquer aussi ce jugement aux changements dont une erreur toucherait plusieurs composants.

Faire examiner le design critique avant les travaux qui en dépendent. Faire examiner les modifications critiques sur leur version intégrée, y compris si le principal les a écrites. Ouvrir un contexte de revue neuf avec `lisa_reviewer`, distinct des auteurs. Fournir l’objectif, les exigences, les fichiers ou le diff exact et les vérifications disponibles. Le relecteur travaille en lecture seule et rend un verdict motivé. Le principal fait corriger les blocages, relance les vérifications pertinentes et soumet la version corrigée à une nouvelle lecture indépendante. Tant que la revue manque ou qu’un blocage subsiste, présenter le résultat comme en attente de validation.

Exemple pour une primitive de réduction : une fois le contrat numérique établi, l’implémentation et l’écriture des tests de référence peuvent avancer en parallèle dans deux fichiers distincts. L’exécution des tests sur la primitive et la revue du résultat dépendent des deux livrables.
