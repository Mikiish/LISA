---
name: delegate
description: Confier un nœud prêt du graphe LISA à un agent natif avec un mandat borné, un rôle et une propriété de fichiers explicites.
---

# Confier un livrable

Le principal consulte la [table des profils](../lisa-orchestrator/references/routing-policy.md), vérifie les sorties amont, les créneaux et l’absence de conflits sur les fichiers ou le matériel. Garder la tâche locale si sa transmission coûte plus que son exécution. Un spécialiste de niveau 1 peut confier une tâche indépendante à `lisa_leaf`, en contexte neuf, dans les places que le principal lui a attribuées. Une feuille restitue son travail directement à son parent.

Lancer le rôle sélectionné avec le [mandat commun](../lisa-orchestrator/references/task-protocol.md). À chaque délégation, associer l’identifiant réellement renvoyé au nœud et au résultat attendu. Le propriétaire conserve la main jusqu’à restitution ou réaffectation explicite. Si l’appel échoue, garder le nœud prêt ou le reprendre localement.
