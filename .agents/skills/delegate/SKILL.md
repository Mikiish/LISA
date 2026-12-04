---
name: delegate
description: Confier un nœud prêt du graphe LISA à un agent natif avec un mandat borné, un rôle et une propriété de fichiers explicites.
---

# Confier un livrable

Le principal consulte la [table des profils](../lisa-orchestrator/references/routing-policy.md), vérifie les sorties amont, les créneaux et l’absence de conflits sur les fichiers ou le matériel. Garder la tâche locale si sa transmission coûte plus que son exécution. Un sous-agent propose son découpage au principal.

Lancer le rôle sélectionné avec le [mandat commun](../lisa-orchestrator/references/task-protocol.md). À chaque délégation, associer l’identifiant réellement renvoyé au nœud et au résultat attendu. Le propriétaire conserve la main jusqu’à restitution ou réaffectation explicite. Si l’appel échoue, garder le nœud prêt ou le reprendre localement.
