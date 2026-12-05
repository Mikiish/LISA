# Mandat d’un sous-agent

Le parent renseigne ces champs dans le message de délégation et indique le niveau et les places disponibles pour des feuilles. Une ligne suffit pour un champ simple.

| Champ | Information à transmettre |
|---|---|
| Identifiant et objectif | Nom court du nœud et résultat à obtenir. |
| Entrées | Fichiers, révision, contrat ou résultats amont nécessaires. |
| Dépendances | Identifiants des prédécesseurs et livrables acceptés, ou « aucune ». |
| Propriété des fichiers | Liste des fichiers que l’agent peut écrire, y compris les créations. Indiquer « lecture seule » pour une analyse ou une revue. |
| Contraintes | Invariants, compatibilité, hypothèses et limites du mandat. |
| Critères d’acceptation | Propriétés observables, preuve, tests ou mesures attendus. |
| Sorties attendues | Décision argumentée, patch, rapport de mesures ou verdict, selon le nœud. |

Le sous-agent renvoie l’identifiant, l’état (terminé, partiel ou bloqué), le livrable et les chemins touchés. Relier chaque critère à une preuve, une commande et son résultat ou une limite explicite. Signaler tout fichier ou décision supplémentaire nécessaire au principal avant d’étendre le mandat.

Si une tâche consomme une ressource partagée, préciser le mode d’exécution, le périphérique, le budget CPU/RAM/VRAM pertinent et le signal de libération. Pour une coopération entre pairs, fournir leurs identifiants, la question d’interface et le décideur. Un changement de responsabilité revient au principal.
