---
name: manage
description: Coordonner dans LISA plusieurs nœuds déjà définis, arbitrer les ressources et mettre à jour le graphe lors d’un blocage ou d’une livraison.
---

# Suivre un sous-projet

Tenir dans le plan de travail une ligne par nœud avec prédécesseurs, propriétaire, état, preuve attendue et ressource exclusive éventuelle. Distinguer « prêt », « en cours », « bloqué » et « accepté ». À chaque événement, actualiser les seuls nœuds affectés. Le principal décide des réaffectations et répartit les places. Dans son mandat et son allocation, un spécialiste peut lancer une feuille `lisa_leaf`.

Pour une mesure GPU, le principal accorde le créneau avec périphérique, budget mémoire et condition de fin. Sérialiser les mesures concurrentes sur le même GPU, répartir les threads et la RAM des autres travaux selon les ressources visibles. Libérer le créneau après vérification de la fin du processus, y compris après un échec. La sortie est le graphe actualisé avec le prochain travail prêt ou le blocage précis.

Lorsqu’un mandat fixe des plafonds CPU et RAM sous Linux, les transmettre au [lanceur borné](../lisa-wsl-sandbox/SKILL.md). Il vérifie leur application avant de démarrer la charge. L’allocation de VRAM et l’exclusivité du GPU restent gérées par le principal.
