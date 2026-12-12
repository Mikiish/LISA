---
name: decompose
description: Décomposer un objectif LISA en graphe de livrables lorsque des décisions, écritures ou validations dépendent les unes des autres.
---

# Découper aux frontières des livrables

Partir du résultat final et remonter aux entrées qui le rendent vérifiable. Pour chaque nœud, nommer le livrable, le critère observable, les prédécesseurs et les fichiers à écrire. Une dépendance doit identifier ce que produit son prédécesseur. Si deux tâches s’attendent mutuellement, extraire le contrat qu’elles doivent d’abord fixer.

Rendre le graphe avec ses nœuds prêts. Par exemple, après fixation des règles de priorité du DSL, l’interpréteur et les traces attendues peuvent être écrits en parallèle. Leur comparaison dépend des deux. Renvoyer le graphe au principal pour affectation.
