# Échanger entre agents LISA

Dans le mandat de deux tâches qui coopèrent, le principal fournit les identifiants canoniques des pairs dès qu’ils sont connus, l’interface à convenir et le propriétaire de la décision. Les agents peuvent ensuite communiquer directement sur cette interface. Une question adressée à un pair ne crée aucun sous-agent.

| Situation | Action |
|---|---|
| Le destinataire travaille encore | Utiliser l’outil natif de message à un agent existant, par exemple `send_message`. Adresser le chemin canonique exact renvoyé par Codex. |
| L’outil manque ou le destinataire est inactif | Demander au principal de relayer la question et la réponse ou de réactiver le spécialiste. Un envoi seul ne réveille pas un agent inactif. |
| L’information change un contrat, une dépendance ou un budget | Transmettre au principal l’accord proposé et ses conséquences. Attendre son arbitrage avant de changer de propriétaire, de périmètre ou de créneau matériel. |

Un échange donne le nœud concerné, la version de l’interface, la question et l’action attendue. Le destinataire répond par une reformulation ou une preuve. Un accusé de livraison de l’outil indique seulement que le message a été acheminé. Tant qu’un accord manque, poursuivre les travaux indépendants. Si les deux tâches s’attendent, le principal extrait la décision bloquante et désigne son propriétaire.

Par exemple, l’auteur du lanceur Linux transmet sa convention d’arguments à l’auteur de la sonde matérielle. Ce dernier l’essaie et renvoie la commande et son code de sortie. Chacun modifie uniquement ses propres fichiers.
