# Routage des spécialistes

La table guide le principal pour le niveau 1. Au niveau 2, le spécialiste utilise exclusivement `lisa_leaf` (Sol High). Les noms correspondent aux fichiers de `.codex/agents/`. Astra et Sol désignent respectivement `gpt-6.2-astra` et `gpt-6.2-sol`.

| Travail | Profil initial | Modèle et effort | Escalade |
|---|---|---|---|
| Architecture générale | `lisa_architect` | Astra High | `lisa_deep_analysis` · Astra Max |
| Conception du DSL événementiel | `lisa_dsl` | Astra High | — |
| Recherche mathématique | `lisa_math` | Astra High | `lisa_deep_analysis` · Astra Max |
| Implémentation de primitives de calcul | `lisa_primitives` | Sol High | — |
| Développement d’API | `lisa_api` | Sol Medium | `lisa_api_high` · Sol High |
| Tests unitaires et documentation | `lisa_quality` | Sol Medium | — |
| Optimisation tensorielle | `lisa_tensor` | Astra High | — |
| Débogage de concurrence complexe | `lisa_concurrency` | Astra High | `lisa_deep_analysis` · Astra Max |
| Refactorisation courante | `lisa_refactor` | Sol High | — |
| Conception de protocoles distribués | `lisa_protocol` | Astra High | `lisa_deep_analysis` · Astra Max |
| Revue indépendante critique | `lisa_reviewer` | Astra High | — |

Utiliser Max sur une question délimitée lorsqu’un invariant décisif reste ouvert, que deux modèles de panne conduisent à des conclusions incompatibles, ou qu’une preuve résiste aux approches déjà examinées. Si cette difficulté est établie dès le départ, appeler directement le profil Max. Indiquer le domaine d’origine dans son mandat. Pour une API, choisir High dès que la compatibilité des appelants, une migration ou plusieurs contrats en interaction exigent une analyse conjointe.
