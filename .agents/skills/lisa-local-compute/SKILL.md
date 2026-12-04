---
name: lisa-local-compute
description: Vérifier et utiliser les ressources CPU, RAM et GPU AMD de LISA sous WSL2, avec sonde fonctionnelle et mesure PyTorch ROCm dans le contexte d’exécution autorisé.
---

# Calcul local de LISA

Exécuter la sonde depuis la racine du dépôt **dans le même contexte que le calcul prévu**. Le résultat décrit les ressources que le processus peut utiliser. Une carte présente sous Windows peut être invisible dans un profil confiné.

## Pipeline confiné

Depuis PowerShell à la racine de LISA, tester le CPU et la RAM avec le lanceur du dépôt.

```powershell
& .\.agents\skills\lisa-wsl-sandbox\scripts\run.ps1 bash .agents/skills/lisa-local-compute/scripts/probe.sh --device cpu
```

Depuis WSL, la commande équivalente est la suivante.

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh bash .agents/skills/lisa-local-compute/scripts/probe.sh --device cpu
```

Si l’on se trouve déjà dans le contexte confiné prévu, appeler directement `bash .agents/skills/lisa-local-compute/scripts/probe.sh --device cpu` dans ce contexte. Pour vérifier une exigence GPU, remplacer `cpu` par `gpu` et conserver le même lanceur. Sous le profil local `:workspace` testé, `/dev/dxg` est masqué et cette commande retourne 1. Rapporter l’indisponibilité au principal et conserver le profil demandé. Si le mandat permet le CPU, sélectionner explicitement le backend CPU et signaler ce choix.

## Calcul GPU dans un terminal WSL autorisé

Pour un mandat qui prévoit explicitement le calcul GPU **en WSL direct**, utiliser un terminal Ubuntu déjà autorisé pour cette exécution. Depuis la racine de LISA dans ce terminal, vérifier le runtime, le périphérique et sa précision.

```bash
bash .agents/skills/lisa-local-compute/scripts/probe.sh --device all
```

Le lanceur réutilise `~/.cache/quantification-llm/rocm/bin/python` lorsqu’il existe. La variable WSL `LISA_COMPUTE_PYTHON` accepte le chemin d’un autre interpréteur installé. À défaut du runtime local, le lanceur essaie `python3`. En mode CPU, la bibliothèque standard suffit pour allouer et vérifier 8 Mio page par page. En mode `gpu` ou `all`, le succès exige un résultat vérifié sur une carte HIP.

Utiliser l’interpréteur indiqué par le champ JSON `python` pour la charge demandée. Dans ce runtime ROCm, PyTorch cible le GPU avec `device="cuda"` et expose la version HIP dans `torch.version.hip`. Vérifier que les opérandes et le résultat résident sur le périphérique demandé. Pour dimensionner un calcul, lire `vm_memory_kib` pour la mémoire de la VM, `logical_cpu_affinity` pour les processeurs accessibles, et `torch.cuda.mem_get_info()` pour la VRAM libre au moment du lancement. Un budget de tâche ou une limite cgroup peut réduire les ressources utilisables.

## Interpréter la mesure

La sonde écrit un objet JSON sur la sortie standard et propage un code d’échec si le calcul demandé échoue. Elle distingue la RAM de la VM et la VRAM totale exposée par HIP (`gpu.total_bytes`). Avec PyTorch, elle compare tous les coefficients d’un produit de matrices FP32 contiguës de forme 512 × 512 à une référence en entiers Python. Les mêmes entrées sont utilisées sur CPU et GPU. La médiane couvre 15 multiplications après 3 passages de chauffe, avec sortie préallouée et synchronisation du GPU. Les copies entre CPU et GPU sont hors chronométrage. Pour une modification de code, comparer les deux versions de la charge réelle sur le même périphérique et dans le même profil.
