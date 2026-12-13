---
name: lisa-local-compute
description: Vérifier les ressources CPU, RAM et GPU AMD accessibles à LISA sous Linux, avec une sonde fonctionnelle et une mesure PyTorch ROCm.
---

# Calcul local de LISA

Depuis la racine du dépôt LISA, exécuter la sonde dans le même contexte que le calcul prévu. Le profil de confinement peut modifier la visibilité des périphériques et les ressources disponibles.

## Ubuntu natif

Pour vérifier le CPU et la RAM, la bibliothèque standard de Python suffit. La sonde alloue et vérifie 8 Mio page par page. Si PyTorch est installé, elle teste également le produit matriciel.

```bash
bash .agents/skills/lisa-local-compute/scripts/probe.sh --device cpu
```

Pour une charge GPU autorisée, vérifier le runtime et le calcul sur la carte AMD. Les modes `gpu` et `all` exigent une multiplication correcte sur un périphérique HIP.

```bash
bash .agents/skills/lisa-local-compute/scripts/probe.sh --device all
```

Le lanceur donne la priorité à `LISA_COMPUTE_PYTHON`, puis à l’environnement virtuel actif (`VIRTUAL_ENV`), à `~/venvs/lisa/bin/python` et enfin à `python3`. Utiliser l’interpréteur du champ JSON `python` pour la charge demandée. Pour un autre environnement, indiquer son interpréteur explicitement.

```bash
LISA_COMPUTE_PYTHON=python3 bash .agents/skills/lisa-local-compute/scripts/probe.sh --device cpu
```

## Pipeline confiné

Exécuter la sonde via le [lanceur Linux](../lisa-wsl-sandbox/SKILL.md) si le mandat demande le confinement. Depuis un processus déjà confiné, appeler directement la sonde.

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh bash .agents/skills/lisa-local-compute/scripts/probe.sh --device cpu
```

Pour vérifier une exigence GPU, remplacer `cpu` par `gpu` dans le même profil. Sous Ubuntu, contrôler `kfd_visible` et `render_nodes` pour voir si le processus détecte `/dev/kfd` et les nœuds de rendu de `/dev/dri`. Sous WSL, consulter `dxg_visible`. La sonde fonctionnelle confirme l’accès effectif. En cas d’échec, signaler le diagnostic au principal et conserver le profil demandé.

## Interpréter la mesure

La sonde écrit un objet JSON sur la sortie standard et propage un code d’échec si le calcul demandé échoue. Lire `memory_kib` pour la mémoire visible via `/proc/meminfo`, `logical_cpu_affinity` pour les processeurs accessibles et `gpu.total_bytes` pour la VRAM totale. Les quotas cgroup peuvent réduire le CPU et la RAM utilisables. Vérifier la VRAM libre avec `torch.cuda.mem_get_info()` avant le calcul. PyTorch ROCm utilise `device="cuda"` et expose la version HIP dans `torch.version.hip`. Avec PyTorch, elle compare tous les coefficients d’un produit de matrices FP32 contiguës de forme 512 × 512 à une référence en entiers Python. Les mêmes entrées sont utilisées sur CPU et GPU. La médiane couvre 15 multiplications après 3 passages de chauffe, avec sortie préallouée et synchronisation du GPU. Les copies entre CPU et GPU sont hors chronométrage. Pour une modification de code, comparer les deux versions de la charge réelle sur le même périphérique et dans le même profil.
