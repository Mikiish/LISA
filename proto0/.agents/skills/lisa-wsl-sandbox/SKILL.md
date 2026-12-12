---
name: lisa-wsl-sandbox
description: Exécuter les commandes et tests LISA dans le sandbox Codex sous Ubuntu natif ou WSL2. Vérifier le confinement et imposer des plafonds CPU et RAM sous Linux.
---

# Exécuter une commande LISA sous Linux

Depuis un terminal Ubuntu dans le dossier `proto0/`, lancer la commande avec Bash. Le répertoire du lanceur conserve son nom historique pour les scripts existants.

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh git status --short
```

Passer l’exécutable et chaque argument séparément, avec les guillemets habituels du terminal pour les chemins contenant des espaces. Le lanceur déduit le répertoire de travail de son propre emplacement et renvoie le code de sortie de la commande. Pour étendre un glob, faire une redirection ou utiliser un pipeline dans le sandbox, passer la commande complète comme argument à `bash -c`.

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh \
  bash -c 'printf "%s\n" "$1" > "$2"' lisa 'un argument' 'sortie de test.txt'
```

Le lanceur utilise le profil intégré `:workspace` de `codex sandbox`. Il faut un exécutable Codex Linux dans `~/.local/bin` ou le `PATH`. Préparer les dépendances avant les tests, car ce profil bloque le réseau. Pour vérifier l’accès aux périphériques AMD dans ce contexte, utiliser la [sonde de calcul local de LISA](../lisa-local-compute/SKILL.md).

Ce profil convient aux mandats autorisant les écritures dans le checkout. Conserver toute restriction plus stricte du contexte appelant. Le principal coordonne la répartition des ressources entre les tâches.

Le contrôle suivant vérifie la lecture et l’écriture dans le dépôt, le refus d’une écriture externe, les arguments avec espaces et le code de sortie. Le refus de la commande `touch` est attendu.

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/check.sh
```

## Imposer un budget CPU et RAM à une commande

Ajouter `--budget CPU-PERCENT MEMORY-MIB` avant la commande dans le lanceur.

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh --budget 75 256 python3 outil.py 'fichier de test.txt'
```

Utiliser des entiers positifs. Le CPU se mesure en pourcentage d’un processeur logique. `200` autorise l’équivalent de deux processeurs logiques sur chaque période de quota. La RAM comptabilisée par le cgroup se mesure en Mio. Le cgroup v2 applique les deux plafonds à l’ensemble du sandbox et de ses descendants. La consommation de Codex compte dans le budget. Une limite mémoire atteinte peut entraîner l’arrêt de la charge.

Le mode borné requiert le gestionnaire systemd utilisateur et les contrôleurs `cpu` et `memory`. Il utilise une unité transitoire et vérifie `cpu.max` et `memory.max` depuis le sandbox avant de lancer la commande. Le lancement échoue si les limites sont indisponibles ou si l’unité ferait sortir la charge d’un cgroup appelant déjà borné en CPU ou en RAM. Le mode standard hérite du cgroup du terminal. La VRAM relève de la coordination du principal.

## Compatibilité WSL2

Sous WSL2, les commandes Bash restent identiques. Depuis PowerShell 7.3 ou ultérieur, utiliser le relais vers la distribution WSL par défaut.

```powershell
& .\.agents\skills\lisa-wsl-sandbox\scripts\run.ps1 git status --short
```
