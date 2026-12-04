---
name: lisa-wsl-sandbox
description: Exécuter les commandes de développement et les tests de LISA dans le sandbox Linux de Codex sous WSL2, depuis PowerShell ou le terminal WSL de VS Code. Utiliser aussi pour vérifier le confinement d’un checkout.
---

# Exécuter une commande LISA sous WSL

Depuis la racine du dépôt, utiliser le lanceur correspondant au terminal.

```powershell
& .\.agents\skills\lisa-wsl-sandbox\scripts\run.ps1 git status --short
```

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh git status --short
```

Passer l’exécutable et chaque argument séparément, avec les guillemets habituels du terminal pour les chemins contenant des espaces. Le lanceur déduit le répertoire de travail de son propre emplacement et renvoie le code de sortie de la commande. Pour étendre un glob, faire une redirection ou utiliser un pipeline dans le sandbox, passer la commande complète comme argument à `bash -c`.

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh \
  bash -c 'printf "%s\n" "$1" > "$2"' lisa 'un argument' 'sortie de test.txt'
```

PowerShell 7.3 ou ultérieur lance Bash dans la distribution WSL par défaut. Dans VS Code, ouvrir le dépôt dans une fenêtre **WSL**, puis utiliser l’exemple Bash dans le terminal intégré. Les commandes reçoivent des chemins Linux, par exemple `/mnt/c/...` pour les fichiers Windows.

Depuis la racine de LISA dans un terminal Ubuntu, `code .` ouvre ce checkout dans VS Code avec l’extension WSL. Vérifier l’indicateur **WSL: Ubuntu** et le résultat de `uname -s` dans le terminal intégré. [Documentation VS Code pour WSL](https://code.visualstudio.com/docs/remote/wsl)

Le lanceur utilise le profil intégré `:workspace` de `codex sandbox` dans WSL. La version Linux 0.173.0 a été vérifiée. Le profil autorise les écritures dans le checkout et `/tmp` avec les protections de Codex, bloque le réseau et donne un accès en lecture aux autres fichiers visibles. Le périphérique GPU `/dev/dxg` est absent dans ce profil sur cette machine. Pour une mesure ROCm dans WSL, suivre le [skill de calcul local de LISA](../lisa-local-compute/SKILL.md).

Ce profil convient aux mandats autorisant les écritures dans le checkout. Conserver toute restriction plus stricte du contexte appelant. Le principal coordonne la répartition des ressources entre les tâches.

Pour vérifier le checkout, lancer `wsl.exe --exec bash .agents/skills/lisa-wsl-sandbox/scripts/check.sh` depuis la racine sous PowerShell ou `bash .agents/skills/lisa-wsl-sandbox/scripts/check.sh` dans WSL. Ce contrôle vérifie la lecture et l’écriture dans le dépôt, le refus d’une écriture externe, les arguments avec espaces et le code de sortie.

## Imposer un budget CPU et RAM à une commande

Ajouter `--budget CPU-PERCENT MEMORY-MIB` avant la commande dans l’un des deux lanceurs.

```bash
bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh --budget 75 256 python3 outil.py 'fichier de test.txt'
```

Utiliser des entiers positifs. Le CPU se mesure en pourcentage d’un processeur logique. `200` autorise l’équivalent de deux processeurs logiques sur chaque période de quota. La RAM comptabilisée par le cgroup se mesure en Mio. Le cgroup v2 applique les deux plafonds à l’ensemble du sandbox et de ses descendants. La consommation de Codex compte dans le budget. Une limite mémoire atteinte peut entraîner l’arrêt de la charge.

Le mode borné requiert le gestionnaire systemd utilisateur dans WSL et les contrôleurs `cpu` et `memory`. Il utilise une unité transitoire et vérifie `cpu.max` et `memory.max` depuis le sandbox avant de lancer la commande. Le lancement échoue si les limites sont indisponibles ou si l’unité ferait sortir la charge d’un cgroup appelant déjà borné en CPU ou en RAM. Le mode standard hérite du cgroup du terminal. La VRAM relève de la coordination du principal.
