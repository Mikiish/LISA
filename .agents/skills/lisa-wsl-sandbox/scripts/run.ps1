#Requires -Version 7.3

$ErrorActionPreference = 'Stop'
$PSNativeCommandArgumentPassing = 'Standard'
$PSNativeCommandUseErrorActionPreference = $false

$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).ProviderPath
& wsl.exe --cd $repoRoot --exec bash .agents/skills/lisa-wsl-sandbox/scripts/run.sh @args
exit $LASTEXITCODE
