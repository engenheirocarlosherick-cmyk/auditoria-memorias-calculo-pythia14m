[CmdletBinding()]
param(
    [string]$Python = "",
    [string]$Saida = ""
)

$ErrorActionPreference = "Stop"
$preferredPython = ""
$pythonPrefixArguments = @()

if ($Python) {
    if (Test-Path -LiteralPath $Python -PathType Leaf) {
        $pythonCommand = $Python
    } else {
        $resolvedPython = Get-Command $Python -ErrorAction SilentlyContinue
        if (-not $resolvedPython) {
            throw "Python nao encontrado no caminho ou comando informado."
        }
        $pythonCommand = $resolvedPython.Source
    }
} elseif ($preferredPython -and (Test-Path -LiteralPath $preferredPython -PathType Leaf)) {
    $pythonCommand = $preferredPython
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonCommand = (Get-Command py).Source
    $pythonPrefixArguments = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonCommand = (Get-Command python).Source
} else {
    throw "Python 3 nao encontrado. Informe -Python com o caminho de python.exe."
}

$scriptPath = Join-Path $PSScriptRoot "reproduzir_resultados.py"
$scriptArguments = @()
if ($Saida) {
    $scriptArguments = @("--saida", $Saida)
}

$previousPythonUtf8 = $env:PYTHONUTF8
$previousNoBytecode = $env:PYTHONDONTWRITEBYTECODE
$processExitCode = 1
try {
    $env:PYTHONUTF8 = "1"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    Write-Host "Recalculando resultados salvos da Oficina 3."
    Write-Host "Python: $pythonCommand"
    & $pythonCommand @pythonPrefixArguments -u $scriptPath @scriptArguments
    $processExitCode = $LASTEXITCODE
    if ($processExitCode -ne 0) {
        throw "A reproducao terminou com codigo $processExitCode. Veja a mensagem acima."
    }
} finally {
    if ($null -eq $previousPythonUtf8) {
        Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONUTF8 = $previousPythonUtf8
    }
    if ($null -eq $previousNoBytecode) {
        Remove-Item Env:PYTHONDONTWRITEBYTECODE -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONDONTWRITEBYTECODE = $previousNoBytecode
    }
}
exit $processExitCode
