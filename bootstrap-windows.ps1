[CmdletBinding()]
param(
    [switch]$SetupOnly,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs = @()
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Root '.venv'
$VenvPython = Join-Path $Venv 'Scripts\python.exe'

function Test-Tk([string]$Python) {
    if (-not (Test-Path $Python)) { return $false }
    & $Python -c 'import tkinter; tkinter.Tcl()' *> $null
    return ($LASTEXITCODE -eq 0)
}

if (-not (Test-Tk $VenvPython)) {
    $Candidates = @()
    $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($PyLauncher) {
        $Candidates += @(
            @{ Command = $PyLauncher.Source; Args = @('-3.12') },
            @{ Command = $PyLauncher.Source; Args = @('-3') }
        )
    }
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($PythonCommand) { $Candidates += @{ Command = $PythonCommand.Source; Args = @() } }
    $Python3Command = Get-Command python3 -ErrorAction SilentlyContinue
    if ($Python3Command) { $Candidates += @{ Command = $Python3Command.Source; Args = @() } }

    $Selected = $null
    foreach ($Candidate in $Candidates) {
        & $Candidate.Command @($Candidate.Args) -c 'import tkinter; tkinter.Tcl()' *> $null
        if ($LASTEXITCODE -eq 0) { $Selected = $Candidate; break }
    }
    if (-not $Selected) {
        throw 'No Python with working Tk support was found. Install Python 3.12 from python.org with Tcl/Tk support, then rerun this script.'
    }

    if (Test-Path $Venv) {
        $Stamp = Get-Date -Format 'yyyyMMddHHmmss'
        Rename-Item -Path $Venv -NewName ".venv.without-tk.$Stamp"
        Write-Host 'The previous environment was kept beside .venv because its Python has no Tk support.'
    }
    & $Selected.Command @($Selected.Args) -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project virtual environment.' }
}

if (-not (Test-Tk $VenvPython)) {
    throw 'The project environment still cannot import Tkinter. Check the selected Python installation.'
}

& $VenvPython -m pip install -e "${Root}[all]"
if ($LASTEXITCODE -ne 0) { throw 'Package installation failed. Check network access and pip output, then rerun this script.' }

if ($SetupOnly) {
    Write-Host 'Environment ready. Activate it with: .\.venv\Scripts\Activate.ps1'
} else {
    $Launcher = Join-Path $Venv 'Scripts\beamline-workbench.exe'
    & $Launcher @AppArgs
    exit $LASTEXITCODE
}
