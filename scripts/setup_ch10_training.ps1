param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Prepare', 'InstallCuda')]
    [string]$Action,
    [string]$TorchVersion,
    [string]$CudaWheelIndex
)

$ErrorActionPreference = 'Stop'
$trainingRoot = 'D:\MewHelp AI'
$venv = Join-Path $trainingRoot '.venv-ch10'
$python = Join-Path $venv 'Scripts\python.exe'
$repo = Split-Path $PSScriptRoot -Parent
$cacheRoot = Join-Path $trainingRoot '.models\ch10'
$env:PIP_CACHE_DIR = Join-Path $cacheRoot 'pip'
$env:HF_HOME = Join-Path $cacheRoot 'huggingface'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:TEMP = Join-Path $cacheRoot 'tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:PIP_CACHE_DIR, $env:HF_HUB_CACHE, $env:TEMP | Out-Null

if ($Action -eq 'Prepare') {
    if (-not (Test-Path $python)) {
        & 'D:\miniconda3\python.exe' -m venv $venv
        if ($LASTEXITCODE -ne 0) { throw 'Isolated venv creation failed' }
    }
    # One authoritative freeze includes Matplotlib and every transitive package.
    # Torch remains an explicit official CUDA installation in the second phase.
    $baseRequirements = @(Get-Content (Join-Path $repo 'requirements\ch10-training-lock.txt') |
        Where-Object { $_ -notmatch '^\s*(#|$)' -and $_ -notmatch '^torch==' })
    & $python -m pip install --disable-pip-version-check --timeout 30 --retries 1 --no-deps @baseRequirements
    if ($LASTEXITCODE -ne 0) { throw 'Frozen non-torch dependency installation failed' }
    return
}

if (-not (Test-Path $python)) { throw 'Run -Action Prepare first' }
if ($TorchVersion -notmatch '^\d+\.\d+\.\d+$') { throw 'Supply a verified TorchVersion such as 2.11.0' }
if ($CudaWheelIndex -notmatch '^https://download\.pytorch\.org/whl/cu\d+/?$') {
    throw 'CudaWheelIndex must be an official PyTorch CUDA HTTPS wheel index'
}
& $python -m pip install --disable-pip-version-check --timeout 30 --retries 1 --index-url $CudaWheelIndex "torch==$TorchVersion"
if ($LASTEXITCODE -ne 0) { throw 'CUDA torch installation failed' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Isolated dependency check failed' }
