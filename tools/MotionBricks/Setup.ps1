# One-time Windows setup for the live Unity playground. Requires Python 3.12,
# and an NVIDIA GPU. Perforce supplies the model and SOMA runtime assets.
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$cache = Join-Path $project 'Library/MotionBricks'
$venv = Join-Path $cache 'venv'
$python = Join-Path $venv 'Scripts/python.exe'

function Invoke-Checked($program, [string[]]$arguments) {
    & $program @arguments
    if ($LASTEXITCODE -ne 0) { throw "$program exited with code $LASTEXITCODE" }
}

New-Item -ItemType Directory -Path $cache -Force | Out-Null
$model = Join-Path $PSScriptRoot 'vendor/motionbricks/assets/onnx/soma/mmm_v6_soma_fp32.onnx'
if (!(Test-Path -LiteralPath $model) -or (Get-FileHash -LiteralPath $model).Hash -ne '856419dc72aeb14e591eebf4dd0ea05734a2506ddb00bcd39dd6dac2ad60f4fb') {
    throw "The SOMA model is missing or incomplete. Restore $model from Perforce."
}
if (!(Test-Path $python)) { Invoke-Checked py @('-3.12', '-m', 'venv', $venv) }
Invoke-Checked $python @('-m', 'pip', 'install', 'numpy==2.5.5', 'scipy==1.18.1', 'usd-core==26.11', 'warp-lang==1.19.0', 'tensorrt-cu12==10.8.0.43', '--extra-index-url', 'https://pypi.nvidia.com')
Write-Output 'Open MotionBricksPlayground in Unity and press Play. The first live launch builds the local TensorRT plan.'

