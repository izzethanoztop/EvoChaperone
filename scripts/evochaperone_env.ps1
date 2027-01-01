# EvoChaperone portable environment helper (dot-source before local/cluster runs)
# Usage: . .\scripts\evochaperone_env.ps1 [-Root "<data-root-dir>"]
param(
    [string]$Root = $env:EVOCHAP_ROOT
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $Root) {
    $Root = Join-Path $RepoRoot ".evochaperone_data"
}

$env:EVOCHAP_ROOT            = $Root
$env:DATA_DIR                = if ($env:DATA_DIR) { $env:DATA_DIR } else { Join-Path $Root "data" }
$env:HF_HOME                 = if ($env:HF_HOME) { $env:HF_HOME } else { Join-Path $Root "cache\huggingface" }
$env:TORCH_HOME              = if ($env:TORCH_HOME) { $env:TORCH_HOME } else { Join-Path $Root "cache\torch" }
$env:PIP_CACHE_DIR           = if ($env:PIP_CACHE_DIR) { $env:PIP_CACHE_DIR } else { Join-Path $Root "cache\pip" }
$env:UV_CACHE_DIR            = if ($env:UV_CACHE_DIR) { $env:UV_CACHE_DIR } else { Join-Path $Root "cache\uv" }
$env:EVOCHAPERONE_NIM_CACHE  = if ($env:EVOCHAPERONE_NIM_CACHE) { $env:EVOCHAPERONE_NIM_CACHE } else { Join-Path $Root "cache\nim" }
$env:PYTHONPATH              = Join-Path $RepoRoot "src"
$env:PYTHONIOENCODING        = "utf-8"
if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = "8" }

$JreCand = Join-Path $Root "tools\jre"
if (-not $env:JAVA_HOME -and (Test-Path (Join-Path $JreCand "bin\java.exe"))) {
    $env:JAVA_HOME = $JreCand
}

# Only send public ClinVar/UniProt/RCSB/PubChem inputs to hosted NIMs when opted in.
if (-not $env:NIMCODE_ALLOW_HOSTED) { $env:NIMCODE_ALLOW_HOSTED = "0" }
