$ErrorActionPreference = 'Stop'
$researchRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$evidenceRoot = Join-Path $researchRoot 'evidence/stage3a_preflight'
$packageRoot = Join-Path $researchRoot ('research_export_stage3a_preflight_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $packageRoot | Out-Null

# Preserve all historical files; append current source, documents and blocked-state evidence.
Copy-Item -LiteralPath (Join-Path $researchRoot 'research_export') -Destination (Join-Path $packageRoot 'original_stage25_export') -Recurse
foreach ($folderName in @('src','scripts','tests','configs','logs','evidence','checkpoints')) {
    Copy-Item -LiteralPath (Join-Path $researchRoot $folderName) -Destination (Join-Path $packageRoot $folderName) -Recurse
}
foreach ($mapping in @(@('results','results'),@('data/manifests','dataset_manifests'))) {
    Copy-Item -LiteralPath (Join-Path $researchRoot $mapping[0]) -Destination (Join-Path $packageRoot $mapping[1]) -Recurse
}
Get-ChildItem -LiteralPath $researchRoot -File | Where-Object { $_.Extension -in '.md','.csv','.bib' -or $_.Name -in 'requirements.txt','requirements-lock.txt','pyproject.toml' } | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $packageRoot $_.Name)
}
@'
# MSGC Stage 3A preflight evidence

Status: blocked before verification. No Stage 3A or tuning training run was launched.
The existing interpreter returns Access is denied (exit 103). See STAGE3A_REPORT.md
and evidence/stage3a_preflight/*.log. Source changes are unverified.

The package includes original Stage 2.5 export contents and zip, original pilot
raw results including failures, dataset manifests, checkpoints, current source,
updated documentation, planned grids, and actual unsuccessful command outputs.
Empty metrics in planned CSVs are unavailable measurements, never zeros.
No scientific conclusion or learning-rate selection is supported by new results.
'@ | Set-Content -LiteralPath (Join-Path $packageRoot '00_CURRENT_STATUS.md') -Encoding UTF8

$filesToHash = Get-ChildItem -LiteralPath $packageRoot -Recurse -File
$fileManifest = foreach ($evidenceFile in $filesToHash) {
    [pscustomobject]@{path=$evidenceFile.FullName.Substring($packageRoot.Length+1).Replace('\','/');size_bytes=$evidenceFile.Length;sha256=(Get-FileHash -LiteralPath $evidenceFile.FullName -Algorithm SHA256).Hash.ToLower()}
}
$fileManifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $packageRoot 'export_manifest_stage3a_preflight.json') -Encoding UTF8

Add-Type -AssemblyName System.IO.Compression.FileSystem
$archivePath = Join-Path $researchRoot 'research_export.zip'
$stagingZip = Join-Path $researchRoot ('research_export_preflight_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.zip')
[System.IO.Compression.ZipFile]::CreateFromDirectory($packageRoot, $stagingZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)
$zipCheck = [System.IO.Compression.ZipFile]::OpenRead($stagingZip)
try {
    $archiveFiles = @($zipCheck.Entries | Where-Object { $_.Name -ne '' })
    if ($archiveFiles.Count -ne $fileManifest.Count + 1) { throw 'Archive entry count mismatch' }
} finally { $zipCheck.Dispose() }
if (Test-Path -LiteralPath $archivePath) {
    $originalBackup = Join-Path $evidenceRoot 'research_export_stage25.zip'
    if (-not (Test-Path -LiteralPath $originalBackup)) { throw 'Original archive backup missing' }
    if ((Get-FileHash -LiteralPath $archivePath).Hash -ne (Get-FileHash -LiteralPath $originalBackup).Hash) {
        Copy-Item -LiteralPath $archivePath -Destination (Join-Path $evidenceRoot ('research_export_prior_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.zip'))
    }
}
Move-Item -LiteralPath $stagingZip -Destination $archivePath -Force
[pscustomobject]@{export_dir=$packageRoot;zip_path=$archivePath;files=$fileManifest.Count+1;zip_bytes=(Get-Item -LiteralPath $archivePath).Length;sha256=(Get-FileHash -LiteralPath $archivePath).Hash.ToLower()} | ConvertTo-Json
