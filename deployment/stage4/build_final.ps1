param([string]$Output = ('stage4_server_final_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') + '.zip'))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../..'))
& node deployment/stage4/audit_static.mjs
if ($LASTEXITCODE -ne 0) { throw 'Static preservation audit failed' }
$original = Get-Content -Raw -LiteralPath evidence/stage4_final_pre_edit_20261208/deployment_stage4/PACKAGE_MANIFEST.json | ConvertFrom-Json
$paths = @($original.files.path)
$paths += @(Get-ChildItem -LiteralPath deployment/stage4 -File | Where-Object { $_.Name -ne 'PACKAGE_MANIFEST.json' -and $_.Name -notlike '*.local.json' } | ForEach-Object { 'deployment/stage4/' + $_.Name })
$paths += @('SERVER_QUICK_START.md','SERVER_READINESS_REPORT.md','TINY_IMAGENET_LT_ASSESSMENT.md','OFFLINE_TRANSFER.md')
$paths += @(Get-ChildItem -LiteralPath logs/stage4/final_preparation_20261208 -File -Recurse | ForEach-Object { $_.FullName.Substring($PWD.Path.Length + 1).Replace('\','/') })
$paths += @(Get-ChildItem -LiteralPath evidence/stage4_final_pre_edit_20261208 -File -Recurse | Where-Object { $_.FullName -notmatch '__pycache__' } | ForEach-Object { $_.FullName.Substring($PWD.Path.Length + 1).Replace('\','/') })
$paths = @($paths | Sort-Object -Unique)
$rows = @($paths | ForEach-Object { $p = $_; @{path=$p; size_bytes=(Get-Item -LiteralPath $p).Length; sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()} })
$manifest = @{status='PREPARED_RUNTIME_VERIFICATION_BLOCKED'; training_source_sha256=$original.training_source_sha256; files=$rows; self_hash='Bind using ZIP SHA256; manifest excludes itself.'}
$utf8 = [Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllText((Join-Path $PWD 'deployment/stage4/PACKAGE_MANIFEST.json'), ($manifest | ConvertTo-Json -Depth 8) + "`n", $utf8)
$zipPath = [IO.Path]::GetFullPath((Join-Path $PWD $Output))
if (Test-Path -LiteralPath $zipPath) { throw 'Refuse ZIP overwrite' }
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::Open($zipPath, [IO.Compression.ZipArchiveMode]::Create)
try {
  foreach ($p in ($paths + 'deployment/stage4/PACKAGE_MANIFEST.json')) {
    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, (Join-Path $PWD $p), $p, [IO.Compression.CompressionLevel]::Optimal) | Out-Null
  }
} finally { $archive.Dispose() }
# Read every archived entry and compare bytes to the frozen manifest, not merely ZIP creation success.
$archive = [IO.Compression.ZipFile]::OpenRead($zipPath)
try {
  foreach ($r in ($rows + @{path='deployment/stage4/PACKAGE_MANIFEST.json';sha256=(Get-FileHash deployment/stage4/PACKAGE_MANIFEST.json).Hash.ToLowerInvariant()})) {
    $stream=$archive.GetEntry($r.path).Open(); $hasher=[Security.Cryptography.SHA256]::Create()
    try { $h=([BitConverter]::ToString($hasher.ComputeHash($stream))).Replace('-','').ToLowerInvariant(); if ($h -ne $r.sha256) {throw "Archived hash mismatch: $($r.path)"} } finally {$stream.Dispose();$hasher.Dispose()}
  }
} finally {$archive.Dispose()}
$hash=(Get-FileHash -LiteralPath $zipPath).Hash.ToLowerInvariant()
$identity=@{zip=[IO.Path]::GetFileName($zipPath);sha256=$hash;size_bytes=(Get-Item $zipPath).Length;package_manifest_sha256=(Get-FileHash deployment/stage4/PACKAGE_MANIFEST.json).Hash.ToLowerInvariant();files=$rows.Count+1;training_authorized=$false;heldout_authorized=$false;runtime_verified=$false}
[IO.File]::WriteAllText($zipPath + '.identity.json',($identity | ConvertTo-Json) + "`n",$utf8)
[IO.File]::WriteAllText($zipPath + '.sha256',"$hash  $([IO.Path]::GetFileName($zipPath))`n",$utf8)
$identity | ConvertTo-Json
