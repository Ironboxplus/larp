<#
.SYNOPSIS
    Safely prunes orphaned D3D12 PSO blobs older than the last 2 generations.
.DESCRIPTION
    Reads both `warm-manifest-v1.bin` (current generation) and
    `warm-manifest-v1.prev.bin` (previous generation for instant 0-second
    rollback) inside the active `blobs-windows-v1-*` directory. Any blob file
    referenced by EITHER manifest is preserved; unreferenced 3+ generation
    orphans are reported (default `-DryRun`) or deleted when `-Apply` is passed.
.EXAMPLE
    .\scripts\prune-larp-cache.ps1 -CacheDir "E:\JETB\pythons\playground\game\larp-v1.3.1-rc.1\Larp\cache"
.EXAMPLE
    .\scripts\prune-larp-cache.ps1 -CacheDir "E:\JETB\pythons\playground\game\larp-v1.3.1-rc.1\Larp\cache" -Apply
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$CacheDir,
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
$pipelinesDir = Join-Path $CacheDir 'pipelines'
if (-not (Test-Path $pipelinesDir)) {
    throw "Pipelines cache folder not found: $pipelinesDir"
}

$blobDirs = @(Get-ChildItem -Path $pipelinesDir -Directory | Where-Object { $_.Name -eq 'blobs' -or $_.Name -like 'blobs-*' })
if ($blobDirs.Count -eq 0) {
    Write-Host "No blobs or blobs-* directory found under $pipelinesDir"
    exit 0
}

function Read-ManifestBlobNames {
    param([string]$Path)
    $set = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    if (-not (Test-Path $Path)) { return ,$set }
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -lt 40) { return ,$set }
    $magic = [System.Text.Encoding]::ASCII.GetString($bytes, 0, 8)
    if ($magic -ne 'VICMAN01') {
        Write-Warning "Skipping unrecognized manifest header in $Path"
        return ,$set
    }
    for ($off = 40; $off + 32 -le $bytes.Length; $off += 32) {
        $hex = ([BitConverter]::ToString($bytes, $off + 16, 16) -replace '-', '').ToLowerInvariant()
        [void]$set.Add($hex)
    }
    return ,$set
}

foreach ($dir in $blobDirs) {
    $curPath = Join-Path $dir.FullName 'warm-manifest-v1.bin'
    $prevPath = Join-Path $dir.FullName 'warm-manifest-v1.prev.bin'
    if (-not (Test-Path $curPath)) {
        Write-Host "Skipping $($dir.Name): no warm-manifest-v1.bin found (refusing to prune unindexed store)."
        continue
    }

    $keep = Read-ManifestBlobNames -Path $curPath
    $curCount = $keep.Count
    $prevSet = Read-ManifestBlobNames -Path $prevPath
    $prevCount = $prevSet.Count
    if ($prevCount -gt 0) {
        $keep.UnionWith($prevSet)
    }

    if ($keep.Count -eq 0) {
        Write-Warning "Skipping $($dir.Name): manifest has 0 entries."
        continue
    }

    $keptFiles = 0
    $keptBytes = [int64]0
    $orphanEntries = [System.Collections.Generic.List[object]]::new()
    $orphanBytes = [int64]0

    foreach ($sub in (Get-ChildItem -Path $dir.FullName -Directory)) {
        if ($sub.Name -notmatch '^[0-9a-fA-F]{2}$') { continue }
        foreach ($f in (Get-ChildItem -Path $sub.FullName -File)) {
            if ($f.Name -notmatch '^[0-9a-fA-F]{30}$') { continue }
            $blobName = ($sub.Name + $f.Name).ToLowerInvariant()
            if ($keep.Contains($blobName)) {
                $keptFiles++
                $keptBytes += $f.Length
            } else {
                $orphanEntries.Add([PSCustomObject]@{ Path = $f.FullName; Length = $f.Length })
                $orphanBytes += $f.Length
            }
        }
    }

    Write-Host ("=== {0} ===" -f $dir.Name)
    Write-Host ("Manifest entries: current={0}, prev={1}, union_kept_blobs={2}" -f $curCount, $prevCount, $keep.Count)
    Write-Host ("On disk kept:     {0} files ({1:N1} MB)" -f $keptFiles, ($keptBytes / 1MB))
    Write-Host ("Orphans (3+ gen): {0} files ({1:N1} MB)" -f $orphanEntries.Count, ($orphanBytes / 1MB))

    if ($Apply) {
        $deleted = 0
        $failed = 0
        $freedBytes = [int64]0
        foreach ($entry in $orphanEntries) {
            Remove-Item -LiteralPath $entry.Path -Force -ErrorAction SilentlyContinue
            if (-not (Test-Path -LiteralPath $entry.Path)) {
                $deleted++
                $freedBytes += $entry.Length
            } else {
                $failed++
            }
        }
        Write-Host ("Deleted {0} orphan blob files (~{1:N1} MB freed, {2} skipped/locked)." -f $deleted, ($freedBytes / 1MB), $failed)
    } else {
        Write-Host "Dry run only. Re-run with -Apply to delete the orphaned files above."
    }
}
