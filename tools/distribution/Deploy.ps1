param(
    [string]$InstallRoot,
    [string]$Python,
    [ValidateRange(1024, 65535)][int]$Port = 18450,
    [switch]$VerifyOnly
)
$ErrorActionPreference = 'Stop'
$Source = $PSScriptRoot
$ManifestPath = Join-Path $Source 'release-manifest.json'
$Manifest = Get-Content -Raw -Encoding UTF8 -LiteralPath $ManifestPath | ConvertFrom-Json
if ($Manifest.schema_version -ne 1 -or $Manifest.platform -ne 'win_amd64' -or $Manifest.python_abi -ne 'cp311' -or $Manifest.release_version -notmatch '^[A-Za-z0-9][A-Za-z0-9.-]{0,45}$') {
    throw 'Invalid or unsupported release manifest.'
}
if (-not [Environment]::Is64BitOperatingSystem) { throw 'Windows x64 is required.' }
if (-not $InstallRoot) {
    $InstallRoot = Join-Path $env:LOCALAPPDATA "LLM-Materials-Trial\instances\$($Manifest.release_version)"
}
$InstallRoot = [IO.Path]::GetFullPath($InstallRoot)
$Source = [IO.Path]::GetFullPath($Source)
$sep = [IO.Path]::DirectorySeparatorChar
if ($InstallRoot -eq $Source -or $InstallRoot.StartsWith($Source + $sep, [StringComparison]::OrdinalIgnoreCase) -or
    $Source.StartsWith($InstallRoot + $sep, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'The installation directory must be separate from the extracted ZIP location.'
}
function Assert-OrdinaryPath([string]$Path) {
    $itemPath = $Path
    while ($itemPath) {
        if (Test-Path -LiteralPath $itemPath) {
            $item = Get-Item -Force -LiteralPath $itemPath
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw 'A release path contains a reparse point.'
            }
        }
        $itemPath = Split-Path -Parent $itemPath
    }
}
function Get-ReleaseSha256([string]$Path) {
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        $stream = [IO.File]::OpenRead($Path)
        try {
            return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant()
        } finally {
            $stream.Dispose()
        }
    } finally {
        $hasher.Dispose()
    }
}
Assert-OrdinaryPath $InstallRoot
$ManifestHash = (Get-ReleaseSha256 $ManifestPath)
$Marker = Join-Path $InstallRoot 'instance.json'
if (Test-Path -LiteralPath $InstallRoot) {
    Assert-OrdinaryPath $Marker
    if (-not (Test-Path -LiteralPath $Marker -PathType Leaf)) { throw 'InstallRoot is not a managed trial instance.' }
    $state = Get-Content -Raw -LiteralPath $Marker | ConvertFrom-Json
    if ($state.manifest_sha256 -ne $ManifestHash) { throw 'InstallRoot belongs to a different release.' }
} else {
    New-Item -ItemType Directory -Path $InstallRoot | Out-Null
    @{ manifest_sha256 = $ManifestHash } | ConvertTo-Json | Set-Content -LiteralPath $Marker -Encoding ASCII
}
$App = Join-Path $InstallRoot 'app'
$ReceiptPath = Join-Path $InstallRoot 'deploy-receipt.json'
$Url = "http://127.0.0.1:$Port/"
$Checks = [System.Collections.Generic.List[string]]::new()
$Phase = 'integrity'
$Receipt = @{
    release_version = $Manifest.release_version
    manifest_sha256 = $ManifestHash
    status = 'failed'
    failure_stage = $null
    checks = @()
    url = $null
}
function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed at stage $Phase (exit $LASTEXITCODE)." }
}
function Write-Receipt {
    $Receipt.checks = $Checks.ToArray()
    $target = $ReceiptPath + '.tmp-' + [guid]::NewGuid().ToString('N')
    [IO.File]::WriteAllText($target, ($Receipt | ConvertTo-Json -Depth 6), [Text.UTF8Encoding]::new($false))
    if ([IO.File]::Exists($ReceiptPath)) {
        $previous = $target + '.previous'
        [IO.File]::Replace($target, $ReceiptPath, $previous)
        [IO.File]::Delete($previous)
    } else {
        [IO.File]::Move($target, $ReceiptPath)
    }
}
$Mutex = [IO.File]::Open((Join-Path $InstallRoot 'deploy.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $Known = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($Entry in $Manifest.files) {
        $Name = [string]$Entry.path
        if ($Name -notmatch '^[\p{L}\p{N}_.-]+(/[\p{L}\p{N}_.-]+)*$' -or $Name.Split('/') -contains '..' -or $Name.Split('/') -contains '.' -or -not $Known.Add($Name)) {
            throw 'Invalid or duplicate release member path.'
        }
        $From = Join-Path $Source $Name
        Assert-OrdinaryPath $From
        if (-not (Test-Path -LiteralPath $From -PathType Leaf) -or (Get-Item -LiteralPath $From).Length -ne $Entry.size -or
            (Get-ReleaseSha256 $From) -ne $Entry.sha256) {
            throw "Release checksum mismatch: $Name"
        }
        $To = Join-Path $App $Name
        Assert-OrdinaryPath $To
        if (-not (Test-Path -LiteralPath $To -PathType Leaf) -or (Get-ReleaseSha256 $To) -ne $Entry.sha256) {
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $To) | Out-Null
            Copy-Item -LiteralPath $From -Destination $To -Force
        }
    }
    $Checks.Add('package_integrity')
    $Phase = 'python'
    if (-not $Python) {
        $PyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($PyLauncher) {
            $Python = & $PyLauncher.Path -3.11 -c 'import sys; print(sys.executable)'
            if ($LASTEXITCODE -ne 0) { $Python = $null }
        }
        if (-not $Python) {
            $SystemPython = Get-Command python.exe -ErrorAction SilentlyContinue
            if ($SystemPython) { $Python = $SystemPython.Path }
        }
    }
    if (-not $Python) { throw 'Install trusted CPython 3.11 x64 and retry.' }
    Invoke-Checked $Python @('-I', '-c', "import sys, struct, sysconfig; assert sys.platform == 'win32' and sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8 and sysconfig.get_platform() == 'win-amd64', 'CPython 3.11 x64 is required'")
    $Checks.Add('python_311_x64')
    $Phase = 'dependencies'
    $Venv = Join-Path $InstallRoot 'venv'
    $InstalledPython = Join-Path $Venv 'Scripts/python.exe'
    $InstallStamp = Join-Path $InstallRoot 'installed.sha256'
    $EnvPythonPath = $env:PYTHONPATH
    $EnvPythonHome = $env:PYTHONHOME
    Remove-Item -ErrorAction SilentlyContinue Env:PYTHONPATH,Env:PYTHONHOME
    Assert-OrdinaryPath $InstalledPython
    if (-not (Test-Path -LiteralPath $InstalledPython -PathType Leaf)) {
        Invoke-Checked $Python @('-I', '-m', 'venv', $Venv)
    }
    if (-not (Test-Path -LiteralPath $InstallStamp -PathType Leaf) -or (Get-Content -Raw -LiteralPath $InstallStamp).Trim() -ne $ManifestHash) {
        Invoke-Checked $InstalledPython @('-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install', '--index-url', 'https://pypi.org/simple', '--require-hashes', '--only-binary=:all:', '-r', (Join-Path $App 'requirements-win311.lock'))
        $SourceStage = Join-Path $InstallRoot 'build-input'
        Assert-OrdinaryPath $SourceStage
        New-Item -ItemType Directory -Force -Path $SourceStage | Out-Null
        foreach ($Package in @('llm_matgen','scientific_reasoning','llm_materials')) {
            $PackageDir = Join-Path $SourceStage $Package
            Assert-OrdinaryPath $PackageDir
            New-Item -ItemType Directory -Force -Path $PackageDir | Out-Null
            foreach ($Entry in $Manifest.files) {
                $Prefix = "packages/$Package/"
                if ($Entry.path.StartsWith($Prefix, [StringComparison]::Ordinal)) {
                    $PackageFile = Join-Path $PackageDir $Entry.path.Substring($Prefix.Length)
                    Assert-OrdinaryPath $PackageFile
                    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $PackageFile) | Out-Null
                    Copy-Item -LiteralPath (Join-Path $App $Entry.path) -Destination $PackageFile -Force
                }
            }
        }
        Invoke-Checked $InstalledPython @('-I','-m','pip','--isolated','--disable-pip-version-check','install','--no-index','--no-deps','--no-build-isolation',(Join-Path $SourceStage 'llm_matgen'),(Join-Path $SourceStage 'scientific_reasoning'),(Join-Path $SourceStage 'llm_materials'))
        Invoke-Checked $InstalledPython @('-I','-m','pip','check')
        Set-Content -LiteralPath $InstallStamp -Value $ManifestHash -Encoding ASCII
    } else {
        Invoke-Checked $InstalledPython @('-I','-m','pip','check')
    }
    $Checks.Add('locked_dependencies')
    $Phase = 'matgen'
    Invoke-Checked $InstalledPython @('-I','-B','-X','utf8',(Join-Path $App 'tests/integration/matgen/wheel_smoke.py'))
    $Checks.Add('matgen_export')
    $Phase = 'demo'
    $Demo = Join-Path $App 'tools/distribution/demo.py'
    $DemoRoot = Join-Path $InstallRoot 'demo'
    Invoke-Checked $InstalledPython @('-B','-X','utf8',$Demo,'init','--instance-root',$DemoRoot)
    Invoke-Checked $InstalledPython @('-B','-X','utf8',$Demo,'verify','--instance-root',$DemoRoot,'--port',[string]$Port)
    $Checks.Add('demo_report_source_restart')
    $Receipt.status = 'passed'
    $Receipt.url = $Url
    Write-Receipt
    Write-Output "Verified $($Manifest.release_version). Receipt: $ReceiptPath"
    if (-not $VerifyOnly) {
        $Phase = 'serve'
        Invoke-Checked $InstalledPython @('-B','-X','utf8',$Demo,'serve','--instance-root',$DemoRoot,'--port',[string]$Port)
    }
} catch {
    $Receipt.status = 'failed'
    $Receipt.failure_stage = $Phase
    $Receipt.url = $null
    Write-Receipt
    throw
} finally {
    $Mutex.Dispose()
    if ($null -ne $EnvPythonPath) { $env:PYTHONPATH = $EnvPythonPath }
    if ($null -ne $EnvPythonHome) { $env:PYTHONHOME = $EnvPythonHome }
}
