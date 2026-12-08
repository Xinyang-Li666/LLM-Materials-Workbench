[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Request,
    [Parameter(Mandatory)] [string] $Output,
    [string] $Python = 'python',
    [string] $EngineRoot
)

$repository = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$source = Join-Path $repository 'packages/llm_materials/src'
$previousPythonPath = $env:PYTHONPATH
try {
    $paths = @($source)
    if ($EngineRoot) {
        $engine = (Resolve-Path -LiteralPath $EngineRoot).Path
        $library = Join-Path $engine 'GSAS-II-24d8cd'
        $dependencies = Join-Path $engine 'python-site'
        if (!(Test-Path -LiteralPath (Join-Path $library 'GSASII/GSASIIscriptable.py'))) {
            throw '指定目录没有本试点使用的 GSAS-II 5850 脚本环境。'
        }
        $paths += @($dependencies, $library)
    }
    if ($previousPythonPath) { $paths += $previousPythonPath }
    $env:PYTHONPATH = $paths -join [IO.Path]::PathSeparator
    $requestPath = (Resolve-Path -LiteralPath $Request).Path
    $outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
    if ($EngineRoot) {
        $entry = 'import os, sys; from pathlib import Path; dll = os.add_dll_directory(str(Path(sys.argv.pop(1)))); from llm_materials.xrd import main; raise SystemExit(main())'
        & $Python -B -X utf8 -c $entry (Join-Path $library 'GSASII') $requestPath $outputPath
    } else {
        & $Python -B -X utf8 -m llm_materials.xrd $requestPath $outputPath
    }
    exit $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
