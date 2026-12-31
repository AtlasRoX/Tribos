#requires -Version 7
<#
.SYNOPSIS
  Builds the Tribos installer for Windows. See README.md in this folder.
.DESCRIPTION
  ui       web/ exported as a static site                                    -> web/out
  runtime  a relocatable CPython with the locked dependencies, pruned        -> .desktop-build/stage/runtime
  backend  the app and tribos packages, compiled                             -> .desktop-build/stage/backend
  check    real operations in the staged runtime (check_runtime.py)
  bundle   the Tauri shell and the NSIS installer                            -> .desktop-build/target/release/bundle/nsis
  Every cache and temporary file is under .desktop-build, on the drive of the repository.
.EXAMPLE
  desktop/build.ps1
.EXAMPLE
  desktop/build.ps1 -SkipUi -SkipRuntime     # after a change in app/, tribos/ or desktop/
.EXAMPLE
  desktop/build.ps1 -CertificateThumbprint 0123...   # signs the app and the installer (README.md, "Sign the installer")
#>
[CmdletBinding()]
param(
    [switch]$SkipUi,      # use web/out as it is
    [switch]$SkipRuntime, # use the staged runtime as it is
    [switch]$SkipCheck,   # do not test the staged runtime
    [switch]$StageOnly,   # stop before the Tauri build
    [ValidateRange(1, 64)][int]$Jobs = [Math]::Min(6, [Environment]::ProcessorCount),
    [ValidatePattern('^([0-9A-Fa-f]{40})?$')][string]$CertificateThumbprint = '' # in Cert:\CurrentUser\My; none: unsigned
)
Set-StrictMode -Version 3
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$PythonVersion = '3.12.14'
# Not installed, together with whatever only they need. Each is optional for Tribos or never imported:
#   torch, transformers, sentence-transformers  local NLI and embedding models (tribos/agentic/nli.py, tool_retrieval.py)
#   scs           a cvxpy solver; Tribos only asks for CLARABEL
#   grpcio-tools  the protoc compiler, declared by qdrant-client but not imported by it
#   setuptools    needed to compile extensions only
$LeaveOut = 'torch', 'transformers', 'scs', 'grpcio-tools', 'setuptools'
# Left out by name only: `uv export --prune` would also drop scikit-learn, which the sandbox offers to analysis code.
$LeaveOutAlone = @('sentence-transformers')
# Imported by the campaign store and the sandbox (to end a process tree) but only the dev extra of pyproject.toml brings it.
$AddFromDev = @('psutil')

$repo = Split-Path $PSScriptRoot -Parent
$build = Join-Path $repo '.desktop-build'
$stage = Join-Path $build 'stage'
$runtime = Join-Path $stage 'runtime'
$backend = Join-Path $stage 'backend'
$runtimeDone = Join-Path $stage 'runtime.ok'
$python = Join-Path $runtime 'python.exe'

$env:UV_CACHE_DIR = Join-Path $build 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $build 'python'
$env:UV_CONCURRENT_INSTALLS = $Jobs
$env:npm_config_cache = Join-Path $build 'npm-cache'
$env:CARGO_HOME = Join-Path $build 'cargo'
$env:CARGO_TARGET_DIR = Join-Path $build 'target'
$env:CARGO_BUILD_JOBS = $Jobs
$env:TEMP = $env:TMP = Join-Path $build 'tmp'
New-Item -ItemType Directory -Force $env:TEMP, $stage | Out-Null
# A Python environment of the caller must not leak into the staged one.
foreach ($name in 'PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'UV_PROJECT_ENVIRONMENT') { Remove-Item "Env:$name" -ErrorAction Ignore }

function Invoke-Native([string]$Program, [string[]]$Arguments, [string]$In = $repo) {
    Push-Location $In
    try { & $Program @Arguments | Out-Host } finally { Pop-Location }
    if ($LASTEXITCODE) { throw "$Program $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

function Invoke-Stage([string]$Name, [scriptblock]$Body) {
    Write-Host "== $Name" -ForegroundColor Cyan
    $watch = [Diagnostics.Stopwatch]::StartNew()
    & $Body
    Write-Host ('   {0}: {1:n0} s' -f $Name, $watch.Elapsed.TotalSeconds) -ForegroundColor DarkGray
}

function Remove-Tree([string[]]$Path) {
    foreach ($p in $Path) { if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Recurse -Force } }
}

function Get-TreeSize([string]$Path) {
    $files = [IO.Directory]::EnumerateFiles($Path, '*', 'AllDirectories')
    $bytes = 0L; $count = 0
    foreach ($f in $files) { $bytes += [IO.FileInfo]::new($f).Length; $count++ }
    '{0:n0} MB in {1:n0} files' -f ($bytes / 1e6), $count
}

function Get-ProjectVersion {
    $line = Select-String -Path (Join-Path $repo 'pyproject.toml') -Pattern '^version = "([^"]+)"' | Select-Object -First 1
    $line.Matches[0].Groups[1].Value
}

# Bytecode is validated by hash and never checked against the source again, so file times (which an installer or a copy
# may change) do not matter, and nothing is ever compiled on the user's machine. -s keeps this machine's paths out of it.
function Build-Bytecode([string]$Path, [switch]$Tolerant) {
    & $python -I -m compileall -q -f -j $Jobs --invalidation-mode unchecked-hash -s $stage $Path | Out-Host
    if ($LASTEXITCODE -and -not $Tolerant) { throw "Some files in $Path do not compile" }
    $global:LASTEXITCODE = 0
}

function Build-Ui {
    $env:TRIBOS_DESKTOP = '1'
    try {
        if (-not (Test-Path (Join-Path $repo 'web/node_modules'))) { Invoke-Native npm @('ci') "$repo/web" }
        # From a clean cache: a kept one has put an outdated stylesheet into the export after an interrupted build.
        Remove-Tree "$repo/web/.next/cache"
        # The build sometimes fails without a reason that lasts: the next attempt succeeds.
        $attempts = 3
        for ($attempt = 1; ; $attempt++) {
            try { Invoke-Native npx @('next', 'build') "$repo/web"; break }
            catch {
                Write-Host "   attempt $attempt of ${attempts}: $_" -ForegroundColor Yellow
                if ($attempt -eq $attempts) { throw }
            }
        }
    } finally { Remove-Item Env:TRIBOS_DESKTOP }
}

# The locked requirements by package name, each with its hashes. One requirement is a line `name==version ; marker \` and
# indented lines `--hash=...`.
function Export-Lock([string[]]$Options) {
    $file = Join-Path $build 'requirements-export.txt'
    Invoke-Native uv (@('export', '--quiet', '--frozen', '--no-dev', '--no-emit-project', '--no-header', '--no-annotate',
            '-o', $file) + $Options)
    $packages = [ordered]@{}
    $name = $null
    foreach ($line in Get-Content $file) {
        if ($line -match '^([A-Za-z0-9._-]+)==') { $name = $Matches[1]; $packages[$name] = @() }
        if ($name) { $packages[$name] += $line }
    }
    $packages
}

function Get-Requirements {
    $packages = Export-Lock (@('--extra', 'vision') + ($LeaveOut | ForEach-Object { '--prune', $_ }))
    foreach ($name in $LeaveOutAlone) { $packages.Remove($name) }
    $dev = Export-Lock @('--extra', 'dev')
    foreach ($name in $AddFromDev) { $packages[$name] = $dev[$name] ?? $(throw "$name is not in uv.lock") }
    $file = Join-Path $build 'requirements.txt'
    Set-Content $file ($packages.Values | ForEach-Object { $_ })
    $file
}

function Build-Runtime {
    Remove-Tree $runtimeDone, $runtime
    Invoke-Native uv @('python', 'install', '--quiet', '--no-bin', $PythonVersion)
    $base = Split-Path (& uv python find --managed-python --no-project $PythonVersion)
    $target = (Get-Item -LiteralPath $base).ResolveLinkTarget($true) # uv may name a link to the patch version
    Copy-Item -Recurse -LiteralPath ($target ? $target.FullName : $base) -Destination $runtime
    Remove-Tree "$runtime/Lib/EXTERNALLY-MANAGED"

    # --no-config: the project's constraint-dependencies carry no hashes and are already resolved into uv.lock.
    Invoke-Native uv @('pip', 'install', '--quiet', '--no-config', '--python', $python, '--require-hashes', '--no-deps',
        '--only-binary', ':all:', '-r', (Get-Requirements))
    Write-Host "   installed: $(Get-TreeSize $runtime)"

    Remove-DeadWeight
    Copy-VisualCppRuntime

    Get-ChildItem $runtime -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
    Build-Bytecode "$runtime/Lib" -Tolerant # a few packages ship templates that are not valid Python
    Set-Content $runtimeDone $PythonVersion
    Write-Host "   pruned and compiled: $(Get-TreeSize $runtime)"
}

# Several extension modules (cvxpy, osqp, onnxruntime) expect the Visual C++ runtime on the machine, and a new PC does not
# have it. Beside python.exe every module finds it. All four files come from the same release, this machine's own, which
# the C++ build tools installed; a newer release runs everything that was built with an older one.
function Copy-VisualCppRuntime {
    $oldest = (Get-Item "$runtime/Lib/site-packages/sklearn/.libs/msvcp140.dll").VersionInfo.FileVersionRaw # a recent wheel
    foreach ($name in 'msvcp140', 'msvcp140_1', 'vcruntime140', 'vcruntime140_1') {
        $file = Get-Item "$env:SystemRoot/System32/$name.dll" -ErrorAction Ignore
        if (-not $file -or $file.VersionInfo.FileVersionRaw -lt $oldest) {
            throw "$name.dll $oldest or newer is needed: install the current Visual C++ Redistributable (x64)"
        }
        Copy-Item $file $runtime
    }
}

function Remove-DeadWeight {
    $site = "$runtime/Lib/site-packages"
    # Python itself: Tk and what needs it, pip, the headers and import libraries, launchers that hold this machine's paths.
    Remove-Tree (@('include', 'libs', 'tcl', 'Scripts', 'Lib/idlelib', 'Lib/tkinter', 'Lib/turtledemo', 'Lib/turtle.py',
            'Lib/ensurepip', 'Lib/lib2to3', 'Lib/test') | ForEach-Object { "$runtime/$_" })
    Get-ChildItem "$runtime/DLLs" -File | Where-Object Name -Match '^(_test.*|_ctypes_test|_tkinter|tcl86t|tk86t)\.' | Remove-Item
    Get-ChildItem $site -Directory | Where-Object Name -Match '^pip(-.*)?$' | Remove-Item -Recurse -Force

    Remove-Tree (@(
            # pywin32 beyond the win32 modules, of which portalocker uses win32file.
            'pythonwin', 'win32com', 'win32comext', 'adodbapi', 'isapi', 'win32/Demos', 'win32/scripts', 'PyWin32.chm',
            'rdkit/Contrib', 'rdkit-stubs',
            'pyarrow/include', 'pyarrow/src',
            # Arrow's RPC server and query-plan format; Parquet and Feather do not use them.
            'pyarrow/arrow_flight.dll', 'pyarrow/arrow_python_flight.dll', 'pyarrow/flight.py',
            'pyarrow/arrow_substrait.dll', 'pyarrow/substrait.py',
            'cv2/opencv_videoio_ffmpeg4100_64.dll', # opens video files; images do not need it
            'onnxruntime/transformers', 'onnxruntime/quantization', 'onnxruntime/tools' # they prepare models
        ) | ForEach-Object { "$site/$_" })
    Get-ChildItem "$site/pyarrow" -File | Where-Object Name -Match '^(_flight|_substrait|_pyarrow_cpp_tests)\.' | Remove-Item

    # Folders named exactly tests or test. `testing` (numpy, sympy, matplotlib) is imported at run time and stays.
    Get-ChildItem $site -Recurse -Directory | Where-Object Name -In 'tests', 'test' |
        Sort-Object { $_.FullName.Length } | ForEach-Object { Remove-Tree $_.FullName }
    # Sources and import libraries for compiling extensions, and type stubs.
    $extensions = '.h', '.hpp', '.hxx', '.c', '.cc', '.cpp', '.pyx', '.pxd', '.pxi', '.f', '.f90', '.lib', '.pdb', '.pyi'
    Get-ChildItem $site -Recurse -File | Where-Object Extension -In $extensions | Remove-Item -Force
}

function Build-Backend {
    Remove-Tree $backend
    # Tracked files and new files that git does not ignore: never a local .env, database or cache.
    $files = & git -C $repo -c core.quotePath=false ls-files --cached --others --exclude-standard -- app tribos
    if ($LASTEXITCODE) { throw 'git ls-files failed' }
    # The benchmark harness and the outer loop are developer tools. The app reads only the loop's configuration.
    $config = 'tribos/evolve/__init__.py', 'tribos/evolve/config.py', 'tribos/evolve/harness_config.yaml'
    $shipped = $files | Where-Object { $_ -notlike 'tribos/evals/*' -and $_ -notlike 'tribos/eval/*' -and ($_ -notlike 'tribos/evolve/*' -or $_ -in $config) }
    foreach ($file in $shipped) {
        $source = Join-Path $repo $file
        if (-not (Test-Path -LiteralPath $source)) { continue } # deleted but not yet committed
        $target = Join-Path $backend $file
        [IO.Directory]::CreateDirectory((Split-Path $target)) | Out-Null
        [IO.File]::Copy($source, $target)
    }
    # Run manifests record the hash of the lock file (tribos/provenance/run_manifest.py).
    Copy-Item "$repo/uv.lock", "$repo/pyproject.toml", "$repo/LICENSE", "$repo/NOTICE" $backend
    # importlib.metadata.version('tribos') reads this.
    $version = Get-ProjectVersion
    $info = New-Item -ItemType Directory "$backend/tribos-$version.dist-info"
    Set-Content "$info/METADATA" "Metadata-Version: 2.1`nName: tribos`nVersion: $version"
    Build-Bytecode $backend
}

function Test-Stage {
    Invoke-Native $python @('-I', "$PSScriptRoot/check_runtime.py", $backend)
    # The installer is not long-path aware: %LOCALAPPDATA%\Tribos\ takes up to 60 characters of the 259.
    $longest = [IO.Directory]::EnumerateFiles($stage, '*', 'AllDirectories') |
        ForEach-Object { $_.Substring($stage.Length + 1) } | Sort-Object Length | Select-Object -Last 1
    Write-Host "   longest path: $($longest.Length) characters"
    if ($longest.Length -gt 195) { throw "Too long to install under a long user name: $longest" }
}

function Build-Installer {
    if (-not (Test-Path "$repo/web/out/index.html")) { throw 'web/out has no index.html: run without -SkipUi first' }
    if (-not (Test-Path "$PSScriptRoot/node_modules")) { Invoke-Native npm @('ci') $PSScriptRoot }
    $output = Join-Path $env:CARGO_TARGET_DIR 'release/bundle/nsis'
    # Cargo also copies the resources beside the executable, but never deletes there what is gone from the stage.
    Remove-Tree $output, "$env:CARGO_TARGET_DIR/release/runtime", "$env:CARGO_TARGET_DIR/release/backend"
    $arguments = @('tauri', 'build', '--config', 'src-tauri/tauri.bundle.conf.json')
    if ($CertificateThumbprint) {
        # The time stamp keeps the signature valid after the certificate has expired. Only a hash is sent for it.
        $signing = Join-Path $build 'signing.conf.json'
        @{ bundle = @{ windows = @{ certificateThumbprint = $CertificateThumbprint; digestAlgorithm = 'sha256'
                    timestampUrl = 'http://timestamp.digicert.com'; tsp = $true } } } | ConvertTo-Json -Depth 5 | Set-Content $signing
        $arguments += '--config', $signing
    }
    Invoke-Native npx $arguments $PSScriptRoot
    foreach ($file in Get-ChildItem $output -Filter *.exe) {
        if ($CertificateThumbprint) {
            $signature = Get-AuthenticodeSignature $file.FullName
            if ($signature.SignerCertificate.Thumbprint -ne $CertificateThumbprint -or -not $signature.TimeStamperCertificate -or
                $signature.Status -in 'NotSigned', 'HashMismatch') { throw "$($file.Name) is not signed as asked: $($signature.StatusMessage)" }
        }
        Write-Host ("`n{0}`n{1:n1} MB, SHA-256 {2}" -f $file.FullName, ($file.Length / 1e6), (Get-FileHash $file).Hash) -ForegroundColor Green
    }
}

$total = [Diagnostics.Stopwatch]::StartNew()
if ($CertificateThumbprint -and -not (Get-ChildItem Cert:\CurrentUser\My |
            Where-Object { $_.Thumbprint -eq $CertificateThumbprint -and $_.HasPrivateKey })) {
    throw "Cert:\CurrentUser\My has no certificate $CertificateThumbprint with a private key"
}
foreach ($tool in 'git', 'uv', 'npx', 'cargo') {
    if (-not (Get-Command $tool -ErrorAction Ignore)) { throw "$tool is not on the PATH (see desktop/README.md)" }
}
$shellVersion = (Get-Content "$PSScriptRoot/src-tauri/tauri.conf.json" -Raw | ConvertFrom-Json).version
if ($shellVersion -like '*.json') { # Tauri reads the version from that file
    $shellVersion = (Get-Content "$PSScriptRoot/src-tauri/$shellVersion" -Raw | ConvertFrom-Json).version
}
if ($shellVersion -ne (Get-ProjectVersion)) {
    throw "The app would have version $shellVersion, but pyproject.toml has $(Get-ProjectVersion): make them equal"
}
$free = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($repo)).AvailableFreeSpace
if ($free -lt 6GB) { throw ('Only {0:n1} GB free on {1}; the build needs 6 GB' -f ($free / 1GB), [IO.Path]::GetPathRoot($repo)) }

if (-not $SkipUi) { Invoke-Stage 'ui' { Build-Ui } }
if (-not $SkipRuntime) { Invoke-Stage 'runtime' { Build-Runtime } }
elseif (-not (Test-Path $runtimeDone)) { throw 'There is no complete staged runtime: run without -SkipRuntime' }
Invoke-Stage 'backend' { Build-Backend }
if (-not $SkipCheck) { Invoke-Stage 'check' { Test-Stage } }
if (-not $StageOnly) { Invoke-Stage 'bundle' { Build-Installer } }
Write-Host ('Done in {0:n0} s' -f $total.Elapsed.TotalSeconds)
