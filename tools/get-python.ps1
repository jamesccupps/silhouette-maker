# Gets a Python for Silhouette Maker alone, into ".python" in the app's folder.
# Run by setup.bat when the PC has no Python the app can use. Nothing is
# installed on the PC: deleting the folder removes it again.
#
# The files are the "python" package the Python Software Foundation publishes
# on nuget.org (the full Python, with venv and pip). Before it is used, the
# program must carry the Foundation's signature.
param(
    [string]$Into = (Join-Path (Split-Path $PSScriptRoot -Parent) '.python'),
    [string]$Series = '3.13'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # the progress bar makes downloads many times slower
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$work = Join-Path ([IO.Path]::GetTempPath()) ("silhouette-python-" + [Guid]::NewGuid().ToString('N'))
try {
    $all = (Invoke-RestMethod 'https://api.nuget.org/v3-flatcontainer/python/index.json').versions
    $ver = $all | Where-Object { $_ -match ('^' + [regex]::Escape($Series) + '\.\d+$') } |
        Sort-Object { [version]$_ } | Select-Object -Last 1
    if (-not $ver) { throw "nuget.org lists no Python $Series." }

    Write-Host "Downloading Python $ver ..."
    New-Item -ItemType Directory -Path $work | Out-Null
    $zip = Join-Path $work 'python.zip'
    Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/python/$ver/python.$ver.nupkg" -OutFile $zip -UseBasicParsing

    Write-Host 'Unpacking ...'
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $work 'pkg')
    $got = Join-Path $work 'pkg\tools'
    $exe = Join-Path $got 'python.exe'
    if (-not (Test-Path -LiteralPath $exe)) { throw 'The download does not hold Python.' }

    $sig = Get-AuthenticodeSignature -LiteralPath $exe
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
        throw 'The downloaded Python is not signed by the Python Software Foundation. It was not kept.'
    }
    & $exe -c 'import venv, ensurepip'
    if ($LASTEXITCODE -ne 0) { throw 'The downloaded Python cannot make an environment.' }

    if (Test-Path -LiteralPath $Into) { Remove-Item -LiteralPath $Into -Recurse -Force }
    Move-Item -LiteralPath $got -Destination $Into
    Write-Host "Python $ver is in $Into"
    exit 0
}
catch {
    Write-Host ''
    Write-Host "Python could not be downloaded: $($_.Exception.Message)"
    exit 1
}
finally {
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue }
}
