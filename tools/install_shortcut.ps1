# Creates "Race Engineer" shortcuts on the Desktop and in the Start menu.
# Run:  powershell -ExecutionPolicy Bypass -File tools\install_shortcut.ps1
$root = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path $root ".venv\Scripts\pythonw.exe"
$icon = Join-Path $root "assets\engineer.ico"
if (-not (Test-Path $pythonw)) { throw "Missing $pythonw - create the venv first (see README)." }

$shell = New-Object -ComObject WScript.Shell
$targets = @(
    (Join-Path ([Environment]::GetFolderPath('Desktop')) "Race Engineer.lnk"),
    (Join-Path ([Environment]::GetFolderPath('Programs')) "Race Engineer.lnk")
)
foreach ($path in $targets) {
    $lnk = $shell.CreateShortcut($path)
    $lnk.TargetPath = $pythonw
    $lnk.Arguments = "-m engineer.gui"
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation = "$icon,0"
    $lnk.Description = "AI race engineer for LMU, F1 25 and iRacing"
    $lnk.Save()
    Write-Output "created $path"
}
