"""Exercise Prepare's actual PowerShell branch at its pip process boundary."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("powershell") is None, reason="Windows setup script")
def test_prepare_installs_complete_frozen_non_torch_environment():
    root = Path(__file__).resolve().parents[2]
    # Execute the real Prepare body, replacing only external process execution.
    # Never create a venv or invoke pip against the user's existing environment.
    harness = r"""
param($RepoRoot)
$repo = $RepoRoot
$python = 'Record-Install'
$script:installs = @()
function Test-Path { return $true }
function Record-Install {
    $script:installs += ,@($args | ForEach-Object { "$_" })
    $global:LASTEXITCODE = 0
}
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    (Join-Path $repo 'scripts/setup_ch10_training.ps1'), [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw 'Setup script has parse errors' }
$branch = $ast.Find({ param($node)
    $node -is [System.Management.Automation.Language.IfStatementAst] -and
    $node.Clauses[0].Item1.Extent.Text -eq '$Action -eq ''Prepare'''
}, $true)
& ([scriptblock]::Create($branch.Clauses[0].Item2.Extent.Text.TrimStart('{').TrimEnd('}')))
ConvertTo-Json -InputObject @($script:installs) -Depth 5 -Compress
"""
    # A command argument, not a generated executable/source file.
    command = "& {" + harness + "} '" + str(root).replace("'", "''") + "'"
    process = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                             capture_output=True, text=True, check=True)
    commands = json.loads(process.stdout)
    installed = []
    for command in commands:
        command = [str(arg) for arg in command]
        assert "--no-deps" in command, "Prepare must never resolve/install CPU torch implicitly"
        if "-r" in command:
            installed.extend(Path(command[command.index("-r") + 1]).read_text().splitlines())
        installed.extend(arg for arg in command if "==" in arg)
    actual = {line.strip() for line in installed if line.strip() and not line.startswith("#")}
    expected = {line for line in (root / "requirements/ch10-training-lock.txt").read_text().splitlines()
                if line and not line.startswith(("#", "torch=="))}
    assert actual == expected
    assert not any(line.lower().startswith("torch") for line in actual)
