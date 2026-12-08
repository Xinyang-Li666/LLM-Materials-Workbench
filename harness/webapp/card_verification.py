"""Local project-owner verification via the Windows user-consent broker."""

import os
import subprocess
from pathlib import Path


def verify_owner(message):
    if os.name != "nt":
        return False
    # All dynamic text is data, never PowerShell source.
    script = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$t = [Windows.Security.Credentials.UI.UserConsentVerifier,Windows.Security.Credentials.UI,ContentType=WindowsRuntime]
$resultType = [Windows.Security.Credentials.UI.UserConsentVerificationResult,Windows.Security.Credentials.UI,ContentType=WindowsRuntime]
$method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
 $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and
 $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
$task = $method.MakeGenericMethod($resultType).Invoke($null,@($t::RequestVerificationAsync($env:MATERIALS_CARD_DECISION)))
if ($task.GetAwaiter().GetResult().ToString() -ceq 'Verified') {exit 0}
exit 1
"""
    exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        reply = subprocess.run([str(exe), "-NoProfile", "-NonInteractive", "-Command", script],
                               env=os.environ | {"MATERIALS_CARD_DECISION": message},
                               capture_output=True, timeout=90, creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return reply.returncode == 0
