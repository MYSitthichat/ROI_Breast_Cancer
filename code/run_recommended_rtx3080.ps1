#Requires -Version 5.1
<#
.SYNOPSIS
  One-shot A->E runner for Draft 2 on RTX 3080 (auto-locks LR and ROI size).

.EXAMPLE
  .\run_recommended_rtx3080.ps1
  .\run_recommended_rtx3080.ps1 -SmokeTest
  .\run_recommended_rtx3080.ps1 -StopAfter B
#>
param(
    [ValidateSet("A", "B", "C", "D", "E")]
    [string]$StopAfter = "E",
    [switch]$SmokeTest,
    [switch]$ForceTest
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$argList = @("script_run_all.py", "--stop-after", $StopAfter, "--progress-bar")
if ($SmokeTest) { $argList += "--smoke-test" }
if ($ForceTest) { $argList += "--force-test" }

Write-Host "Running: python $($argList -join ' ')" -ForegroundColor Cyan
& python @argList
if ($LASTEXITCODE -ne 0) { throw "script_run_all.py failed" }
Write-Host "Done." -ForegroundColor Green
