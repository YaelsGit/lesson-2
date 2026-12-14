$ErrorActionPreference = "Stop"
$secureKey = $null
$keyPointer = [IntPtr]::Zero

try {
    $secureKey = Read-Host "Paste a NEW Anthropic API key here (input is hidden)" -AsSecureString
    $keyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
    $env:ANTHROPIC_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPointer)

    Push-Location $PSScriptRoot
    try {
        Write-Host "`n=== Running all answer checks ==="
        & ".\.venv\Scripts\python.exe" eval_answers.py --chunker headings --mode hybrid --current-only
        if ($LASTEXITCODE -ne 0) {
            throw "Answer evaluation failed (exit code $LASTEXITCODE)."
        }

        Write-Host "`n=== Checking question 15 with prompt-injection defense ==="
        & ".\.venv\Scripts\python.exe" eval_answers.py --chunker headings --mode hybrid --current-only --only 15 --defend
        if ($LASTEXITCODE -ne 0) {
            throw "Question 15 defense check failed (exit code $LASTEXITCODE)."
        }
    }
    finally {
        Pop-Location
    }
}
catch {
    Write-Host "`nRun stopped: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Share only the error text, never the API key." -ForegroundColor Yellow
    exit 1
}
finally {
    Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
    if ($keyPointer -ne [IntPtr]::Zero) {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPointer)
    }
    if ($null -ne $secureKey) {
        $secureKey.Dispose()
    }
}