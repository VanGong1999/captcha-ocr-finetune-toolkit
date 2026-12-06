@echo off
setlocal
if defined INVOICE_VERIFIER_PYTHON (
  "%INVOICE_VERIFIER_PYTHON%" "%~dp0launcher.py" %*
) else (
  py -3 "%~dp0launcher.py" %*
)
