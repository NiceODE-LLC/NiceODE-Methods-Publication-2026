#!/bin/bash
set -e # Exit immediately if a command exits with a non-zero status.

echo "--- Installing Python dependencies ---"
cd /workspaces/PK-Analysis 
poetry install

echo "--- Installing R dependencies ---"
# Use renv to restore the exact environment from renv.lock
# prompt = FALSE is required so the background script doesn't hang waiting for a [y/N] user input
R -e 'renv::restore(prompt = FALSE)'

echo "--- Post-start setup complete ---"