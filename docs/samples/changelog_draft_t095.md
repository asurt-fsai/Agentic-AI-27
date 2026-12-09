# Changelog Draft — Repository assistant v1

> **Draft only (`T095`):** Review and edit before committing. This helper never commits, merges, or pushes.

## Features
- **github:** webhook service, git reader, and deploy fixes (`1c28bff1e58c`)

## Fixes
- **github:** app needs pull_requests write to comment on a PR (`c9d66e800cd3`)
- **github:** log the reason when GitHub refuses a request (`03442856fc31`)
- **github:** shared rules, no auto-post, deny list, least privilege (`f4659e9174a0`)

## Documentation
- **github:** record the trial results in the runbook (`8edce3c6606a`)

## Tests & CI
- **github:** make the oversized webhook body test deterministic (`bf6763709a3b`)
- **github:** do not use tomllib, the project supports Python 3.10 (`da273d91e3a0`)

## Maintenance
- **github:** satisfy ruff formatting checks (`60daa3d7e748`)
Nothing was changed: this is a draft for a person to read.
