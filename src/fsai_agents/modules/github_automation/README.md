# GitHub automation

## Draft a module README

After installing the project with `python -m pip install -e ".[dev]"`, copy the
[Perception Camera manifest example](../../../../configs/perception-camera.example.json)
to `configs/perception-camera.json`. Replace the placeholders with paths for the
checkout and review scope. Use a separate manifest for each module.

Collect these files from the target checkout. Use checkout-relative paths, with
one entry per file. Include only files needed for the selected scope.

| Manifest kind | Evidence to list |
| --- | --- |
| `source` | Node or component code that defines inputs, outputs, and parameter defaults. Include peers when their code establishes who produces or consumes an interface. |
| `launch` | The launch entry point and any included launch files that affect remappings, namespaces, or launch arguments. |
| `config` | Runtime parameter files and configuration that affect the selected profiles, names, units, or frames. |
| `message_definition` | Relevant definitions of messages, services, or actions available in the checkout. |
| `readme` | The existing module README, if present, for terminology and context. |

List the handover separately using a path relative to the manifest or an absolute
path. Set `handover.owner_reviewed` to `true` once the module owner has reviewed
it. The flag records the caller's declaration. Omit example entries that do
not apply. Keep at least one repository evidence entry. Use UTF-8 text files
and select evidence cleared for the model endpoint, with any embedded credentials
removed. The drafter blocks environment files and recognizable credential paths.

Run from the Agentic-AI-27 checkout using a new output path.

```powershell
python scripts/draft_readme.py --manifest configs/perception-camera.json --out drafts/perception-camera.md
```

The default model route is `MODEL_MAIN_ROUTE` or `api`. The API route uses
`OPENROUTER_API_KEY` and the optional `MODEL_OPENROUTER_NAME` override. Use
`--route local` with a running Ollama instance and an installed model. The
core model factory reads `OLLAMA_URL` and `MODEL_LOCAL_NAME`. Choose a model
with enough context for the listed evidence and reliable JSON output.
The chosen model endpoint receives the selected file contents.

While the reviewed handover is pending, run with `--trial`. This uses only
repository evidence and labels the output as a trial. The handover field can be
omitted in that mode.

```powershell
python scripts/draft_readme.py --manifest configs/perception-camera.json --out drafts/perception-camera-trial.md --trial
```

## Review and acceptance

Review the proposal against its cited files and check that names reflect the
selected launch profiles, remappings, and namespaces. Confirm directions, types,
units, and frames, and resolve or retain the open questions. Incorporate the
reviewed sections into the target README in a docs-only PR and ask the module
owner for explicit approval there. The CLI creates a separate file and rejects
existing output paths.

The first pilot is one reviewable Perception Camera draft. Roadmap acceptance
requires four distinct module READMEs, each explicitly approved by its respective
owner.
