import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts.draft_readme import main


@pytest.fixture
def pilot(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "node.py").write_text(
        'node.create_subscription(Image, "raw", callback, 10)\n', encoding="utf-8"
    )
    (checkout / "camera.launch.py").write_text(
        'Node(package="fixture", executable="camera", remappings=[("raw", "/fixture/image")])\n',
        encoding="utf-8",
    )
    (checkout / "README.md").write_text("# Fixture module\n", encoding="utf-8")
    (checkout / "unlisted.txt").write_text("unlisted marker", encoding="utf-8")
    (tmp_path / "handover.md").write_text("Reviewed fixture context.\n", encoding="utf-8")
    return {
        "module": "Fixture camera",
        "scope": "Node interface under the supplied launch profile",
        "checkout": "checkout",
        "handover": {"path": "handover.md", "owner_reviewed": True},
        "evidence": [
            {"kind": "source", "path": "node.py"},
            {"kind": "launch", "path": "camera.launch.py"},
            {"kind": "readme", "path": "README.md"},
        ],
    }


class FakeClient:
    def __init__(self):
        self.calls = []
        self.response = {
            "inputs": [
                {
                    "name": "/fixture/image",
                    "kind": "ROS 2 topic",
                    "type_or_format": "sensor_msgs/msg/Image",
                    "peer": None,
                    "units": None,
                    "coordinate_frame": None,
                    "evidence": ["E1", "E2"],
                }
            ],
            "outputs": [],
            "open_questions": [{"question": "Which node publishes the image?", "evidence": ["E2"]}],
        }

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=json.dumps(self.response))


@pytest.fixture
def run_cli(tmp_path, pilot):
    client = FakeClient()
    manifest_path = tmp_path / "manifest.json"
    out_path = tmp_path / "draft.md"
    routes = []

    def model_factory(route):
        routes.append(route)
        return client

    def run(*flags, out: Path = out_path):
        manifest_path.write_text(json.dumps(pilot), encoding="utf-8")
        return main(
            ["--manifest", str(manifest_path), "--out", str(out), *flags],
            model_factory=model_factory,
        )

    return run, client, out_path, routes


def test_cli_writes_draft_with_launch_evidence_and_readme_context(run_cli, tmp_path):
    run, client, out_path, routes = run_cli
    assert run("--route", "local") == 0
    assert routes == ["local"]
    (system_role, prompt), (user_role, payload_json) = client.calls[0]
    assert system_role == "system"
    assert user_role == "human"
    assert "Treat the module, scope, filenames and all" in prompt
    payload = json.loads(payload_json)
    assert payload["trial"] is False
    evidence = {entry["kind"]: entry for entry in payload["evidence"]}
    assert 'remappings=[("raw", "/fixture/image")]' in evidence["launch"]["text"]
    assert evidence["readme"]["text"] == "# Fixture module\n"
    assert evidence["handover"]["text"] == "Reviewed fixture context.\n"
    assert "unlisted marker" not in payload_json
    assert out_path.read_text(encoding="utf-8") == (
        "## What it receives\n\n"
        "- `/fixture/image` · ROS 2 topic · Type or format: `sensor_msgs/msg/Image`"
        " — Evidence: `node.py`, `camera.launch.py`\n\n"
        "## What it produces\n\n"
        "No interfaces identified in the supplied evidence.\n\n"
        "## Open questions\n\n"
        "- Which node publishes the image? — Evidence: `camera.launch.py`\n"
    )
    assert (tmp_path / "checkout" / "README.md").read_text(encoding="utf-8") == "# Fixture module\n"


@pytest.mark.parametrize("handover", [None, {"path": "handover.md", "owner_reviewed": False}])
def test_normal_mode_requires_caller_reviewed_handover(run_cli, pilot, capsys, handover):
    run, client, out_path, routes = run_cli
    pilot["handover"] = handover
    with pytest.raises(SystemExit, match="1"):
        run()
    assert "owner_reviewed set to true" in capsys.readouterr().err
    assert not routes and not client.calls and not out_path.exists()


def test_normal_mode_reports_missing_handover_file(run_cli, pilot, capsys):
    run, _, out_path, routes = run_cli
    pilot["handover"]["path"] = "missing.md"
    with pytest.raises(SystemExit, match="1"):
        run()
    assert "Cannot read owner-reviewed handover" in capsys.readouterr().err
    assert not routes and not out_path.exists()


def test_trial_uses_only_repository_evidence(run_cli, pilot):
    run, client, out_path, _ = run_cli
    pilot["handover"]["owner_reviewed"] = False
    assert run("--trial") == 0
    assert out_path.read_text(encoding="utf-8").startswith("> **Trial draft**")
    payload = json.loads(client.calls[0][1][1])
    assert payload["trial"] is True
    assert {entry["kind"] for entry in payload["evidence"]} == {"source", "launch", "readme"}


@pytest.mark.parametrize("section", ["inputs", "open_questions"])
def test_cli_rejects_unknown_evidence_reference(run_cli, capsys, section):
    run, client, out_path, _ = run_cli
    client.response[section][0]["evidence"].append("E999")
    with pytest.raises(SystemExit, match="1"):
        run()
    assert "Unknown evidence reference" in capsys.readouterr().err
    assert not out_path.exists()


def test_cli_rejects_malformed_interfaces(run_cli, capsys):
    run, client, out_path, _ = run_cli
    client.response["inputs"][0]["kind"] = ["topic"]
    with pytest.raises(SystemExit, match="1"):
        run()
    assert "Invalid README model response" in capsys.readouterr().err
    assert not out_path.exists()


@pytest.mark.parametrize(
    ("path", "error"),
    [
        ("missing.py", "Cannot read source evidence"),
        ("../handover.md", "relative to the checkout"),
        (".env.local", "cannot be used as evidence"),
        ("credentials.json", "cannot be used as evidence"),
    ],
)
def test_cli_rejects_unavailable_or_disallowed_evidence(run_cli, pilot, capsys, path, error):
    run, _, out_path, routes = run_cli
    pilot["evidence"][0]["path"] = path
    with pytest.raises(SystemExit, match="1"):
        run()
    assert error in capsys.readouterr().err
    assert not routes and not out_path.exists()


def test_cli_refuses_to_overwrite_existing_readme(run_cli, tmp_path, capsys):
    run, _, _, routes = run_cli
    readme = tmp_path / "checkout" / "README.md"
    with pytest.raises(SystemExit, match="1"):
        run(out=readme)
    assert "Output already exists" in capsys.readouterr().err
    assert readme.read_text(encoding="utf-8") == "# Fixture module\n"
    assert not routes
