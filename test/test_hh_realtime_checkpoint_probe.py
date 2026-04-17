from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.time_dynamics.hh_realtime_checkpoint_probe import main as probe_main


class _StubController:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def debug_probe_exact_v1(self, **kwargs):
        self.calls.append(dict(kwargs))
        force_stay = [int(x) for x in kwargs.get("force_stay_checkpoints", ())]
        return {
            "mode": "exact_v1_debug_probe",
            "probe_checkpoints": [int(x) for x in kwargs.get("probe_checkpoints", ())],
            "force_stay_checkpoints": force_stay,
            "checkpoints": [
                {
                    "checkpoint_index": 74,
                    "forced_stay_applied": bool(force_stay),
                }
            ],
        }


def test_hh_realtime_checkpoint_probe_cli_writes_scenarios(
    monkeypatch,
    tmp_path: Path,
) -> None:
    controllers: list[_StubController] = []

    def _fake_bundle(args):
        del args
        controller = _StubController()
        controllers.append(controller)
        return {
            "loaded": {"stub": True},
            "cfg": {"mode": "exact_v1"},
            "oracle_config": None,
            "drive_config": None,
            "controller": controller,
        }

    monkeypatch.setattr(
        "pipelines.time_dynamics.hh_realtime_checkpoint_probe.build_controller_bundle_from_args",
        _fake_bundle,
    )
    output_json = tmp_path / "probe.json"
    exit_code = probe_main(
        [
            "--artifact-json",
            str(tmp_path / "artifact.json"),
            "--output-json",
            str(output_json),
            "--probe-checkpoints",
            "74,103",
            "--force-stay-checkpoints",
            "74",
        ]
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert int(exit_code) == 0
    assert payload["probe_checkpoints"] == [74, 103]
    assert payload["requested_force_stay_checkpoints"] == [74]
    assert [item["scenario_name"] for item in payload["scenarios"]] == [
        "actual_prefix",
        "force_stay_74",
    ]
    assert len(controllers) == 2
    assert controllers[0].calls[0]["force_stay_checkpoints"] == ()
    assert controllers[1].calls[0]["force_stay_checkpoints"] == (74,)
