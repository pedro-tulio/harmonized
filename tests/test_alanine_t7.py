"""Test the T7 preflight without mounting a disk or starting OpenMM."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tutorial import alanine_t7 as campaign


class T7MountTests(unittest.TestCase):
    def test_run_never_reaches_launcher_with_unsafe_mount(self):
        valid = {"target": str(campaign.MOUNT), "uuid": campaign.UUID,
                 "fstype": "ext4", "options": "rw,nosuid"}
        cases = [
            (None, "not mounted"),
            ({**valid, "target": "/run/media/USER/other"}, "Unexpected disk"),
            ({**valid, "uuid": "replacement"}, "Unexpected disk"),
            ({**valid, "fstype": "exfat"}, "Unexpected filesystem"),
            ({**valid, "options": "ro,nosuid"}, "not writable"),
        ]
        for mount, diagnostic in cases:
            with self.subTest(mount=mount), patch.object(
                campaign.subprocess, "run", return_value=SimpleNamespace(
                    returncode=int(mount is None), stdout=json.dumps({"filesystems": [mount]})),
            ), patch.object(
                sys, "argv", ["alanine_t7", "run", "--time", "250", "--run-replicas", "all"],
            ), patch.object(campaign.alanine_cuda, "main") as launch:
                with self.assertRaisesRegex(RuntimeError, diagnostic):
                    campaign.main()
                launch.assert_not_called()

    def test_guard_accepts_writable_ext4_and_rejects_redirected_campaign(self):
        with TemporaryDirectory() as directory:
            mount = Path(directory).resolve()
            destination = mount / "pyAdMD" / "campaign"
            record = {"target": str(mount), "uuid": campaign.UUID, "fstype": "ext4",
                      "options": "rw,relatime"}
            with patch.object(campaign, "MOUNT", mount), patch.object(
                campaign, "CAMPAIGN", destination,
            ), patch.object(campaign.subprocess, "run", return_value=SimpleNamespace(
                returncode=0, stdout=json.dumps({"filesystems": [record]}),
            )):
                campaign.require_t7()
                (mount / "elsewhere").mkdir()
                destination.parent.symlink_to(mount / "elsewhere", target_is_directory=True)
                with self.assertRaisesRegex(RuntimeError, "must not redirect"):
                    campaign.require_t7()


class EnergyRoutingTests(unittest.TestCase):
    def test_t7_propagates_energy_to_distinct_directories(self):
        with TemporaryDirectory() as directory:
            mount = Path(directory).resolve()
            reference = mount / "pyAdMD" / "reference"
            energies = (0.125, 0.1875, 0.25)
            targets = [reference, *(reference.parent / name for name in campaign.PILOT_DIRECTORIES.values())]
            for target in targets:
                (target / "rep-struct-list").mkdir(parents=True)
                (target / "rep-struct-list/ensemble.json").touch()
            record = {"target": str(mount), "uuid": campaign.UUID, "fstype": "ext4", "options": "rw"}
            with patch.object(campaign, "MOUNT", mount), patch.object(campaign, "CAMPAIGN", reference), \
                    patch.object(campaign.subprocess, "run", return_value=SimpleNamespace(
                        returncode=0, stdout=json.dumps({"filesystems": [record]}))):
                for energy, target in zip(energies, targets, strict=True):
                    argv = ["alanine_t7", "run", "--time", "250", "--run-replicas", "5", "13"]
                    if energy != .125:
                        argv.extend(["--energy", str(energy)])
                    def check_forwarding():
                        self.assertIn(str(target / "inputs"), sys.argv)
                        self.assertEqual(sys.argv[sys.argv.index("--out") + 1], str(target))
                        self.assertEqual(float(sys.argv[sys.argv.index("--energy") + 1]), energy)
                        self.assertEqual(sys.argv[-2:], ["5", "13"])
                    with patch.object(sys, "argv", argv), patch.object(
                        campaign.alanine_cuda, "main", side_effect=check_forwarding,
                    ) as launch:
                        campaign.main()
                        launch.assert_called_once()


class EnergyCompatibilityTests(unittest.TestCase):
    def test_pilot_requires_matching_energy_ensemble_selection_and_checkpoint(self):
        from contextlib import chdir
        from pyadmd.io.checkpoints import file_digest, publish_checkpoint

        validate = campaign.alanine_cuda.validate_energy
        with TemporaryDirectory() as directory:
            out = Path(directory)
            validate(out, 0.125, [13])
            with self.assertRaisesRegex(ValueError, "dedicated prepared pilot"):
                validate(out, .1875, [13])

            ensemble = out / "rep-struct-list/ensemble.json"
            ensemble.parent.mkdir()
            ensemble.write_text("{}")
            plan = {"energy_kcal_mol": .1875, "replicas": [5, 13],
                    "ensemble_manifest_sha256": file_digest(ensemble)}
            (out / "pilot-plan.json").write_text(json.dumps(plan))
            validate(out, .1875, [13])
            for energy, replicas in ((.125, [13]), (.25, [13]), (.1875, [22])):
                with self.subTest(energy=energy, reps=replicas), self.assertRaisesRegex(ValueError, "pilot plan"):
                    validate(out, energy, replicas)
            ensemble.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "pilot plan"):
                validate(out, .1875, [13])
            ensemble.write_text("{}")

            rep = out / "rep13"
            rep.mkdir()
            with chdir(rep):
                publish_checkpoint(100, {"settings": {"energy": .1875}}, lambda: None, 2)
            validate(out, .1875, [13])
            with chdir(rep):
                publish_checkpoint(200, {"settings": {"energy": .25}}, lambda: None, 2)
            with self.assertRaisesRegex(ValueError, "checkpoint for replica 13"):
                validate(out, .1875, [13])


class StudyCompatibilityTests(unittest.TestCase):
    def test_cross_protocol_checkpoints_are_rejected(self):
        from pyadmd.io.checkpoints import file_digest

        cuda = campaign.alanine_cuda
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ensemble = root / "rep-struct-list/ensemble.json"
            ensemble.parent.mkdir()
            ensemble.write_text("{}")
            plan = {
                "energy_kcal_mol": .1875, "time_ps": 250, "replicas": [13],
                "q_rotation_deg": 5., "ensemble_manifest_sha256": file_digest(ensemble),
            }
            study = root / "study-plan.json"
            pilot = root / "pilot-plan.json"
            for requested in cuda.PROTOCOLS:
                plan_path = pilot if requested == "full" else study
                if requested != "full":
                    plan["requested_protocol"] = cuda.STUDY_PROTOCOLS[requested]
                plan_path.write_text(json.dumps(plan))
                for saved in cuda.PROTOCOLS:
                    with self.subTest(requested=requested, saved=saved), patch.object(
                        cuda, "latest_checkpoint", return_value=root / "checkpoint",
                    ), patch.object(cuda, "verify_checkpoint", return_value={"settings": {
                        "energy": .1875, "parameters": {} if saved == "full" else {
                            "study_protocol": saved,
                            **({"excitation_convention": cuda.MASS_WEIGHTED_CONVENTION}
                               if saved == cuda.CORRECTED_RIGID_PROTOCOL else {}),
                        }
                    }}):
                        if requested == saved:
                            cuda.validate_energy(root, .1875, [13], protocol=requested, time=250)
                        else:
                            with self.assertRaisesRegex(ValueError, "Protocol differs from the checkpoint"):
                                cuda.validate_energy(root, .1875, [13], protocol=requested, time=250)
                plan_path.unlink()

    def test_corrected_protocol_requires_checkpoint_convention(self):
        from pyadmd.io.checkpoints import file_digest

        cuda = campaign.alanine_cuda
        protocol = cuda.CORRECTED_RIGID_PROTOCOL
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ensemble = root / "rep-struct-list/ensemble.json"
            ensemble.parent.mkdir()
            ensemble.write_text("{}")
            plan = {
                "energy_kcal_mol": .1875, "time_ps": 250, "replicas": [13],
                "q_rotation_deg": 5., "ensemble_manifest_sha256": file_digest(ensemble),
                "requested_protocol": cuda.STUDY_PROTOCOLS[protocol],
            }
            (root / "study-plan.json").write_text(json.dumps(plan))
            settings = {"energy": .1875, "parameters": {"study_protocol": protocol}}
            with patch.object(cuda, "latest_checkpoint", return_value=root / "checkpoint"),                     patch.object(cuda, "verify_checkpoint", return_value={"settings": settings}):
                with self.assertRaisesRegex(ValueError, "Excitation convention differs"):
                    cuda.validate_energy(root, .1875, [13], protocol=protocol, time=250)
