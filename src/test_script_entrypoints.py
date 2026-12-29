import dataclasses
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from src.moss_chunkwise import MossChunkwiseSettings, parse_settings


class ScriptEntrypointTests(unittest.TestCase):
    project_root = Path(__file__).resolve().parents[1]

    def test_moss_deployment_capacity_matches_both_stages(self) -> None:
        expected_arm_d_extra = {
            "audio_temperature": 1.1,
            "audio_top_p": 0.85,
            "audio_top_k": 30,
            "audio_repetition_penalty": 1.1,
        }
        config = yaml.safe_load(
            (self.project_root / "configs/moss-ttsd-vllm-omni.yaml").read_text()
        )
        self.assertEqual(
            [
                stage["num_replicas"] * stage["max_num_seqs"]
                for stage in config["stages"]
            ],
            [1024, 1024],
        )
        sp0 = config["stages"][0]["default_sampling_params"]
        self.assertEqual(
            (sp0["temperature"], sp0["top_p"], sp0["top_k"], sp0["repetition_penalty"]),
            (1.0, 0.9, 50, 1.0),
        )
        self.assertEqual(sp0["extra_args"], expected_arm_d_extra)

        single_gpu_cfg = yaml.safe_load(
            (self.project_root / "configs/moss-ttsd-1gpu-opt.yaml").read_text()
        )
        self.assertTrue(single_gpu_cfg["cuda_mps"])
        self.assertEqual(
            [
                stage["num_replicas"] * stage["max_num_seqs"]
                for stage in single_gpu_cfg["stages"]
            ],
            [128, 128],
        )
        sp0_1g = single_gpu_cfg["stages"][0]["default_sampling_params"]
        self.assertEqual(
            (sp0_1g["temperature"], sp0_1g["top_p"], sp0_1g["top_k"], sp0_1g["repetition_penalty"]),
            (1.0, 0.9, 50, 1.0),
        )
        self.assertEqual(sp0_1g["extra_args"], expected_arm_d_extra)

    def test_alignment_shell_exports_capacity_and_batch_size(self) -> None:
        arguments = self.capture_launch(
            self.project_root / "scripts/serve_forced_align"
        )
        self.assertEqual(
            arguments[1:4], ["-m", "uvicorn", "src.forced_align_service:app"]
        )
        response = subprocess.run(
            [
                "bash",
                "-c",
                'exec() { printf "%s %s" "$ALIGN_CONCURRENCY" "$ALIGN_BATCH_SIZE"; }; source scripts/serve_forced_align',
            ],
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(response.stdout, "256 16")

    def capture_launch(self, entrypoint: Path) -> list[str]:
        launch = subprocess.run(
            [
                "bash",
                "-c",
                'exec() { printf "%s\\0" "$@"; }; entrypoint=$1; shift; source "$entrypoint"',
                "capture-launch",
                str(entrypoint),
            ],
            cwd=self.project_root / ".cache",
            capture_output=True,
            text=True,
            check=True,
        )
        return launch.stdout.split("\0")[:-1]

    def test_migrated_scripts_launch_src_modules(self) -> None:
        modules = {
            "chunkwise": "src.moss_chunkwise",
            "test_moss_services": "src.moss_service_smoke",
            "test_moss_alignment": "src.moss_alignment_samples",
        }
        for name, module in modules.items():
            with self.subTest(entrypoint=name):
                entrypoint = self.project_root / "scripts" / name
                self.assertTrue(entrypoint.stat().st_mode & 0o111)
                arguments = self.capture_launch(entrypoint)
                self.assertTrue(Path(arguments[0]).is_file())
                self.assertEqual(arguments[1:3], ["-m", module])
                response = subprocess.run(
                    ["bash", str(entrypoint), "--unexpected-override"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(response.returncode, 2)

    def test_scripts_directory_contains_no_python(self) -> None:
        self.assertEqual(list((self.project_root / "scripts").rglob("*.py")), [])

    def test_chunkwise_python_settings_have_no_defaults(self) -> None:
        for field in dataclasses.fields(MossChunkwiseSettings):
            with self.subTest(field=field.name):
                self.assertIs(field.default, dataclasses.MISSING)
                self.assertIs(field.default_factory, dataclasses.MISSING)

    def test_shell_dataset_array_preserves_names_and_paths_with_spaces(self) -> None:
        temporary_root = self.project_root / ".cache/tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="shell config ", dir=temporary_root
        ) as directory:
            scripts = Path(directory) / "scripts"
            scripts.mkdir()
            shutil.copyfile(
                self.project_root / "scripts/project_env.sh", scripts / "project_env.sh"
            )
            source = (self.project_root / "scripts/chunkwise").read_text()
            source = source.replace(
                "DATASETS=()", 'DATASETS=("medlineplus" "dataset with spaces")', 1
            ).replace(
                'OUTPUT_ROOT="${OUTPUT_ROOT:-chunkwise_data}"', 'OUTPUT_ROOT="output with spaces"', 1
            )
            entrypoint = scripts / "chunkwise"
            entrypoint.write_text(source, encoding="utf-8")
            settings = parse_settings(self.capture_launch(entrypoint)[3:])
            self.assertEqual(settings.datasets, ("medlineplus", "dataset with spaces"))
            self.assertEqual(settings.output_path, Path("output with spaces"))

    def test_chunkwise_shell_retain_audio_toggle(self) -> None:
        entrypoint = self.project_root / "scripts/chunkwise"
        default_settings = parse_settings(self.capture_launch(entrypoint)[3:])
        self.assertFalse(default_settings.retain_audio)

        opt_in = subprocess.run(
            [
                "bash",
                "-c",
                'exec() { printf "%s\\0" "$@"; }; entrypoint=$1; shift; RETAIN_AUDIO=true source "$entrypoint"',
                "capture-launch",
                str(entrypoint),
            ],
            cwd=self.project_root / ".cache",
            capture_output=True,
            text=True,
            check=True,
        )
        opt_in_settings = parse_settings(opt_in.stdout.split("\0")[:-1][3:])
        self.assertTrue(opt_in_settings.retain_audio)

        invalid = subprocess.run(
            [
                "bash",
                "-c",
                'entrypoint=$1; shift; RETAIN_AUDIO=maybe source "$entrypoint"',
                "capture-launch",
                str(entrypoint),
            ],
            cwd=self.project_root / ".cache",
            capture_output=True,
            text=True,
        )
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("Invalid RETAIN_AUDIO", invalid.stderr)

    def test_ab_sampling_arm_yamls(self) -> None:
        expected = {
            "arm_a_prod_1p7.yaml": (
                (1.7, 0.8, 25, 1.0),
                {"audio_temperature": 1.7, "audio_top_p": 1.0, "audio_top_k": 25, "audio_repetition_penalty": 1.0},
            ),
            "arm_b_text1p1_audio1p7.yaml": (
                (1.1, 0.9, 50, 1.0),
                {"audio_temperature": 1.7, "audio_top_p": 1.0, "audio_top_k": 25, "audio_repetition_penalty": 1.0},
            ),
            "arm_c_official_no_rp.yaml": (
                (1.1, 0.9, 50, 1.0),
                {"audio_temperature": 1.1, "audio_top_p": 0.9, "audio_top_k": 50, "audio_repetition_penalty": 1.0},
            ),
            "arm_d_official_full.yaml": (
                (1.1, 0.9, 50, 1.0),
                {"audio_temperature": 1.1, "audio_top_p": 0.9, "audio_top_k": 50, "audio_repetition_penalty": 1.1},
            ),
        }
        ab_dir = self.project_root / "configs/ab_sampling"
        for filename, (text_exp, audio_exp) in expected.items():
            with self.subTest(arm=filename):
                cfg = yaml.safe_load((ab_dir / filename).read_text())
                self.assertTrue(cfg["cuda_mps"])
                s0, s1 = cfg["stages"]
                self.assertEqual((s0["devices"], s1["devices"]), ("0", "0"))
                self.assertEqual((s0["max_num_seqs"], s1["max_num_seqs"]), (128, 128))
                sp0 = s0["default_sampling_params"]
                self.assertEqual(
                    (sp0["temperature"], sp0["top_p"], sp0["top_k"], sp0["repetition_penalty"]),
                    text_exp,
                )
                self.assertEqual(sp0["extra_args"], audio_exp)


if __name__ == "__main__":
    unittest.main()
