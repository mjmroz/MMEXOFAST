import logging
import pickle
import tempfile
import unittest
from pathlib import Path

from mmexofast import MMEXOFASTFitter


class TestLegacyRestartConfig(unittest.TestCase):
    def setUp(self):
        self.fitter = MMEXOFASTFitter.__new__(MMEXOFASTFitter)

    def _merge_legacy_restart_config(self, legacy_config, **locals_):
        with tempfile.TemporaryDirectory() as temp_dir:
            restart_path = Path(temp_dir) / "legacy_restart.pkl"
            with restart_path.open("wb") as restart_file:
                pickle.dump(
                    {"config": legacy_config, "state": {}},
                    restart_file,
                )

            saved_config, _ = self.fitter._load_restart_data(restart_path)
            locals_ = {
                "fit_type": "point_lens",
                "parallax_point_lens": True,
                "parallax_binary_lens": False,
                **locals_,
            }
            return self.fitter._merge_config(saved_config, locals_)

    def test_legacy_binary_grid_maps_to_binary_grid_and_logs(self):
        with self.assertLogs(
            "mmexofast.mmexofast", level=logging.INFO
        ) as logs:
            config = self._merge_legacy_restart_config(
                {
                    "fit_type": "binary_lens",
                    "parallax_grid": True,
                },
                fit_type="binary_lens",
                parallax_point_lens=False,
                parallax_binary_lens=False,
            )

        self.assertEqual(config["parallax_binary_lens"], "grid")
        self.assertFalse(config["parallax_point_lens"])
        self.assertIn(
            "parallax_grid=True maps to parallax_binary_lens='grid'",
            "\n".join(logs.output),
        )

    def test_legacy_point_lens_grid_maps_to_point_lens_grid(self):
        with self.assertLogs("mmexofast.mmexofast", level=logging.INFO):
            config = self._merge_legacy_restart_config(
                {
                    "fit_type": "point_lens",
                    "parallax_grid": True,
                },
                fit_type="point_lens",
            )

        self.assertEqual(config["parallax_point_lens"], "grid")

    def test_legacy_no_parallax_disables_both_new_options_and_logs(self):
        with self.assertLogs(
            "mmexofast.mmexofast", level=logging.INFO
        ) as logs:
            config = self._merge_legacy_restart_config(
                {
                    "fit_type": "binary_lens",
                    "no_parallax": True,
                },
                fit_type="binary_lens",
            )

        self.assertIs(config["parallax_point_lens"], False)
        self.assertIs(config["parallax_binary_lens"], False)
        self.assertIn(
            "no_parallax=True maps to parallax_point_lens=False and "
            "parallax_binary_lens=False",
            "\n".join(logs.output),
        )

    def test_legacy_no_parallax_false_has_no_effect_and_logs(self):
        with self.assertLogs(
            "mmexofast.mmexofast", level=logging.INFO
        ) as logs:
            config = self._merge_legacy_restart_config(
                {
                    "fit_type": "point_lens",
                    "no_parallax": False,
                },
                fit_type="point_lens",
            )

        self.assertIs(config["parallax_point_lens"], True)
        self.assertIs(config["parallax_binary_lens"], False)
        self.assertIn(
            "no_parallax=False has no effect",
            "\n".join(logs.output),
        )
