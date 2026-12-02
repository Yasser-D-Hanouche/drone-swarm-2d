import json
import tempfile
import unittest
from pathlib import Path

from compare_runs import comparison_rows, load_runs
from config import Config, evaluation_cases, from_dict, validate
from study import expand, matching_results


class ComparisonTests(unittest.TestCase):
    def test_scenarios_are_separate_and_single_seed_has_no_error_bar(self):
        summary = {"success_rate": 1., "collision_rate": 0., "outcome_rates": {"timeout": 0.}, "mean_reward": 12., "mean_final_dist": .2}
        result = {"seed": 42, "algorithm": "A2C", "overrides": {}, "summaries": {"A2C": summary},
                  "scenarios": {"large": {"A2C": {**summary, "success_rate": .25}}}}
        rows = list(comparison_rows({("trial", "revision", "settings"): [result]}))
        self.assertEqual([(row["scenario"], row["success_pct"]) for row in rows], [("training_layout", 100.), ("large", 25.)])
        self.assertTrue(all(row["seed_sd_pct"] is None and row["policy"] == "A2C" for row in rows))

    def test_only_distinct_seeds_with_matching_settings_are_replicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, (seed, steps) in enumerate([(1, 100), (1, 100), (2, 100), (1, 200)]):
                run = root / str(index)
                run.mkdir()
                result = {"name": "trial", "seed": seed, "overrides": {"run.timesteps": steps}}
                (run / "results.json").write_text(json.dumps(result), encoding="utf-8")
            self.assertEqual([[row["seed"] for row in group] for group in load_runs(root).values()], [[1, 2], [1]])


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(Path(__file__).with_name("studies.json").read_text(encoding="utf-8"))

    def test_preset_counts_and_fixed_evaluation_seeds(self):
        for name, count in {"algorithms": 9, "ablations": 12, "architectures": 6, "map-sizes": 9, "transfer": 3, "smoke": 3}.items():
            jobs = list(expand(self.document, name))
            self.assertEqual(len(jobs), count, name)
            self.assertEqual({job.run.eval_seed for job in jobs}, {1000000})
        self.assertEqual(Config().run.algorithm, "PPO")
        self.assertEqual(Config().run.architecture, "shared")

    def test_invalid_config_and_incompatible_evaluation_fail_before_training(self):
        with self.assertRaises(ValueError):
            from_dict({"run": {"timesteps": "ten"}})
        cfg = Config()
        cfg.run.eval_scenarios = {"large": {"env.world_size": 20}}
        with self.assertRaisesRegex(ValueError, "size changes"):
            validate(cfg)

    def test_resume_requires_success_matching_source_and_exact_config(self):
        cfg = Config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / "attempt"
            attempt.mkdir()
            (attempt / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            (attempt / "results.json").write_text("{}", encoding="utf-8")
            metadata = attempt / "metadata.json"
            for status, digest in [("failed", "current"), ("completed", "old"), ("completed", "current")]:
                metadata.write_text(json.dumps({"status": status, "source_digest": digest}), encoding="utf-8")
                self.assertEqual(bool(matching_results(root, [cfg], "current")), status == "completed" and digest == "current")
            cfg.run.timesteps += 1
            self.assertFalse(matching_results(root, [cfg], "current"))

    def test_transfer_keeps_policy_shape_and_native_map_resolution(self):
        import numpy as np
        from environment import DroneSwarm2D
        cfg = next(expand(self.document, "transfer"))
        base = DroneSwarm2D(cfg.env, cfg.reward)
        for label, case in evaluation_cases(cfg):
            env = DroneSwarm2D(case.env, case.reward)
            obs, _ = env.reset(seed=19)
            repeat, _ = env.reset(seed=19)
            self.assertEqual(obs.shape, base.observation_space.shape, label)
            np.testing.assert_array_equal(obs, repeat)
            self.assertEqual(len(env.cell_centers), int(case.env.world_size) ** 2)
            env.close()
        base.close()

    def test_learn_save_reload_and_act_for_each_algorithm_and_architecture(self):
        import numpy as np
        from environment import DroneSwarm2D
        from training import train
        for cfg in expand(self.document, "smoke"):
            for architecture in ("shared", "centralized"):
                with self.subTest(algorithm=cfg.run.algorithm, architecture=architecture), tempfile.TemporaryDirectory() as directory:
                    cfg.run.architecture = architecture
                    validate(cfg)
                    model, monitor = train(cfg, Path(directory), console=False)
                    self.assertEqual(monitor.env_steps, cfg.run.timesteps)
                    self.assertGreater(model._n_updates, 0)
                    env = DroneSwarm2D(cfg.env, cfg.reward)
                    obs, _ = env.reset(seed=81)
                    restored = type(model).load(Path(directory) / "model.zip", device="cpu")
                    action = restored.predict(obs, deterministic=True)[0]
                    self.assertEqual(action.shape, env.action_space.shape)
                    np.testing.assert_allclose(action, model.predict(obs, deterministic=True)[0])
                    self.assertTrue(np.isfinite(env.step(action)[1]))
                    env.close()