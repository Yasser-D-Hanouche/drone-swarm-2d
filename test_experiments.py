import json
import tempfile
import unittest
from pathlib import Path

from compare_runs import comparison_rows, load_runs
from config import Config, apply_stage, evaluation_cases, from_dict, validate
from study import expand, matching_results


class ComparisonTests(unittest.TestCase):
    def test_best_replay_prefers_mission_outcome_over_shaped_return(self):
        from best_replay import rank
        crash = dict(outcome="obstacle", target_found="False", searched_fraction=".02", steps="90", reward="999", seed="12")
        approach = dict(crash, target_found="True", final_worst_dist="1.2", reward="0")
        win = dict(approach, outcome="success", steps="80", reward="-1")
        fast = dict(win, steps="70", reward="-2")
        self.assertEqual(sorted([win, crash, fast, approach], key=rank), [crash, approach, win, fast])

    def test_final_warning_requires_that_specific_obstacle_to_be_visible(self):
        from types import SimpleNamespace
        import numpy as np
        from diagnostics import _impact_was_visible
        env = SimpleNamespace(positions=np.array([[1.1, 0.]]), obstacles=np.array([[1.4, 0., .3]]),
                              cfg=SimpleNamespace(drone_radius=.1, vision_range=2.), ray_offsets=np.array([0.]))
        prev, heading = np.array([[.9, 0.]]), np.array([0.])
        self.assertTrue(_impact_was_visible(env, prev, heading, np.array([[.05]])))
        self.assertFalse(_impact_was_visible(env, prev, heading, np.array([[.01]])))  # nearer occluder
        self.assertFalse(_impact_was_visible(env, prev, heading + np.pi, np.ones((1, 1))))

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
        for name, count in {"algorithms": 9, "ablations": 12, "architectures": 6, "map-sizes": 12, "transfer": 3, "smoke": 3}.items():
            jobs = list(expand(self.document, name))
            self.assertEqual(len(jobs), count, name)
            self.assertEqual({job.run.eval_seed for job in jobs}, {1000000})
        self.assertEqual(Config().run.algorithm, "PPO")
        self.assertEqual(Config().run.architecture, "shared")

    def test_invalid_config_and_incompatible_evaluation_fail_before_training(self):
        with self.assertRaises(ValueError):
            from_dict({"run": {"timesteps": "ten"}})
        cfg = Config()
        cfg.run.eval_scenarios = {"different-resolution": {"env.map_bins": 20}}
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
        self.assertEqual(cfg.env.world_size, 10)
        self.assertEqual(cfg.run.eval_scenarios["100m-same-count"]["env.world_size"], 100)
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


class SearchTests(unittest.TestCase):
    def test_policy_rays_measure_the_first_visible_surface(self):
        import numpy as np
        from environment import DroneSwarm2D
        cfg = from_dict({"env": {"drone_radius": 0.25, "random_obstacles": False,
                                 "obstacles": [[10.9, 10, 0.25], [11.6, 10, 0.25], [8.8, 10, 0.25]]}})
        env = DroneSwarm2D(cfg.env, cfg.reward)
        self.addCleanup(env.close)
        env.positions[:] = [[10, 10], [0.75, 4], [40, 40]]
        env.headings[:] = [0, np.pi, 0]
        def forward():
            return env._observation()[:, env.ray_slice][:, cfg.env.num_rays // 2] * cfg.env.vision_range
        np.testing.assert_allclose(forward(), [0.4, 0.5, 2.0], atol=1e-5)  # near obstacle, wall, clear
        env.headings[0] = np.pi
        self.assertAlmostEqual(forward()[0], 0.7, places=5)
        env.positions[1, 0] = cfg.env.drone_radius
        env.positions[0] = [9.25, 10]  # within the expanded 8.8 m obstacle
        np.testing.assert_array_equal(forward()[:2], 0)

    def test_stage5_batch_scales_density_without_revealing_the_layout(self):
        import numpy as np
        from environment import DroneSwarm2D
        doc = json.loads(Path(__file__).with_name("studies.json").read_text(encoding="utf-8"))
        jobs = list(expand(doc, "stage5"))
        self.assertEqual([job.run.seed for job in jobs], [42, 43, 44])
        self.assertTrue(all(job.run.timesteps == 3_000_000 and job.run.gif and job.run.plots for job in jobs))
        cfg = jobs[0]
        for size in (10, 100):
            cfg.env.world_size = size
            env = DroneSwarm2D(cfg.env, cfg.reward)
            self.addCleanup(env.close)
            env.reset(seed=51)
            scale = (size / 10) ** 2
            self.assertTrue(3 * scale <= len(env.obstacles) <= 5 * scale)
            np.testing.assert_array_equal(env.searchable_now, env.searchable)
            obstacles = env.obstacles.copy()
            env.reset(seed=51)
            np.testing.assert_array_equal(obstacles, env.obstacles)

    def test_free_search_then_detection_in_far_corner(self):
        import numpy as np
        from environment import DroneSwarm2D
        cfg = from_dict({"env": {"random_start": False, "random_target": False, "random_obstacles": False,
                         "obstacles": [], "start_center": [95, 95], "start_jitter": 0, "target": [98, 97]}})
        validate(cfg)
        env = DroneSwarm2D(cfg.env, cfg.reward)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=9)
        self.assertFalse(env.target_found)
        self.assertEqual(obs.shape, (3, 124))
        np.testing.assert_array_equal(obs[:, 2:4], 0)  # No target vector before detection.
        start = env.positions.copy()
        action = np.tile([0, 1], (env.n, 1))
        _, _, _, _, info = env.step(action)
        np.testing.assert_allclose(env.positions - start, action * cfg.env.dt ** 2, atol=1e-5)
        self.assertNotIn("search_waypoint", info["reward_terms"])
        self.assertEqual(info["reward_terms"]["progress"], 0)

        env.positions += [2, 1.5]
        obs, _, _, _, info = env.step(np.zeros_like(action))
        self.assertTrue(info["target_found"])
        self.assertEqual(info["reward_terms"]["target_found"], cfg.reward.target_found_bonus)
        self.assertTrue((obs[:, 2] > 0).all())
        np.testing.assert_allclose(obs[:, 3], 0, atol=1e-6)  # +x now points towards the detected target.
        np.testing.assert_array_equal(obs[:, -102:], 0)  # No own position or map in the approach phase.
        self.assertEqual(env.step(np.zeros_like(action))[-1]["reward_terms"]["target_found"], 0)

    def test_local_coverage_matches_full_grid_and_shared_credit(self):
        import numpy as np
        from environment import DroneSwarm2D
        env = DroneSwarm2D()
        self.addCleanup(env.close)
        env.reset(seed=17)
        self.assertEqual(env.cell_centers.shape, (10000, 2))
        reach = env.cfg.target_sense_range - env.cfg.explore_cell / np.sqrt(2)
        for center in ([43.5, 76.5], [43.5, 76.5], [0.2, 0.3], [99.2, 98.9]):
            env.positions[:] = np.array(center) + np.array([[0, 0], [0.5, 0], [0, -0.5]])
            seen = np.linalg.norm(env.positions[:, None] - env.cell_centers, axis=2) <= reach
            before = env.searched.copy()
            fresh = seen & ~before
            expected = (fresh / np.maximum(fresh.sum(axis=0), 1)).sum(axis=1)
            np.testing.assert_allclose(env._update_search(), expected)
            np.testing.assert_array_equal(env.searched, before | seen.any(axis=0))
            pooled = env.searched.reshape(10, 10, 10, 10).mean(axis=(1, 3)).ravel()
            np.testing.assert_allclose(env._observation()[0, -100:], pooled)

    def test_navigation_stages_do_not_depend_on_detection_distance(self):
        import numpy as np
        from environment import DroneSwarm2D
        for stage in ("1_known_fixed", "2_known_random"):
            cfg = apply_stage(Config(), stage)
            env = DroneSwarm2D(cfg.env, cfg.reward)
            self.addCleanup(env.close)
            obs, _ = env.reset(seed=12)
            self.assertGreater(np.linalg.norm(env.positions - env.target, axis=1).min(), cfg.env.target_sense_range)
            self.assertTrue(env.target_found)
            self.assertTrue((obs[:, 2] > 0).all())