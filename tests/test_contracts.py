from itertools import permutations
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml
from jsonschema import Draft202012Validator

from museum_relations import contracts, human, metadata, reference_stat as stats, visual
from museum_relations.baseline import fit_baseline, predict_baseline
from museum_relations.io import sha256
from museum_relations.review import assess_wall


def wall_fixture():
    return {"exhibition_id": 1, "state_id": "s", "wall_id": "w",
            "state_conflict": False, "state_basis": "single_photo_only", "coverage": "complete_wall",
            "full_hanging_area_observed": True, "single_row": True, "both_wall_bounds": True,
            "one_plane": True, "source_photo_ids": [9], "annotation_status": "reviewed",
            "instances": [{"wall_id": "w", "instance_id": chr(65 + slot), "slot": slot,
                           "object_id": slot + 1, "identity_resolution": "exact_object",
                           "identity_source": "human_visual_adjudication", "annotation_status": "reviewed",
                           "canonical_sha256": "b" * 64, "series_review_complete": True,
                           "series_relation": "none_documented"} for slot in range(4)]}


def score_matrix():
    return np.array([[0, 4, 8, 1], [4, 0, 2, 7], [8, 2, 0, 5], [1, 7, 5, 0]], dtype=float)


class ObservationTest(unittest.TestCase):
    def test_eligible_schema_and_contract(self):
        wall = wall_fixture()
        schema = json.loads(Path("schemas/wall.schema.json").read_text())
        Draft202012Validator(schema).validate(wall)
        self.assertEqual(contracts.exclusion_reasons(wall), [])

    def test_no_jumping_across_unknown_slot(self):
        wall = wall_fixture()
        wall["instances"][1].update(object_id=None, identity_resolution="unresolved")
        self.assertNotIn(("A", "C"), contracts.observed_edges(wall))
        self.assertIn(("A", "B"), contracts.observed_edges(wall))
        self.assertIn("unresolved_identity", contracts.exclusion_reasons(wall))

    def test_missing_slot_does_not_form_edge(self):
        wall = wall_fixture()
        del wall["instances"][1]
        self.assertNotIn(("A", "C"), contracts.observed_edges(wall))
        self.assertIn("missing_slots", contracts.exclusion_reasons(wall))

    def test_unknown_series(self):
        wall = wall_fixture()
        wall["instances"][0]["series_relation"] = "unknown"
        self.assertIn("series_or_unknown", contracts.exclusion_reasons(wall))

    def test_cropped_wall(self):
        wall = wall_fixture()
        wall["full_hanging_area_observed"] = False
        self.assertIn("incomplete_single_row", contracts.exclusion_reasons(wall))

    def test_partial_wall(self):
        wall = wall_fixture()
        wall["coverage"] = "continuous_interval"
        self.assertIn("incomplete_single_row", contracts.exclusion_reasons(wall))

    def test_model_only_identity(self):
        wall = wall_fixture()
        wall["instances"][0]["identity_source"] = "model_candidate_only"
        self.assertIn("unresolved_identity", contracts.exclusion_reasons(wall))

    def test_repeated_views_merge(self):
        wall = wall_fixture()
        second_view = {**wall, "source_photo_ids": [10]}
        self.assertEqual(contracts.repeated_wall_evidence([wall, second_view]), {(1, "s", "w"): {9, 10}})
        wall["instances"].append({**wall["instances"][0], "source_photo_ids": [10]})
        self.assertEqual(len(contracts.path_instances(wall)), 4)

    def test_state_conflict_is_rejected(self):
        with self.assertRaises(ValueError):
            contracts.repeated_wall_evidence([{**wall_fixture(), "state_conflict": True}])

    def test_instance_foreign_key(self):
        wall = wall_fixture()
        wall["instances"][0]["wall_id"] = "other"
        with self.assertRaises(ValueError):
            contracts.path_instances(wall)

    def test_insufficient_gold_reviewers(self):
        with self.assertRaises(ValueError):
            assess_wall({}, {"origin": "human", "independent_reviewers": ["one", "one"]})


class ReferenceTest(unittest.TestCase):
    def test_exact_mean_and_variance(self):
        matrix = score_matrix()
        means = np.array([stats.path_mean(matrix, order) for order in permutations(range(4))])
        self.assertAlmostEqual(means.mean(), stats.pair_mean(matrix))
        self.assertAlmostEqual(means.var(), stats.adjacent_path_variance(matrix))

    def test_draw_is_bijection_and_expectation_is_correct(self):
        matrix = score_matrix()
        orders = stats.draw_orders(np.random.default_rng(12), 4, 10000)
        self.assertTrue(np.all(np.sort(orders, axis=1) == np.arange(4)))
        self.assertAlmostEqual(stats.path_mean(matrix, orders).mean(), stats.pair_mean(matrix), delta=.03)

    def test_stratified_reference_preserves_blocks(self):
        blocks = np.array(["a", "b", "b", "a", "c"])
        orders = stats.draw_orders(np.random.default_rng(1), 5, 100, blocks)
        self.assertTrue(np.all(blocks[orders] == blocks))
        self.assertTrue(np.all(np.sort(orders, axis=1) == np.arange(5)))

    def test_two_nodes_and_uniform_matrix_have_no_contrast(self):
        self.assertEqual(stats.wall_delta([[0, 5], [5, 0]]), 0.0)
        self.assertEqual(stats.wall_delta(np.full((5, 5), 7)), 0.0)
        result = stats.reference_test([{"wall_id": "uniform", "exhibition_id": 1,
                                        "residuals": np.full((5, 5), 7)}], seed=1, draws=19)
        self.assertIsNone(result["delta"])

    def test_asymmetry_is_rejected(self):
        with self.assertRaises(ValueError):
            stats.wall_delta([[0, 5], [3, 0]])

    def test_undirected_path_reversal_and_decomposition(self):
        scores = score_matrix()
        predicted = scores / 2 + np.ones_like(scores)
        self.assertAlmostEqual(stats.wall_delta(scores, [3, 2, 1, 0]), stats.wall_delta(scores))
        self.assertAlmostEqual(stats.wall_delta(scores),
                               stats.wall_delta(predicted) + stats.wall_delta(scores - predicted))

    def test_two_sided_and_equal_exhibition_weight(self):
        matrix = score_matrix()
        wall = lambda key, exhibition, values: {"wall_id": key, "exhibition_id": exhibition,
                                                "residuals": values}
        result = stats.reference_test([wall("a", 1, matrix), wall("b", 1, matrix),
                                       wall("c", 2, -3 * matrix)], seed=11, draws=99)
        self.assertAlmostEqual(result["delta"], -stats.wall_delta(matrix))
        positive = stats.reference_test([wall("a", 1, matrix)], seed=11, draws=99)
        negative = stats.reference_test([wall("a", 1, -matrix)], seed=11, draws=99)
        self.assertEqual(positive["p"], negative["p"])
        self.assertGreater(positive["p"], 0)

    def test_pair_weights_give_each_exhibition_equal_weight(self):
        w = stats.pair_fit_weights({1: ["a", "b"], 2: ["c"]}, {"a": 4, "b": 6, "c": 10})
        self.assertAlmostEqual(w[1, "a"] * 6 + w[1, "b"] * 15, w[2, "c"] * 45)


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.stages = yaml.safe_load(Path("config/stages.yaml").read_text())

    def test_dag(self):
        contracts.validate_dag(self.stages)

    def test_dag_rejects_broken_input(self):
        self.stages["T006.fit"]["requires"] = ["unknown_artifact"]
        with self.assertRaises(ValueError):
            contracts.validate_dag(self.stages)

    def test_confirmation_requires_frozen_split_and_never_refits(self):
        readiness = contracts.stage_readiness(self.stages, "confirmation", {"pair_features"}, set())
        self.assertFalse(readiness["T006.fit"]["allowed"])
        self.assertIn("design:frozen_split", readiness["T001.confirm_scope"]["missing"])
        self.assertIn("design:protocol_lock", readiness["T007.analyze"]["missing"])
        with self.assertRaises(ValueError):
            fit_baseline([[1]], [1], [1], [1], role="confirmation")

    def test_encoding_is_independent_of_human_response(self):
        readiness = contracts.stage_readiness(self.stages, "pilot", {
            "canonical_ready", "weights_registry", "cuda_verified"}, set())
        self.assertEqual(readiness["T005.encode"]["missing"], [])
        self.assertIn("human_responses", readiness["T004.responses"]["missing"])

    def test_scope_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            contracts.check_split([1, 2], [2, 3])

    def test_design_hash_mismatch_is_rejected(self):
        path = Path("config/research.yaml")
        self.assertEqual(contracts.resolve_design(".", {"rule": {"path": str(path), "sha256": sha256(path)}}),
                         {"rule"})
        with self.assertRaises(ValueError):
            contracts.resolve_design(".", {"rule": {"path": str(path), "sha256": "x"}})

    def test_artifact_cache_invalidates_critical_changes(self):
        same = dict(stage="T005.encode", run_scope="pilot", code="c", config="r", inputs={"source": "s"})
        key = contracts.artifact_key(**same)
        for field in ("annotation", "model", "weights", "preprocess", "protocol", "split"):
            self.assertNotEqual(key, contracts.artifact_key(**same, **{field: "changed"}))

    def test_oom_retry_changes_batch_only(self):
        before = dict(batch=3, resolution=448, encoder="dinov2_vitb14", dtype="fp16", preprocess="r")
        after = contracts.oom_retry(before)
        self.assertEqual(after, {**before, "batch": 1})
        with self.assertRaisesRegex(RuntimeError, "blocked_resource"):
            contracts.oom_retry(after)

    def test_padding_mask_rejected(self):
        with self.assertRaises(ValueError):
            contracts.check_preprocess(dict(resolution=448, padding_attention_mask=True,
                                            mask_token_replacement=False))

    def test_discovery_cv_does_not_use_adjacency(self):
        x = np.array([[3, 0], [1, 3], [5, 6], [3, 7], [1, 7], [2, np.nan], [1, 8], [4, 0]])
        result = fit_baseline(x, np.linspace(0, 1, 8), np.repeat(np.arange(4), 2),
                              np.ones(8), role="discovery")
        self.assertEqual(result["cv"], "GroupKFold")
        self.assertTrue(np.isfinite(result["oof_residual_sd"]))

    def test_bounded_baseline_uses_training_support_for_extreme_held_out_values(self):
        training = np.column_stack((np.arange(8), np.linspace(1e-8, 2e-8, 8)))
        fit = fit_baseline(training, np.linspace(.1, .5, 8), np.repeat(np.arange(4), 2),
                           np.ones(8), role="discovery", constrain_to_training_support=True)
        estimates = predict_baseline(fit, np.array([[4, 1.5], [4, 2e-8]]))
        self.assertEqual(estimates[0], estimates[1])
        self.assertTrue(np.isfinite(estimates).all())


class SourceAndVisualTest(unittest.TestCase):
    def test_namespaces_can_share_integers(self):
        payload = (
            "ExhibitionID,ConstituentID,ExhibitionTitle,ExhibitionBeginDate,ExhibitionEndDate,"
            "ExhibitionURL,ExhibitionNumber\n42,42,Test,1/1/1930,1/2/1930,,1\n"
            "42,78,Test,1/1/1930,1/2/1930,,1\n"
        )
        scratch = Path(".scratch")
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as root:
            path = Path(root) / "sample.csv"
            path.write_text(payload)
            source = {"size": path.stat().st_size, "sha256": sha256(path), "encoding": "utf8"}
            frame, audit, _, _, _, links = metadata.parse_exhibitions(path, source)
        self.assertEqual([value["exhibition_id"] for value in frame], [42])
        self.assertEqual(links, {(42, 42), (42, 78)})
        self.assertEqual(audit["artwork_join_status"], "not_run")

    def test_lfs_and_html_are_rejected(self):
        scratch = Path(".scratch")
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as root:
            path = Path(root) / "fake.csv"
            for payload in ("version https://git-lfs.github.com/spec/v1", "<html>"):
                path.write_text(payload)
                with self.assertRaises(ValueError):
                    metadata.verify_snapshot(path, {}, [])

    def test_float_padding_is_zero_after_normalization(self):
        rgb = np.full((10, 25, 3), .5, dtype=np.float32)
        tensor, content, audit = visual.full_content_tensor(rgb)
        self.assertEqual(audit["content_bbox_xyxy"], [0, 134, 448, 313])
        self.assertEqual(content.shape, (179, 448, 3))
        self.assertTrue(np.array_equal(tensor[:, 0], np.zeros((3, 448))))

    def test_flat_image_has_undefined_orientation_and_center(self):
        flat = np.full((5, 7, 3), .5, dtype=np.float32)
        descriptor = visual.visual_descriptors(flat, edge_threshold=.1)
        d = visual.pair_distance(descriptor, descriptor)
        self.assertEqual(d["lab_histogram"], [0.0])
        self.assertEqual(d["edges"], [None, 0.0])
        self.assertEqual(d["gradient_center"], [None])

    def test_zero_and_nan_embeddings_are_rejected(self):
        for bad in (0.0, np.nan):
            with self.assertRaises(ValueError):
                visual.l2_normalize(np.full((1, 768), bad))

    def test_human_tie_and_difficult(self):
        self.assertEqual(human.agreement("similar", "left"), .5)
        self.assertEqual(human.agreement("left", "tie"), .5)
        self.assertIsNone(human.agreement("difficult", "right"))

    def test_human_scoring_triplet_equal_weight(self):
        responses = [{"rater_id": key, "triplet_id": triplet, "response": choice,
                      "blinded": True, "record_origin": "human"}
                     for key, triplet, choice in [("a", "t1", "left"), ("b", "t1", "left"),
                                                 ("a", "t2", "right"), ("b", "t2", "difficult")]]
        predictions = {"t1": {"ai": "left", "low_level": "right"},
                       "t2": {"ai": "left", "low_level": "right"}}
        result = human.evaluate(responses, predictions, draws=50, seed=5, independent_triplets=True)
        self.assertAlmostEqual(result["ai_agreement"], .5)
        self.assertAlmostEqual(result["difficult_fraction"], .25)
        self.assertEqual(result["paired_difference"], 0)

    def test_low_level_comparator_group_equal_weight(self):
        discovery = {"x": [[1, 1], [3, 3]], "y": [[10], [20]]}
        score = human.midrank_distance(discovery, {"x": [1, 1], "y": [20]})
        self.assertEqual(score, .5)

    def test_not_run_has_no_numeric_value(self):
        result = json.loads(Path("templates/primary_result.template.json").read_text())
        self.assertEqual(result["status"], "not_run")
        self.assertIsNone(result["p"])
        self.assertIsNone(result["delta"])
