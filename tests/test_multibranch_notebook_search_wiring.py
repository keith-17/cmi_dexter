"""Keep notebook search wiring and saved diagnostics connected to the engine."""
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ('notebooks/multibranch_alpha.ipynb',
          'archive/notebooks/multibranch-gesture-action-reguarlise.ipynb')
MODERN = ('archive/notebooks/multibranch_v1_bayes_gpu.ipynb',
          'archive/notebooks/multibranch_v1_evo_gpu.ipynb')


def code_cells(relative):
    notebook = json.loads((ROOT / relative).read_text(encoding='utf-8'))
    return [''.join(cell.get('source', [])) for cell in notebook['cells']
            if cell['cell_type'] == 'code']


def parameter_dict(source, name):
    tree = ast.parse(source)
    assignment = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == name
                              for target in node.targets)
                      and isinstance(node.value, ast.Dict))
    return {ast.literal_eval(key): value for key, value in zip(assignment.value.keys,
                                                               assignment.value.values)}


class NotebookConditionalSearchWiringTests(unittest.TestCase):
    def test_legacy_bayes_alias_uses_reloaded_conditional_class_and_optional_guard(self):
        for relative in LEGACY:
            with self.subTest(notebook=relative):
                sources = code_cells(relative)
                source = next(cell for cell in sources
                              if 'BayesSearchCV = multibranch_keras.' in cell)
                tree = ast.parse(source)
                reload_node = next(node for node in tree.body if isinstance(node, ast.Expr)
                                   and isinstance(node.value, ast.Call)
                                   and ast.unparse(node.value.func) == 'importlib.reload')
                alias = next(node for node in tree.body if isinstance(node, ast.Assign)
                             and any(isinstance(target, ast.Name) and target.id == 'BayesSearchCV'
                                     for target in node.targets))
                self.assertGreater(alias.lineno, reload_node.lineno)
                self.assertFalse(any(isinstance(node, ast.ImportFrom) and node.module == 'skopt'
                                     and any(name.name == 'BayesSearchCV' for name in node.names)
                                     for node in ast.walk(tree)))
                sentinel = object()
                for available in (True, False):
                    namespace = dict(SKOPT_AVAILABLE=available,
                                     multibranch_keras=SimpleNamespace(HierarchicalBayesSearchCV=sentinel))
                    exec(compile(ast.Module(body=[alias], type_ignores=[]), relative, 'exec'), namespace)
                    self.assertIs(namespace['BayesSearchCV'], sentinel if available else None)

    def test_modern_notebooks_write_actual_conditional_search_counters(self):
        for relative in MODERN:
            with self.subTest(notebook=relative), TemporaryDirectory() as directory:
                source = next(cell for cell in code_cells(relative)
                              if 'candidate_rule_metrics = {' in cell)
                tree = ast.parse(source)
                metric_nodes = [node for node in tree.body
                                if (isinstance(node, ast.Assign)
                                    and any(isinstance(target, ast.Name) and target.id == 'candidate_rule_metrics'
                                            for target in node.targets))
                                or (isinstance(node, ast.With) and '_candidate_rules.json' in ast.unparse(node))]
                self.assertEqual(len(metric_nodes), 2)
                code = compile(ast.Module(body=metric_nodes, type_ignores=[]), relative, 'exec')
                namespace = dict(search=SimpleNamespace(
                    cv_results_={'params': [{}, {}]}, unique_candidate_count_=7,
                    duplicate_proposal_count_=13, reused_candidate_count_=3,
                    rejected_candidate_count_=2, rejected_candidate_reasons_={'invalid shape': 2},
                    search_exhausted_=True, proposal_limit_reached_=True),
                    results_dir=Path(directory), experiment_name='test', timestamp='run', json=json)
                with redirect_stdout(StringIO()):
                    exec(code, namespace)
                saved = json.loads((Path(directory) / 'test_run_candidate_rules.json').read_text())
                self.assertEqual(saved, {
                    'unique_candidate_count': 7, 'duplicate_proposal_count': 13,
                    'reused_candidate_count': 3, 'rejected_candidate_count': 2,
                    'rejected_candidate_reasons': {'invalid shape': 2},
                    'search_exhausted': True, 'proposal_limit_reached': True,
                })
                namespace['search'] = SimpleNamespace(cv_results_={'params': [{}, {}, {}]})
                exec(code, namespace)
                self.assertEqual(namespace['candidate_rule_metrics']['unique_candidate_count'], 3)
                self.assertFalse(namespace['candidate_rule_metrics']['search_exhausted'])

    def test_grid_bayes_evolution_share_fixed_problem_filter_and_timeout_rules(self):
        sources = code_cells('notebooks/multibranch.ipynb')
        grid_source = next(source for source in sources if 'GRID_PARAM_SPACE = {' in source)
        bayes_source = next(source for source in sources if 'BAYESIAN_PARAM_SPACE = dict()' in source)
        evo_source = next(source for source in sources if 'EVOLUTIONARY_PARAM_SPACE = {' in source)
        config_source = next(source for source in sources if 'n_jobs = -1' in source)

        grid = parameter_dict(grid_source, 'GRID_PARAM_SPACE')
        bayes = parameter_dict(bayes_source, 'BAYESIAN_PARAM_SPACE')
        evo = parameter_dict(evo_source, 'EVOLUTIONARY_PARAM_SPACE')
        required = {
            'estimator__extractor__rot_target_sampling_rate',
            'estimator__extractor__ideal_skew_threshold',
            'estimator__extractor__problematic_features_threshold',
            'estimator__max_candidate_seconds',
            'estimator__restore_best_weights',
        }
        self.assertTrue(required <= set(grid))
        self.assertTrue(required <= set(bayes))
        self.assertNotIn('estimator__extractor__filter_problematic_sequences', grid)
        self.assertNotIn('estimator__extractor__filter_problematic_sequences', bayes)
        self.assertEqual(ast.literal_eval(grid['estimator__extractor__ideal_skew_threshold'].elts[0]), None)
        self.assertEqual(ast.literal_eval(grid['estimator__extractor__problematic_features_threshold'].elts[0]), 6)
        self.assertIsNone(ast.literal_eval(bayes['estimator__extractor__ideal_skew_threshold'].args[0].elts[0]))
        self.assertEqual(ast.literal_eval(bayes['estimator__extractor__problematic_features_threshold'].args[0].elts[0]), 6)
        self.assertEqual(set(bayes), set(evo))
        for key in bayes:
            intentional_evo_splits = {
                # Keith 29 Dec: evolution patience 1 (early stopping enabled, max 50 epochs,
                # cosine LR); Bayes keeps patience 5. Intentional split.
                'estimator__early_stopping_patience': 'ECat([1])',
                # Keith 29 Dec: evolution size genes are integer ranges so lean models
                # are in the gene pool; Bayes/grid keep categorical lists.
                'estimator__branch_filters': 'EInt(50, 800)',
                'estimator__branch_depth': 'EInt(1, 4)',
                'estimator__branch_units': 'EInt(50, 800)',
                'estimator__tof_spatial_filters': 'EInt(50, 500)',
                'estimator__fusion_units': 'EInt(50, 600)',
                'estimator__dense_units': 'EInt(10, 500)',
                'estimator__dense_layers': 'EInt(1, 2)',
                'estimator__static_units': 'EInt(16, 100)',
                'estimator__static_layers': 'EInt(1, 2)',
                'estimator__attention_heads': 'EInt(1, 4)',
                'estimator__attention_units': 'EInt(16, 256)',
                # Keith 29 Dec: evolution regularisation/batch genes opened;
                # Bayes/grid keep fixed values. Weight decay log-uniform
                # excludes 0 itself (lower bound 1e-6, aggressive upper 0.1).
                'estimator__dropout': 'EFloat(0.0, 0.6)',
                'estimator__branch_dropout': 'EFloat(0.0, 0.6)',
                'estimator__conv_dropout': 'EFloat(0.0, 0.6)',
                'estimator__static_dropout': 'EFloat(0.0, 0.6)',
                'estimator__fusion_dropout': 'EFloat(0.0, 0.6)',
                'estimator__weight_decay': "EFloat(1e-06, 0.1, prior='log-uniform')",
                'estimator__batch_size': 'ECat([16, 32, 64, 128])',
                # Keith 29 Dec: evolution architectures opened to include cheap
                # Conv1d and se_resnet_bigru; Bayes/grid keep the two heavy archs.
                'estimator__arch': "ECat(['Conv1d', 'se_resnet_bigru', 'transformer_gru', 'modernbert_seq'])",
                # Keith 29 Dec: evolution LR widened for small/Conv1d models;
                # Bayes keeps 1e-6 to 6e-5.
                'estimator__learning_rate': "EFloat(1e-06, 0.001, prior='log-uniform')",
                'estimator__max_candidate_seconds': 'ECat([evolution_max_candidate_seconds])',
                # Keith 30 Dec: evolution minimum 20 epochs, fit cap 400s;
                # Bayes keeps min_epochs 0.
                'estimator__min_epochs': 'ECat([evolution_min_epochs])',
                'estimator__max_extraction_seconds': 'ECat([evolution_max_extraction_seconds])',
            }
            if key in intentional_evo_splits:
                self.assertEqual(ast.unparse(evo[key]), intentional_evo_splits[key], key)
                continue
            expected = (ast.unparse(bayes[key])
                        .replace('Categorical(', 'ECat(')
                        .replace('Integer(', 'EInt(')
                        .replace('Real(', 'EFloat('))
            self.assertEqual(ast.unparse(evo[key]), expected, key)
        self.assertIn("n_jobs = -1", config_source)
        self.assertIn("save_ensemble_bundle = True", config_source)


if __name__ == '__main__':
    unittest.main()
