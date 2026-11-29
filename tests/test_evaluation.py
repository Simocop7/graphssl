"""Tests for LogRegEvaluator and KNNEvaluator (incl. OGB-style 2D labels) and effective_rank."""

import pytest
import torch
from torch_geometric.data import Data

from graphssl.data import DataModule
from graphssl.evaluation import (
    KNNEvaluator,
    LogRegEvaluator,
    RidgeEvaluator,
    effective_rank,
    extract_embeddings,
)
from graphssl.evaluation.linear_probe import DEFAULT_WEIGHT_DECAYS


def _make_splits(n=60, num_classes=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    embeddings = torch.randn(n, 16, generator=g)
    labels_1d = torch.randint(0, num_classes, (n,), generator=g)
    idx = torch.randperm(n, generator=g)
    train_idx, val_idx, test_idx = idx[:30], idx[30:45], idx[45:]
    return embeddings, labels_1d, train_idx, val_idx, test_idx


def _make_clusters(n=240, num_classes=3, dim=16, seed=0, dtype=torch.float64):
    """Overlapping Gaussian clusters: a problem a linear probe can partly solve."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, num_classes, (n,), generator=g)
    centers = torch.randn(num_classes, dim, generator=g, dtype=dtype)
    embeddings = centers[labels] + 2.0 * torch.randn(n, dim, generator=g, dtype=dtype)
    idx = torch.randperm(n, generator=g)
    return embeddings, labels, idx[: n // 2], idx[n // 2 : 3 * n // 4], idx[3 * n // 4 :]


class TestLogRegEvaluator:
    def test_1d_labels_planetoid_style(self):
        embeddings, labels, train_idx, val_idx, test_idx = _make_splits()
        results = LogRegEvaluator().evaluate(
            embeddings, labels, train_idx, val_idx, test_idx, num_classes=3
        )
        assert 0.0 <= results["val_acc"] <= 1.0
        assert 0.0 <= results["test_acc"] <= 1.0
        assert results["weight_decay"] in DEFAULT_WEIGHT_DECAYS
        assert results["converged"]

    def test_2d_single_label_ogb_style_matches_1d(self):
        # OGB node datasets store y as [N, 1]; results must match the 1D case
        # exactly since it's the same labels, only reshaped.
        embeddings, labels_1d, train_idx, val_idx, test_idx = _make_splits(seed=1)
        labels_2d = labels_1d.unsqueeze(-1)

        results_1d = LogRegEvaluator().evaluate(
            embeddings, labels_1d, train_idx, val_idx, test_idx, num_classes=3
        )
        results_2d = LogRegEvaluator().evaluate(
            embeddings, labels_2d, train_idx, val_idx, test_idx, num_classes=3
        )
        assert results_1d == results_2d

    def test_result_does_not_depend_on_the_random_seed(self):
        # The 0.1.0 probe (random init, 100 Adam steps) gave 45-54% on the same embeddings.
        splits = _make_clusters()
        runs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            runs.append(LogRegEvaluator().evaluate(*splits, num_classes=3))
        assert runs[0] == runs[1] == runs[2]

    def test_weight_decay_is_selected_on_validation(self):
        splits = _make_clusters(seed=3)
        grid = (1.0, 1e-2, 1e-4)
        single = {
            wd: LogRegEvaluator(weight_decay=wd).evaluate(*splits, num_classes=3) for wd in grid
        }
        # Best validation accuracy, the strongest regularisation on ties.
        expected = max(grid, key=lambda wd: (single[wd]["val_acc"], wd))

        selected = LogRegEvaluator(weight_decay=grid).evaluate(*splits, num_classes=3)

        assert selected["weight_decay"] == expected
        assert selected["val_acc"] == single[expected]["val_acc"]
        assert selected["test_acc"] == single[expected]["test_acc"]

    def test_standardization_removes_feature_scale_and_offset(self):
        embeddings, labels, train_idx, val_idx, test_idx = _make_clusters(seed=4)
        g = torch.Generator().manual_seed(0)
        scale = torch.logspace(-3, 3, embeddings.size(1), dtype=embeddings.dtype)
        offset = 100 * torch.randn(embeddings.size(1), generator=g, dtype=embeddings.dtype)
        rescaled = embeddings * scale + offset

        plain = LogRegEvaluator().evaluate(
            embeddings, labels, train_idx, val_idx, test_idx, num_classes=3
        )
        moved = LogRegEvaluator().evaluate(
            rescaled, labels, train_idx, val_idx, test_idx, num_classes=3
        )
        assert plain == moved

    def test_converged_reports_an_exhausted_budget(self):
        splits = _make_clusters(seed=5)
        short = LogRegEvaluator(weight_decay=1e-4, max_iter=2).evaluate(*splits, num_classes=3)
        full = LogRegEvaluator(weight_decay=1e-4).evaluate(*splits, num_classes=3)
        assert not short["converged"]
        assert full["converged"]

    def test_constant_feature_does_not_produce_nans(self):
        embeddings, labels, train_idx, val_idx, test_idx = _make_splits(seed=6)
        embeddings[:, 0] = 3.0  # zero variance on every split
        results = LogRegEvaluator().evaluate(
            embeddings, labels, train_idx, val_idx, test_idx, num_classes=3
        )
        assert 0.0 <= results["test_acc"] <= 1.0

    def test_multilabel_labels_not_squeezed(self):
        n, n_classes = 40, 5
        g = torch.Generator().manual_seed(2)
        embeddings = torch.randn(n, 16, generator=g)
        labels = (torch.rand(n, n_classes, generator=g) > 0.5).float()
        labels[0, 0] = float("nan")  # missing labels are skipped
        idx = torch.randperm(n, generator=g)
        train_idx, val_idx, test_idx = idx[:20], idx[20:30], idx[30:]

        results = LogRegEvaluator(weight_decay=1e-2, multilabel=True).evaluate(
            embeddings, labels, train_idx, val_idx, test_idx, num_classes=n_classes
        )
        assert "val_ap" in results and "test_ap" in results

    def test_multilabel_selection_needs_average_precision(self, monkeypatch):
        import graphssl.evaluation.linear_probe as linear_probe

        monkeypatch.setattr(linear_probe, "HAS_SKLEARN", False)
        embeddings = torch.randn(20, 4)
        labels = (torch.rand(20, 3) > 0.5).float()
        idx = torch.arange(20)
        with pytest.raises(ImportError, match="scikit-learn"):
            LogRegEvaluator(multilabel=True).evaluate(
                embeddings, labels, idx[:10], idx[10:15], idx[15:], num_classes=3
            )

    def test_invalid_arguments(self):
        with pytest.raises(ValueError, match="weight_decay"):
            LogRegEvaluator(weight_decay=[])
        with pytest.raises(ValueError, match="weight_decay"):
            LogRegEvaluator(weight_decay=-1.0)
        with pytest.raises(ValueError, match="max_iter"):
            LogRegEvaluator(max_iter=0)
        # 0.1.0 took (lr, epochs, ...) positionally: fail loudly instead of reading them
        # as (weight_decay, max_iter).
        with pytest.raises(TypeError):
            LogRegEvaluator(0.01, 100)


class TestKNNEvaluator:
    def test_1d_labels_planetoid_style(self):
        embeddings, labels, train_idx, val_idx, test_idx = _make_splits()
        results = KNNEvaluator(k=5).evaluate(embeddings, labels, train_idx, val_idx, test_idx)
        assert 0.0 <= results["val_acc"] <= 1.0
        assert 0.0 <= results["test_acc"] <= 1.0

    def test_2d_single_label_ogb_style_matches_1d(self):
        embeddings, labels_1d, train_idx, val_idx, test_idx = _make_splits(seed=3)
        labels_2d = labels_1d.unsqueeze(-1)

        results_1d = KNNEvaluator(k=5).evaluate(embeddings, labels_1d, train_idx, val_idx, test_idx)
        results_2d = KNNEvaluator(k=5).evaluate(embeddings, labels_2d, train_idx, val_idx, test_idx)
        assert results_1d == results_2d

    def test_chunked_matches_single_pass(self):
        """Scoring the split in row chunks must not change any prediction."""
        splits = _make_splits(n=200, seed=1)
        whole = KNNEvaluator(k=5, chunk_size=10_000).evaluate(*splits)
        for chunk_size in (1, 7, 64):
            assert KNNEvaluator(k=5, chunk_size=chunk_size).evaluate(*splits) == whole

    def test_invalid_chunk_size_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            KNNEvaluator(chunk_size=0)


class _SpyData(Data):
    """Records whether .to() was called on this very object."""

    def to(self, *args, **kwargs):
        self.__dict__["moved"] = True
        return super().to(*args, **kwargs)


class _Identity(torch.nn.Module):
    def forward(self, data):
        return data.x


class TestExtractEmbeddings:
    def test_full_batch_extraction_leaves_the_datamodule_graph_in_place(self):
        """Data.to() mutates in place: extraction must move a copy, or a NeighborLoader built
        on the datamodule's graph would suddenly sample from GPU tensors."""
        data = _SpyData(
            x=torch.randn(6, 4),
            edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
            y=torch.arange(6),
        )
        dm = DataModule(data=data, is_graph_level=False)

        z, y = extract_embeddings(_Identity(), dm, device="cpu")

        assert "moved" not in data.__dict__
        assert torch.equal(z, data.x) and torch.equal(y, data.y)


def _untrained_bgrl(norm_type="batch", encoder="gcn", seed=0):
    from graphssl.config.load import build_model

    torch.manual_seed(seed)
    cfg = {
        "name": "bgrl",
        "encoder": {
            "name": encoder,
            "hidden_dim": 16,
            "num_layers": 2,
            "norm_type": norm_type,
            "pool": False,
        },
    }
    return build_model(cfg, in_channels=8)


def _random_graph(n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    edge_index = torch.randint(0, n, (2, 4 * n), generator=g)
    return Data(x=torch.rand(n, 8, generator=g), edge_index=edge_index, y=torch.zeros(n).long())


class TestGraphNormStatistics:
    """``norm_stats="graph"``: BatchNorm statistics recomputed from the graph before extraction."""

    def test_untrained_encoder_starts_from_identity_statistics(self):
        """The reason for the option: at initialization BatchNorm in eval mode changes nothing,
        so an untrained encoder's embeddings are not normalized at all."""
        model = _untrained_bgrl()
        bn = next(m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d))
        assert torch.equal(bn.running_mean, torch.zeros_like(bn.running_mean))
        assert torch.equal(bn.running_var, torch.ones_like(bn.running_var))

    def test_graph_statistics_equal_the_batch_statistics_of_the_graph(self):
        """With no dropout, eval mode with graph statistics computes what train mode computes on
        the full graph (up to the unbiased variance BatchNorm stores: n / (n - 1))."""
        data = _random_graph()
        dm = DataModule(data=data, is_graph_level=False)
        model = _untrained_bgrl()
        z_graph, _ = extract_embeddings(model, dm, norm_stats="graph")
        model.train()
        with torch.no_grad():
            z_batch = model(data)
        assert torch.allclose(z_graph, z_batch, rtol=1e-2, atol=1e-3)
        z_running, _ = extract_embeddings(model, dm)
        assert not torch.allclose(z_graph, z_running, rtol=1e-2, atol=1e-3)
        # the untrained GCN's embeddings are far smaller without normalization
        assert z_running.std(0).mean() < 0.5 * z_graph.std(0).mean()

    def test_the_callers_model_keeps_its_statistics(self):
        data = _random_graph()
        dm = DataModule(data=data, is_graph_level=False)
        model = _untrained_bgrl()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        z1, _ = extract_embeddings(model, dm)
        extract_embeddings(model, dm, norm_stats="graph")
        z2, _ = extract_embeddings(model, dm)
        after = model.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before)
        assert torch.equal(z1, z2)

    def test_recalibration_replaces_statistics_without_updating_parameters(self):
        from graphssl.evaluation.visualization import _recompute_batchnorm_statistics

        torch.manual_seed(7)
        model = torch.nn.Sequential(
            torch.nn.Linear(5, 8),
            torch.nn.BatchNorm1d(8, momentum=0.01),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.8),
            torch.nn.Linear(8, 4),
            torch.nn.BatchNorm1d(4, momentum=0.1),
        )
        data = torch.randn(127, 5) * 3 + 2
        norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
        parameters = {n: p.detach().clone() for n, p in model.named_parameters()}
        observed = {}

        def capture(module, inputs):
            assert module.training and module.momentum is None
            assert not model[3].training
            observed[module] = inputs[0].detach().clone()

        hooks = [m.register_forward_pre_hook(capture) for m in norms]
        _recompute_batchnorm_statistics(model, lambda: model(data))
        for h in hooks:
            h.remove()
        for m, momentum in zip(norms, [0.01, 0.1], strict=True):
            assert m.num_batches_tracked.item() == 1
            assert torch.allclose(m.running_mean, observed[m].mean(0), atol=1e-6)
            assert torch.allclose(m.running_var, observed[m].var(0, unbiased=True), atol=1e-6)
            assert m.momentum == momentum
        assert all(not m.training for m in model.modules())
        assert all(torch.equal(parameters[n], p) for n, p in model.named_parameters())

    @pytest.mark.parametrize("encoder", ["gcn", "gin", "transformer"])
    def test_without_batchnorm_nothing_changes(self, encoder):
        data = _random_graph(n=120)
        dm = DataModule(data=data, is_graph_level=False)
        model = _untrained_bgrl(norm_type="layer", encoder=encoder)
        z_running, _ = extract_embeddings(model, dm)
        z_graph, _ = extract_embeddings(model, dm, norm_stats="graph")
        assert torch.equal(z_running, z_graph)

    def test_unknown_value_raises(self):
        dm = DataModule(data=_random_graph(n=20), is_graph_level=False)
        with pytest.raises(ValueError, match="norm_stats"):
            extract_embeddings(_untrained_bgrl(), dm, norm_stats="batch")  # type: ignore[arg-type]


class TestEffectiveRank:
    def test_isotropic_embeddings_use_every_dimension(self):
        z = torch.randn(4000, 16, generator=torch.Generator().manual_seed(0))
        assert effective_rank(z) > 15.5

    def test_rank_one_embeddings(self):
        g = torch.Generator().manual_seed(0)
        z = torch.randn(500, 1, generator=g) @ torch.randn(1, 32, generator=g)
        assert effective_rank(z) == pytest.approx(1.0, abs=1e-3)

    def test_counts_only_directions_with_variance(self):
        g = torch.Generator().manual_seed(0)
        z = torch.cat([torch.randn(4000, 3, generator=g), torch.zeros(4000, 13)], dim=1)
        assert effective_rank(z) == pytest.approx(3.0, abs=0.05)

    def test_invariant_to_shift_and_scale(self):
        z = torch.randn(300, 8, generator=torch.Generator().manual_seed(0))
        assert effective_rank(3.0 * z + 5.0) == pytest.approx(effective_rank(z), rel=1e-5)

    def test_no_variance_is_zero(self):
        assert effective_rank(torch.ones(50, 8)) == 0.0


class TestRidgeEvaluator:
    def _linear_data(self, noise=0.0, n=200, dim=8, targets=1, seed=0):
        g = torch.Generator().manual_seed(seed)
        embeddings = torch.randn(n, dim, generator=g)
        weight = torch.randn(dim, targets, generator=g)
        y = embeddings @ weight + 3.0 + noise * torch.randn(n, targets, generator=g)
        idx = torch.randperm(n, generator=g)
        return embeddings, y, idx[: n // 2], idx[n // 2 : 3 * n // 4], idx[3 * n // 4 :]

    def test_recovers_a_linear_target(self):
        embeddings, y, *splits = self._linear_data()
        results = RidgeEvaluator().evaluate(embeddings, y, *splits)
        assert results["test_mae"] < 1e-3 and results["test_rmse"] < 1e-3
        assert results["weight_decay"] == 1e-6  # no noise: the weakest regularisation wins

    def test_1d_targets_match_a_single_column(self):
        embeddings, y, *splits = self._linear_data(noise=0.5)
        assert RidgeEvaluator().evaluate(embeddings, y, *splits) == RidgeEvaluator().evaluate(
            embeddings, y.squeeze(-1), *splits
        )

    def test_weight_decay_is_selected_on_validation_mae(self):
        embeddings, y, *splits = self._linear_data(noise=2.0, n=60, dim=24, seed=1)
        grid = (10.0, 1.0, 0.1, 1e-3)
        single = {
            wd: RidgeEvaluator(weight_decay=wd).evaluate(embeddings, y, *splits) for wd in grid
        }
        expected = min(grid, key=lambda wd: (single[wd]["val_mae"], -wd))
        selected = RidgeEvaluator(weight_decay=grid).evaluate(embeddings, y, *splits)
        assert selected["weight_decay"] == expected
        assert selected["test_mae"] == pytest.approx(single[expected]["test_mae"])

    def test_standardization_removes_feature_scale_and_offset(self):
        embeddings, y, *splits = self._linear_data(noise=0.5, seed=2)
        embeddings = embeddings.double()  # float32 loses the small-scale columns to the offset
        scale = torch.logspace(-3, 3, embeddings.size(1), dtype=torch.float64)
        moved = RidgeEvaluator().evaluate(embeddings * scale + 50.0, y, *splits)
        plain = RidgeEvaluator().evaluate(embeddings, y, *splits)
        assert moved["weight_decay"] == plain["weight_decay"]
        assert moved["test_mae"] == pytest.approx(plain["test_mae"], rel=1e-4)

    def test_several_targets_and_constant_features(self):
        embeddings, y, *splits = self._linear_data(noise=0.1, targets=3, seed=3)
        embeddings[:, 0] = 1.0  # zero variance
        results = RidgeEvaluator().evaluate(embeddings, y, *splits)
        assert 0.0 <= results["test_mae"] < 1.0

    def test_invalid_inputs(self):
        embeddings, y, *splits = self._linear_data()
        with pytest.raises(ValueError, match="weight_decay"):
            RidgeEvaluator(weight_decay=[])
        y[0, 0] = float("nan")
        with pytest.raises(ValueError, match="NaN"):
            RidgeEvaluator().evaluate(embeddings, y, *splits)


class TestRocAuc:
    """``LogRegEvaluator(metric="roc_auc")`` and ``roc_auc`` (binary heterophilous graphs, E10)."""

    def test_matches_scikit_learn_with_ties(self):
        sklearn_metrics = pytest.importorskip("sklearn.metrics")
        from graphssl.evaluation.linear_probe import roc_auc

        g = torch.Generator().manual_seed(0)
        labels = torch.randint(0, 2, (500,), generator=g)
        scores = torch.randint(0, 20, (500,), generator=g).double()  # many ties
        expected = sklearn_metrics.roc_auc_score(labels.numpy(), scores.numpy())
        assert roc_auc(scores, labels) == pytest.approx(expected, abs=1e-12)

    def test_extreme_and_degenerate_values(self):
        from graphssl.evaluation.linear_probe import roc_auc

        labels = torch.tensor([0, 0, 1, 1])
        assert roc_auc(torch.tensor([0.1, 0.2, 0.8, 0.9]), labels) == 1.0
        assert roc_auc(torch.tensor([0.9, 0.8, 0.2, 0.1]), labels) == 0.0
        assert roc_auc(torch.zeros(4), labels) == 0.5
        assert roc_auc(torch.ones(3), torch.zeros(3, dtype=torch.long)) != roc_auc(
            torch.ones(3), torch.zeros(3, dtype=torch.long)
        )  # NaN: one class only

    def test_selection_on_validation_auc(self):
        x, y, *splits = _make_clusters(num_classes=2, seed=5)
        grid = (1.0, 1e-2, 1e-4)
        single = {
            wd: LogRegEvaluator(weight_decay=wd, metric="roc_auc").evaluate(
                x, y, *splits, num_classes=2
            )
            for wd in grid
        }
        expected = max(grid, key=lambda wd: (single[wd]["val_auc"], wd))
        selected = LogRegEvaluator(weight_decay=grid, metric="roc_auc").evaluate(
            x, y, *splits, num_classes=2
        )
        assert set(selected) == {"val_auc", "test_auc", "weight_decay", "converged"}
        assert selected["weight_decay"] == expected
        assert 0.5 < selected["test_auc"] <= 1.0

    def test_refuses_multiclass_and_multilabel(self):
        x, y, *splits = _make_clusters(num_classes=3)
        with pytest.raises(ValueError, match="binary"):
            LogRegEvaluator(metric="roc_auc").evaluate(x, y, *splits, num_classes=3)
        with pytest.raises(ValueError):
            LogRegEvaluator(metric="roc_auc", multilabel=True)
        with pytest.raises(ValueError):
            LogRegEvaluator(metric="f1")
