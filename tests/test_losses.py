import pytest


torch = pytest.importorskip("torch")

from astroblur.losses import RestorationLoss, flux_loss, gradient_loss


def test_losses_are_zero_for_identical_images() -> None:
    value = torch.rand(2, 1, 32, 32)
    apertures = torch.ones(2, 1, 32, 32)

    total, terms = RestorationLoss()(value, value, apertures)

    assert float(total) < 1e-5
    assert all(float(term) < 1e-5 for term in terms.values())


def test_flux_loss_detects_integrated_flux_change() -> None:
    target = torch.ones(1, 1, 8, 8)
    prediction = target * 1.1
    apertures = torch.ones(1, 1, 8, 8)

    assert float(flux_loss(prediction, target, apertures)) == pytest.approx(0.1, rel=1e-4)


def test_gradient_loss_detects_edge_change() -> None:
    target = torch.zeros(1, 1, 8, 8)
    target[..., 4:] = 1.0
    prediction = torch.zeros_like(target)

    assert float(gradient_loss(prediction, target)) > 0.0
