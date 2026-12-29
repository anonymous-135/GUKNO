import math

import pytest

from gukno.training.loop import _accept_periodic_validation


def check(value, *, previous_failed=False, terminal=False, loss=1., norm=1.):
    return _accept_periodic_validation(
        {"val/total_loss": 0.1, "val/physical": value},
        train_loss=loss, grad_norm=norm, step=1000,
        previous_failed=previous_failed, terminal=terminal,
    )


def test_single_invalid_check_can_recover_and_reset_grace():
    failed = False
    outcomes = []
    for value in (math.nan, 0.2, math.inf, 0.3):
        usable = check(value, previous_failed=failed)
        outcomes.append(usable)
        failed = not usable
    assert outcomes == [False, True, False, True]


@pytest.mark.parametrize('value', [math.nan, math.inf])
def test_two_consecutive_invalid_checks_abort(value):
    with pytest.raises(RuntimeError, match='second consecutive failure'):
        check(value, previous_failed=True)


def test_no_grace_at_terminal_check():
    with pytest.raises(RuntimeError, match='terminal check'):
        check(math.nan, terminal=True)


@pytest.mark.parametrize('loss,norm', [(math.nan, 1.), (1., math.inf)])
def test_nonfinite_training_does_not_get_grace(loss, norm):
    with pytest.raises(RuntimeError, match='training diagnostics'):
        check(math.nan, loss=loss, norm=norm)


def test_custom_metrics_without_training_loss_fail_closed_only_on_bad_validation():
    assert check(0.1, loss=None)
    with pytest.raises(RuntimeError, match='training loss unavailable'):
        check(math.nan, loss=None)
