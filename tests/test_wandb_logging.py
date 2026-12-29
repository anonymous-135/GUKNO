from unittest import mock

from gukno.training.loop import _log_wandb_run_metadata


def test_run_metadata_does_not_reuse_the_restored_optimizer_step():
    payload = {"model": object(), "learning_rate_schedule": object()}

    with mock.patch("gukno.training.loop.wandb.log") as wandb_log:
        _log_wandb_run_metadata(payload)

    # Omitting ``step`` lets a resumed run use W&B's next internal step. This
    # prevents a new curriculum stage from trying to write, for example, step
    # 40,000 after the preceding stage has already advanced W&B to 40,001.
    wandb_log.assert_called_once_with(payload)
