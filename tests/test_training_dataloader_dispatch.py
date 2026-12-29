from types import SimpleNamespace

import pytest

from examples.utils.args_utils import update_config_from_args
from examples.utils.training import (
    _call_with_supported_kwargs,
    make_dataloaders_fn,
    parse_train_args,
)


def test_dataloader_dispatch_drops_problem_specific_arguments():
    def loader(*, split, batch_size, steps, noise=0.0):
        return split, batch_size, steps, noise

    result = _call_with_supported_kwargs(
        loader,
        split="train",
        batch_size=4,
        steps=8,
        noise=0.1,
        keep_ratio=0.5,
        masking_strategy="complement",
    )

    assert result == ("train", 4, 8, 0.1)


def test_dataloader_dispatch_preserves_kwargs_factories():
    def loader(**kwargs):
        return kwargs

    result = _call_with_supported_kwargs(loader, split="train", keep_ratio=0.5)

    assert result == {"split": "train", "keep_ratio": 0.5}


def test_training_parser_exposes_seed_and_gpu_arguments():
    args, config = parse_train_args(
        [
            "--problem",
            "kdv",
            "--model",
            "gukno",
            "--seed",
            "17",
            "--gpu",
            "2",
        ]
    )
    update_config_from_args(config, args)

    assert args.seed == 17
    assert config.seed == 17
    assert args.gpu == 2


def test_training_parser_defaults_seed_to_zero():
    args, config = parse_train_args(
        ["--problem", "kdv", "--model", "gukno"]
    )
    update_config_from_args(config, args)

    assert args.seed == 0
    assert config.seed == 0


def test_training_parser_rejects_negative_seed():
    with pytest.raises(SystemExit):
        parse_train_args(
            [
                "--problem",
                "kdv",
                "--model",
                "gukno",
                "--seed",
                "-1",
            ]
        )


def test_training_seed_is_forwarded_to_train_and_validation_dataloaders():
    calls = []

    def loader(**kwargs):
        calls.append(kwargs)
        return kwargs

    problem_spec = SimpleNamespace(
        dataloaders_module=SimpleNamespace(get_dataloaders=loader)
    )
    config = SimpleNamespace(
        seed=23,
        dataloader=SimpleNamespace(batch_size=4, num_steps=8),
    )

    train_loader, validation_loader = make_dataloaders_fn(
        problem_spec,
        "gukno",
    )(config)

    assert train_loader["seed"] == 23
    assert validation_loader["seed"] == 23
    assert [call["seed"] for call in calls] == [23, 23]
    assert all("keep_ratio" not in call for call in calls)
    assert all("masking_strategy" not in call for call in calls)
