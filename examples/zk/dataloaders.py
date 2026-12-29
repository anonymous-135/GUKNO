"""Trajectory batches for Zakharov-Kuznetsov; see ``examples.utils.data``."""

from functools import partial

from examples.utils.data import trajectory_loader

get_dataloaders = partial(trajectory_loader, "zk")
