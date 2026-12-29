if __name__ == "__main__":
    import argparse
    import jax.numpy as jnp
    from dataloaders import get_dataloaders
    from gukno.utils.device_selection import non_negative_int
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description="Compute CE training-set statistics.")
    parser.add_argument("--seed", type=non_negative_int, default=0)
    args = parser.parse_args()

    train_loader = get_dataloaders(
        split="train",
        batch_size=2,
        seed=args.seed,
        mean=[0.0,0.0,0.0,0.0],
        std = [1.0,1.0,1.0,1.0],
        sample_timepoints=False,
        temporal_resolution=21,
        spatial_resolution=(64, 64),
    )

    mean = jnp.zeros(4)
    std = jnp.zeros(4)
    r_sq = 0.0
    for batch in tqdm(train_loader):
        u_0, u, t = batch
        mean = mean + jnp.mean(u, axis=tuple(range(u.ndim-1)))
        std = std + jnp.std(u, axis=tuple(range(u.ndim-1)))
        r_sq = max(jnp.max(jnp.sum(u**2, axis=(-1, -2, -3))), r_sq)

    mean = mean / len(train_loader)
    std = std / len(train_loader)
    print(f"Mean: {mean}, Std: {std}")

    for batch in tqdm(train_loader):
        u_0, u, t = batch


        r_sq = max(jnp.max(jnp.sum(((u - mean)/std)**2, axis=(-1, -2, -3))), r_sq)

    print(f"Max R^2: {r_sq}")
