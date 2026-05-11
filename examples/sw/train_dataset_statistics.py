if __name__ == "__main__":
    import numpy as np
    from dataloaders import get_dataloaders
    from tqdm import tqdm

    train_loader = get_dataloaders(
        split="train",
        batch_size=32,
        mean=np.array([0.0], dtype=np.float32),
        std=np.array([1.0], dtype=np.float32),
    )

    mean_accum = 0.0
    std_accum = 0.0
    count = 0

    for batch in tqdm(train_loader, desc="Computing statistics"):
        u_0, u = batch
        mean_accum += np.mean(u)
        std_accum += np.std(u)
        count += 1

    mean = mean_accum / count
    std = std_accum / count

    print(f"Mean: {mean}, Std: {std}")
