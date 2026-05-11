if __name__ == "__main__":
    import numpy as np
    from dataloaders import get_dataloaders
    from tqdm import tqdm

    train_loader = get_dataloaders(
        split="train",
        batch_size=30,
        steps = 64,
        mean=np.array([0.0, 0.0], dtype=np.float32),
        std=np.array([1.0, 1.0], dtype=np.float32),
    )

    mean_accum = 0.0
    std_accum = 0.0
    count = 0

    for batch_idx, batch in enumerate(tqdm(iter(train_loader), desc="Computing statistics")):
        if batch_idx >= 25:
            break
        u = np.concatenate((batch[0][:, None],batch[1],), axis=1)
        mean_accum += np.mean(u)
        std_accum += np.std(u)
        count += 1

    mean = mean_accum / count
    std = std_accum / count

    print(f"Mean: {mean}, Std: {std}")