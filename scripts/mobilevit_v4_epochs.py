"""Export one full-precision JSON per epoch and summaries after atomic history saves."""
import json
import os
import tempfile
from pathlib import Path


def save_record(path, data):
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if path.exists() and path.read_bytes() == encoded:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)

def export_records(root, final=False, colab=None):
    colab = colab or {}
    all_rows = []
    for seed in (42,123,2026):
        from_colab = colab.get(str(seed),0)
        folder = root / f"seed{seed}"
        source = folder / "history.json"
        if not source.is_file() and not final:
            continue
        h = json.loads(source.read_bytes())
        keys = ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1", "lrs")
        count = h["epoch"]
        assert from_colab <= count <= 80 and all(len(h[k]) == count for k in keys)
        if final:
            assert count == 80, seed
        best, rows = 0, []
        for i in range(count):
            diff = h["val_f1"][i] - h["val_f1"][best]
            if diff > 1e-5 or (abs(diff) <= 1e-5 and h["val_loss"][i] < h["val_loss"][best]):
                best = i
            item = dict(model="mobilevit_s_ms_se", seed=seed, epoch=i+1, total_epochs=80,
                        platform="Colab" if i < from_colab else "Kaggle", gpu="Tesla T4",
                        **{k:h[k][i] for k in keys[:-1]}, lr=h["lrs"][i],
                        best_epoch=best+1, best_val_f1=h["val_f1"][best], is_best_so_far=(i==best))
            rows.append(item)
            save_record(folder / "epochs" / f"epoch_{i+1:03}.json", item)
        assert best+1 == h["best_epoch"] and h["val_f1"][best] == h["best_val_macro_f1"]
        save_record(folder / "epochs.json", rows)
        all_rows.extend(rows)
    if final:
        assert len(all_rows) == len({(r["seed"],r["epoch"]) for r in all_rows}) == 240
    if all_rows:
        save_record(root / "all_epochs.json", all_rows)
    return len(all_rows)
