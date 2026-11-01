
# A5 - Participant-Level Dataset Splitting

import json
import pandas as pd
from sklearn.model_selection import train_test_split

metadata = pd.read_csv("data/metadata.csv")

participants = metadata[
    ["participant_id", "skill_level"]
].drop_duplicates()

assert participants["participant_id"].is_unique

train, remaining = train_test_split(
    participants,
    train_size=39,
    random_state=42,
    stratify=participants["skill_level"]
)

val, test = train_test_split(
    remaining,
    test_size=8,
    random_state=42,
    stratify=remaining["skill_level"]
)

splits = {
    "train": sorted(train["participant_id"].tolist()),
    "val": sorted(val["participant_id"].tolist()),
    "test": sorted(test["participant_id"].tolist())
}

train_ids = set(splits["train"])
val_ids = set(splits["val"])
test_ids = set(splits["test"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)
assert len(train_ids | val_ids | test_ids) == 55

for name, ids in splits.items():
    subset = metadata[metadata["participant_id"].isin(ids)]

    assert subset["stroke_type"].nunique() == 12

    beginners = subset[
        subset["skill_level"] == "beginner"
    ]["participant_id"].nunique()

    experts = subset[
        subset["skill_level"] == "expert"
    ]["participant_id"].nunique()

    print(
        f"{name}: {len(ids)} participants, "
        f"{len(subset)} videos, "
        f"{beginners} beginners, {experts} experts, "
        f"12 classes"
    )

with open("data/splits.json", "w") as file:
    json.dump(splits, file, indent=4)

print("\nA5 completed: No participant overlap.")
