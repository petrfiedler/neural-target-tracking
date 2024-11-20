from TrackGenerator import TrackGenerator
from config import (
    TRAIN_DIR,
    N_TRACKS_TRAIN,
    STEPS_TRAIN,
    VAL_DIR,
    N_TRACKS_VAL,
    STEPS_VAL,
    TRAIN_DIR_TUNING,
    N_TRACKS_TRAIN_TUNING,
    STEPS_TRAIN_TUNING,
    VAL_DIR_TUNING,
    N_TRACKS_VAL_TUNING,
    STEPS_VAL_TUNING,
)
import os

if __name__ == "__main__":
    directory = (TRAIN_DIR, VAL_DIR, TRAIN_DIR_TUNING, VAL_DIR_TUNING)
    n_tracks = (
        N_TRACKS_TRAIN,
        N_TRACKS_VAL,
        N_TRACKS_TRAIN_TUNING,
        N_TRACKS_VAL_TUNING,
    )
    steps = (STEPS_TRAIN, STEPS_VAL, STEPS_TRAIN_TUNING, STEPS_VAL_TUNING)

    for i in range(len(directory)):
        if not os.path.exists(directory[i]):
            os.makedirs(directory[i])
        else:
            for file in os.listdir(directory[i]):
                os.remove(os.path.join(directory[i], file))

        generator = TrackGenerator()

        for j in range(n_tracks[i]):
            track = generator.generate_track(steps=steps[i])

            with open(os.path.join(directory[i], f"track_{j}.txt"), "w") as f:
                for j, state in enumerate(track):
                    line = " ".join(map(str, state))
                    f.write(f"{line}")
                    if j < len(track) - 1:
                        f.write("\n")
