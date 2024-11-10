from TrackGenerator import TrackGenerator
import os

DATA_DIR = "data"
N_TRACKS = 10000
STEPS = 100

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)
else:
    for file in os.listdir(DATA_DIR):
        os.remove(os.path.join(DATA_DIR, file))

generator = TrackGenerator()

for i in range(N_TRACKS):
    track = generator.generate_track(steps=STEPS)

    with open(os.path.join(DATA_DIR, f"track_{i}.txt"), "w") as f:
        for j, state in enumerate(track):
            line = " ".join(map(str, state))
            f.write(f"{line}")
            if j < len(track) - 1:
                f.write("\n")
