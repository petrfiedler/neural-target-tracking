# training dataset
TRAIN_DIR = "data/train"
N_TRACKS_TRAIN = 10000
STEPS_TRAIN = 100

# validation dataset
VAL_DIR = "data/val"
N_TRACKS_VAL = 1000
STEPS_VAL = 100

# training dataset for hyperparameter tuning
TRAIN_DIR_TUNING = "data/train-tuning"
N_TRACKS_TRAIN_TUNING = 2000
STEPS_TRAIN_TUNING = 50

# validation dataset for hyperparameter tuning
VAL_DIR_TUNING = "data/val-tuning"
N_TRACKS_VAL_TUNING = 500
STEPS_VAL_TUNING = 50

# prediction
MAX_HISTORY_LENGTH = 4

# training
MAX_EPOCHS = 1000
PATIENCE = 10

# hyperparameter tuning
N_TRIALS = 100
RNN_TYPE_OPTIONS = ["LSTM", "GRU"]
HIDDEN_DIM_OPTIONS = [32, 64, 128]
NUM_LAYERS_MIN = 1
NUM_LAYERS_MAX = 4
DROPOUT_RATE_MIN = 0
DROPOUT_RATE_MAX = 0.5
DROPOUT_RATE_STEP = 0.1
LEARNING_RATE_MIN = 1e-4
LEARNING_RATE_MAX = 1e-2
BATCH_SIZE_OPTIONS = [16, 32, 64]
