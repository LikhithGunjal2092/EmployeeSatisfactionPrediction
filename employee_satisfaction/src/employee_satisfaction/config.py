from dataclasses import dataclass

@dataclass
class TrainConfig:
    random_state: int = 42
    batch_size: int = 128
    max_epochs: int = 150
    patience: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.15
    test_split: float = 0.15

    loss: str = "mse"           # "mse" | "mae" | "huber"
    huber_delta: float = 0.1    # Huber beta (a.k.a. delta) if loss == "huber"
    dropout: float = 0.2        # MLP dropout
    output_activation: str = "auto"  # "auto" | "sigmoid" | "none"
    add_interactions: str = "none"   # "none" | "basic"