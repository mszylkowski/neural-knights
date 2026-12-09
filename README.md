<h1 align="center">
<img src="./assets/logo.png" width="200" alt="Neural Knights Logo"><br>
Neural Knights — Deep Learning Chess Engine
</h1>

<p align="center">
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-FFD43B?style=for-the-badge&logo=python&logoColor=blue" alt="Python"></a>
  <a href="https://lichess.org/@/NeuralKnight1500"><img src="https://img.shields.io/badge/Lichess_Bot-@NeuralKnight1500-202124?style=for-the-badge&logo=lichess&logoColor=white" alt="Play on Lichess"></a>
</p>

<p align="center">
  <a href="https://github.com/mszylkowski">
    <img src="https://avatars.githubusercontent.com/u/22420856" height="20" alt="Matias Szylkowski"> Matias Szylkowski
  </a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://github.com/rabrener">
    <img src="https://avatars.githubusercontent.com/u/16889614" height="20" alt="Reuven Brener"> Reuven Brener
  </a>
</p>

**Neural Knights** is an open-source deep learning chess engine built in **PyTorch**, trained on millions of games from the [Lichess Database](https://database.lichess.org/#standard_games) to predict strong, human-like moves across multiple neural architectures (**Linear**, **Large CNN**, and **ResNet**).

- **Play online:** Challenge the bot on Lichess at **[@NeuralKnight1500](https://lichess.org/@/NeuralKnight1500)** (see the [Lichess forum thread](https://lichess.org/forum/general-chess-discussion/please-play-our-final-class-project-bot#smDfKtAZ)).

---

## Architecture & Repository Layout

```text
.
├── models/
│   ├── linear.py          # Baseline linear move predictor
│   ├── large_cnn.py       # Deep convolutional board evaluator
│   └── resnet.py          # Residual network (ResNet) chess policy model
├── configs/               # YAML training configs (linear, large_cnn, resnet)
├── pgn_to_positions.py    # PGN parser → tensor board-plane dataset generator
├── train.py               # PyTorch training & validation pipeline
├── puzzles.py             # Tactical puzzle evaluation benchmark
├── tournament.py          # Head-to-head model tournament runner
├── play.py / play_online.py # Local CLI & browser UI to play against trained runs
└── lichess/               # Lichess Bot API integration
```

---

## Installation

1. *(Optional)* Create a Conda or virtual environment (e.g., `conda create -n neural-knights python=3.10`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Install [PyTorch](https://pytorch.org/get-started/locally) with CUDA support if training on a GPU (or CPU-only for inference).

---

## Training

1. Download PGN datasets from the [Lichess Database](https://database.lichess.org/#standard_games) and preprocess them (see [`data/README.md`](./data/README.md)).
2. Start training with a model config from `configs/`:
   ```bash
   python -m train --test
   ```
   Remove `--test` to save checkpoints and logs under `runs/`.

---

## Playing & Evaluation

- **Play in browser (`localhost:8080`):**
  ```bash
  python -m play_online -r <run_name> --config=configs/resnet.yaml
  ```
- **Run tactical puzzles or model tournaments:**
  ```bash
  python -m puzzles
  python -m tournament
  ```
- **Host as a Lichess Bot:** See [`lichess/README.md`](./lichess/README.md).
