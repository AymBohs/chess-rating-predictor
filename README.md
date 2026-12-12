# Predicting a Chess Player's Rating from a Single Game

Can a neural network estimate how strong two chess players are just by watching one game, with no knowledge of their current ratings?

This project trains sequence models on 300,000 rated blitz games from the [Lichess open database](https://database.lichess.org) to predict both players' ratings from the **moves played**, the **time spent on each move**, and the **result**. The final model, an LSTM, cuts the rating error by **29%** compared with guessing the average rating, on players it has never seen.

(Course project for MGSC 673 (Deep Learning), McGill University.)

---

## Results

| Model | Test MAE (rating points) | Test gap MAE | Parameters | Training time |
|---|---|---|---|---|
| Baseline (predict average rating) | 224.9 | 104.2 | — | — |
| Gradient boosting (summary features) | 195.5 | 102.3 | — | 31 s |
| Transformer V1 (whole-game pooling) | 165.7 | 101.9 | 1.08M | ~17 min |
| Transformer V2 (per-player pooling) | 162.6 | 102.7 | 1.08M | ~35 min |
| Transformer V2, width 256 | 162.6 | 101.4 | ~4M | ~85 min |
| LSTM without clocks | 164.5 | — | 0.53M | ~10 min |
| **LSTM (final model)** | **158.7** | **102.1** | **0.53M** | **~10 min** |

*MAE = mean absolute error. Gap MAE = error on the predicted difference between the two players.*

### Key findings

- **The move sequence matters.** Gradient boosting on time-use statistics recovers only about half of the improvement over the baseline; the rest needs a sequence model.
- **The LSTM beat the transformers** with half the parameters and 3–4× faster training. Larger transformers mainly overfit.
- **Clocks help, but modestly:** removing them raises the error by about 6 points.
- **The first 20–25 moves carry most of the signal.** Seeing the full game improves the error by only ~6 points over the first 40 plies.
- **More data keeps helping:** each doubling of the training set improved the error by 7–8 points, with no sign of levelling off.
- **Telling the two players apart is the hard part.** No model meaningfully beat the baseline on the rating gap, because Lichess pairs players of similar strength, so one game says little about who is stronger.

---

## Data

- **Source:** the Lichess open database (CC0), streamed from the [`Lichess/standard-chess-games`](https://huggingface.co/datasets/Lichess/standard-chess-games) dataset on Hugging Face, so only the needed games are downloaded.
- **Month:** April 2017, the first month with clock times.
- **Filters:** rated blitz games that ended normally (checkmate, resignation or draw), with both ratings, clock data on every move, and at least 40 plies.
- **Size:** 300,000 games, split **50/25/25 by player** (no player appears in more than one split), so the test set measures performance on unseen players.

Each game is encoded as:
- **Moves:** UCI notation (e.g. `e2e4`) mapped to integer IDs, cut or padded to 128 plies.
- **Clocks:** time spent on each move and time left, as fractions of the game's expected length.
- **Result:** White win, draw or Black win.

---

## Model

The final model embeds each ply (move + clocks + side + result), runs a 2-layer LSTM over the game, averages **White's and Black's moves separately**, and passes each summary through a shared head to output that player's rating.

| Choice | Value |
|---|---|
| Loss | L1 (mean absolute error) |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 3e-4 peak, one-cycle schedule |
| Batch size | 256 |
| Epochs | 20, best epoch chosen by validation MAE |
| Regularization | Dropout 0.1, gradient clipping 1.0 |

---

## Using the model

Beyond the test set, the notebook:
- measures **how many moves** the model needs to estimate a rating;
- breaks down **error by rating band** (most accurate for 1600–1800, pulls beginners and strong players toward the average);
- tests the 2017-trained model on **2025 games** (still 25% better than the baseline, but ratings have become more spread out);
- includes a **demo** that predicts both players' ratings from any PGN with clock times, from Lichess or Chess.com.

```python
predict_pgn(my_pgn)
# Mike01010101: predicted 1767  (actual 1797)
# EngrUwat: predicted 1742  (actual 1771)
```

---

## How to run

The project runs in **Google Colab** as a single notebook, `chess_elo_predictor.ipynb`.

1. **Runtime:** data preparation runs on CPU, training needs a GPU (T4 or better).
2. **Google Drive:** mount Drive when prompted. Data, trained models and training histories are saved to `/content/drive/MyDrive/` so later sections never rebuild them.
3. **Hugging Face (recommended):** the dataset is public and streams without an account, but a free **Read** token stored in Colab's **Secrets** panel as `HF_TOKEN` avoids rate limits.
4. **Long cells:** building the dataset takes about 55 minutes on CPU; each transformer takes 35–85 minutes to train, the LSTM about 10. All outputs are saved in the notebook, so results can be reviewed without rerunning.

**Main libraries:** PyTorch, python-chess, Hugging Face `datasets`, pandas, NumPy, scikit-learn, matplotlib.

---

## Limitations

- Predictions are pulled toward the average: errors reach ~270 points for beginners and ~400 for players above 2200.
- One game is a noisy signal; individual predictions can be off by several hundred points.
- Trained on 2017 Lichess blitz games only; ratings have shifted since, so a deployed model would need retraining.
- Not suitable for accusing players of sandbagging or account sharing: at most, a prompt for human review.

## Future work

- Train on far more games (one month alone holds around 10 million).
- Combine several games per player.
- Add board-level information (a CNN over board positions) or engine evaluations of each move.
- Train on shortened games so ratings can be estimated earlier.

---

## Acknowledgments

Game data from the [Lichess open database](https://database.lichess.org), released under CC0. Thanks to Lichess for making its data openly available.
