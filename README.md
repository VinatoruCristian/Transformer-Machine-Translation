# English-to-French translation with a Transformer

[Open the experiment in Google Colab](https://colab.research.google.com/drive/1LE5b_bhyRU9Kd2609JYxqyHeaoHlayhH?usp=sharing) · [Browse the notebook](Transformer.ipynb) · [Compare all 300 predictions](test.tsv)

Does splitting attention into four heads improve translation when the parameter count stays fixed? This project compares two small PyTorch Transformers trained from scratch on short English–French sentence pairs. Both have 180,301 parameters. The single-head model scored higher overall, but individual examples tell a more nuanced story.

| Input | One head | Four heads |
|---|---|---|
| I like my job. | J’aime mes du bon travail. | J’aime mon travail. |
| I need time. | J’ai besoin de temps. | J’ai besoin de temps. |

For the second sentence, the reference is *Il me faut du temps.* Both models preserve the meaning despite using different words. Exact matching misses that distinction.

## Run the interactive demo

The Romanian-language Streamlit app loads both checkpoints on CPU. Use short statements of two to five simple words. The app flags unknown words and lets you inspect individual attention heads or their average.

**Windows:** Install 64-bit Python 3.12, extract the repository and double-click `Porneste.bat`. The first launch installs dependencies over the internet. Keep the terminal open and visit [localhost](http://127.0.0.1:8501).

**Manual setup:** From the repository root, in an activated Python 3.12 virtual environment, run:

```bash
python -m pip install -r interfata.txt
python -m streamlit run app.py
```

Run `python verifica.py` to compare the checkpoints with the saved test predictions and exercise the interface.

## Inspect cross-attention

![Mean cross-attention for I like my job, with English tokens in columns and French tokens in rows](atentie.png)

When the four-head model generates *mon*, it assigns an average weight of **0.72** to *my*. For *travail*, both *job* and the final period receive about 0.30. Each row sums to one before rounding. These weights describe attention, not translation confidence.

## Results

| Run | Heads | Best validation epoch | Corpus BLEU | Exact matches |
|---|---:|---:|---:|---:|
| Local checkpoints | 1 | 13 | 37.13 | 53/300 |
| Local checkpoints | 4 | 13 | 36.12 | 51/300 |
| Colab retraining | 1 | 15 | 37.48 | 51/300 |
| Colab retraining | 4 | 13 | 34.72 | 46/300 |

The app reports the local run. The linked Colab notebook records a separate training run. The cause of the variation was not isolated. Both runs use seed 42, so they do not establish how stable the difference is across random initializations.

![Validation cross-entropy over 20 epochs for the two local models](curbe.png)

## Reproduce the experiment

Open the notebook and run all cells on CPU with `rebuild=False` to use the embedded dataset. Change the final call to `demo('I see a book.')` to try another sentence without retraining.

For a fresh run from the upstream archive, use a separate working copy. The script **overwrites checkpoints, data, predictions and plots**. The upstream dataset can change.

```bash
python -m pip install -r requirements.txt
python experiment.py
```

- **Architecture:** One encoder block and one decoder block, learned positional embeddings, explicit scaled dot-product attention, causal and padding masks, residual connections and layer normalization. The model splits 64 dimensions into either one head of 64 or four heads of 16.
- **Training:** Adam, learning rate 0.003, batch size 128, 20 epochs. Each model retains the checkpoint with the lowest validation cross-entropy.
- **Evaluation:** Greedy decoding and SacreBLEU 2.6.0 with one reference, exponential smoothing and no extra tokenization. Inputs and references are already lowercased and tokenized.

## Data and scope

The experiment uses [Tatoeba sentence pairs distributed by ManyThings](https://www.manythings.org/anki/) under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). The text was normalized, deduplicated by source and filtered for length and frequent vocabulary in both languages. These restrictions limit generalization to longer or unfamiliar sentences.

| File | Contents |
|---|---|
| [date.tsv](date.tsv) | 2,359 training, 300 validation and 300 test pairs in order. The final column preserves author credits and sentence IDs. |
| [test.tsv](test.tsv) | Source, reference, one-head prediction and four-head prediction |
| [istoric.tsv](istoric.tsv) | Head count, epoch and validation loss |
| [motor.py](motor.py) | Model architecture, checkpoint loading and inference |
| [app.py](app.py) | Translation, heatmap and evaluation views |

Keep the sentence credits when redistributing the data. The examples above come from CK and sacredceltic on Tatoeba.

## References

- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Papineni et al. (2002). [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/).
- Post (2018). [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/).

**Cristian Ionel Vînătoru** · MSc Software Engineering, University of Craiova
