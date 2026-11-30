# Attention-Based Phoneme-to-Grapheme Conversion

Speech systems encounter pronunciations that fall outside their vocabulary. A sequence model can learn to propose spellings while handling input and output sequences of different lengths.

## Project

Built a character-level sequence-to-sequence model with a bidirectional LSTM encoder and an autoregressive LSTM decoder, then evaluated Bahdanau attention and nucleus sampling. The course CV reports 0.213 test character error rate and 0.734 word error rate for the attention model. Coursework at Instituto Superior Técnico, completed with João Leitão.

## Reproduce

Install dependencies with `python -m pip install -r requirements.txt` and inspect options with `python hw2-q3.py --help`. The training, validation, and test pronunciation files expected by `data.py` are required separately. The original checkpoint and dataset are omitted from this project copy.

## Reported results

![Coursework metrics](figures/course-results.png)

The figure summarizes the original reported scores.
