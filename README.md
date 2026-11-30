# Attention-Based Phoneme-to-Grapheme Conversion

Speech systems encounter pronunciations that fall outside their vocabulary. A sequence model can learn to propose spellings while handling input and output sequences of different lengths.

## Project

Built a character-level sequence-to-sequence model with a bidirectional LSTM encoder and an autoregressive LSTM decoder, then evaluated Bahdanau attention and nucleus sampling. The course CV reports 0.213 test character error rate and 0.734 word error rate for the attention model. Coursework at Instituto Superior Técnico, completed with João Leitão.

## Reproduce

Run this self-contained example from the repository root:

```sh
python -m pip install -r requirements.txt
python demo_data.py
python hw2-q3.py train --use_attn --data_dir data/demo --checkpoint_name data/demo/model.pt --hidden_size 32 --n_epochs 25
python hw2-q3.py test --use_attn --data_dir data/demo --checkpoint_name data/demo/model.pt --hidden_size 32 --benchmark
```

The demo generates synthetic train, validation, and test splits with a fixed seed. For the original experiment, use the course's three TSV files in place of the synthetic splits and the default hidden size of 128. The [course materials](https://drive.google.com/file/d/1Ds7hPKMuorR7Ad38ww0_DYIwM9Km_cgc/view) and [WikiPron paper](https://aclanthology.org/2020.lrec-1.521/) document the coursework data source. The original checkpoint and TSVs are excluded from this repository.

## Reported results

![Coursework metrics](figures/course-results.png)

The figure summarizes the original reported scores.

## Batched decoding benchmark

![CPU decoding latency with identical greedy predictions](figures/decoding-latency.svg)

The portfolio implementation decodes 64 examples at a time, masking completed sequences and retaining the original sample order. On 1,000 test examples with the submitted attention checkpoint, it reproduced every single-example greedy prediction. A single-threaded CPU run took **2.36 s** with single-example decoding and **0.24 s** in batches, about **9.8× faster**. Greedy CER and WER were **0.2076** and **0.7140**. These scores describe the rerun with greedy decoding and are reported separately from the coursework scores above. Use `--benchmark` to repeat the comparison. [Benchmark measurements](figures/benchmark.json)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A illustrates the input and target representation. Panel B compares identical greedy predictions over 1,000 test examples. [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.

The fixed [synthetic dataset](examples/) includes train, validation, and test TSVs.
