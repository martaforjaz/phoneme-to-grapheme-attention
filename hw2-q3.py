import argparse
import random
from time import perf_counter
from functools import partial
from os.path import join
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from data import collate_samples, Seq2SeqDataset, PAD_IDX, SOS_IDX, EOS_IDX
from models import Encoder, Decoder, Seq2Seq, BahdanauAttention, reshape_state

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


def distance(str1, str2):
    """Levenshtein distance using two rows of the dynamic program."""
    if len(str1) < len(str2):
        str1, str2 = str2, str1
    previous = list(range(len(str2) + 1))
    for row, left in enumerate(str1, 1):
        current = [row]
        for column, right in enumerate(str2, 1):
            current.append(min(previous[column] + 1, current[-1] + 1,
                               previous[column - 1] + (left != right)))
        previous = current
    return previous[-1]


def train(data, model, lr, n_epochs, checkpoint_name, max_len=50, monitor_wer=False,
          keep_initial=False):
    model.train()

    train_iter, val_iter, test_iter = data

    # Loss and Optimizer
    # Softmax is internally computed.
    # Set parameters to be updated.
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4) if monitor_wer else None

    val_err_rates = []
    min_err_rate = float("inf")
    if keep_initial:
        cer, wer = evaluate(generate_greedy_batch(model, val_iter, max_len), val_iter)
        min_err_rate = wer if monitor_wer else cer
        print(f"Initial validation CER: {cer:.4f}, WER: {wer:.4f}")
        torch.save(model.state_dict(), checkpoint_name)

    # Training the model
    for epoch in range(n_epochs):
        model.train()
        for src, tgt in train_iter:
            src_lengths = (src != PAD_IDX).sum(1)
            src, tgt = src.to(device), tgt.to(device)
            src_lengths = src_lengths.to(device)

            optimizer.zero_grad()
            outputs, _ = model(src, src_lengths, tgt)
            # Ajustar dimensões do output e do target
            output_dim = outputs.shape[-1]  # Número de classes
            outputs = outputs[:, :-1, :].reshape(-1, output_dim)  # Ignorar último token
            targets = tgt[:, 1:].reshape(-1)  # Ignorar token de início

            # Calcular perda
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        print("Epoch: [%d/%d], Loss: %.4f" % (epoch + 1, n_epochs, loss.detach().item()))

        # validation is always greedy
        cer, wer = evaluate(generate_greedy_batch(model, val_iter, max_len), val_iter)
        val_err_rate = wer if monitor_wer else cer
        print(f"Validation CER: {cer:.4f}, Validation WER: {wer:.4f}")
        if scheduler is not None:
            scheduler.step(val_err_rate)

        if val_err_rate < min_err_rate:
            min_err_rate = val_err_rate
            print("New best error rate found: {:.4f}".format(min_err_rate))
            print("Saving model")
            torch.save(model.state_dict(), checkpoint_name)

        val_err_rates.append(val_err_rate)

    return min_err_rate, val_err_rates


@torch.inference_mode()
def generate_greedy_batch(model, data_iter, max_len):
    model.eval()
    batches = DataLoader(
        data_iter.dataset, batch_size=64, shuffle=False,
        collate_fn=partial(collate_samples, padding_idx=PAD_IDX),
    )
    vocabulary = data_iter.dataset.tgt_vocab
    predictions = []
    for batch in batches:
        src = batch[0].to(device)
        lengths = (src != PAD_IDX).sum(1)
        enc, state = model.encoder(src, lengths)
        if state[0].shape[0] == 2:
            state = reshape_state(state)
        token = torch.full((src.size(0), 1), SOS_IDX, device=device, dtype=torch.long)
        finished = torch.zeros(src.size(0), device=device, dtype=torch.bool)
        steps = [token]
        for _ in range(max_len):
            output, state = model.decoder(token, state, enc, lengths)
            token = model.generator(output.squeeze(1)).argmax(-1, keepdim=True)
            token = token.masked_fill(finished.unsqueeze(1), EOS_IDX)
            steps.append(token)
            finished |= token.squeeze(1).eq(EOS_IDX)
            if finished.all():
                break
        predictions.extend(vocabulary.tensor2string(row) for row in torch.cat(steps, dim=1).cpu())
    return predictions


@torch.inference_mode()
def generate_beam_batch(model, data_iter, max_len, width, length_penalty):
    model.eval()
    batches = DataLoader(data_iter.dataset, batch_size=32, shuffle=False,
                         collate_fn=partial(collate_samples, padding_idx=PAD_IDX))
    vocabulary = data_iter.dataset.tgt_vocab
    predictions = []
    for src, _ in batches:
        src = src.to(device)
        batch = src.size(0)
        source_lengths = (src != PAD_IDX).sum(1)
        encoded, state = model.encoder(src, source_lengths)
        if state[0].shape[0] == 2:
            state = reshape_state(state)
        encoded = encoded.repeat_interleave(width, dim=0)
        source_lengths = source_lengths.repeat_interleave(width)
        state = tuple(item.repeat_interleave(width, dim=1) for item in state)
        sequences = torch.full((batch, width, 1), SOS_IDX, dtype=torch.long, device=device)
        scores = torch.full((batch, width), -torch.inf, device=device)
        scores[:, 0] = 0.0
        lengths = torch.zeros_like(scores, dtype=torch.long)
        finished = torch.zeros_like(scores, dtype=torch.bool)
        batch_offsets = torch.arange(batch, device=device)[:, None] * width
        for _ in range(max_len):
            output, state = model.decoder(sequences[:, :, -1].reshape(-1, 1), state, encoded, source_lengths)
            next_scores = model.generator(output.squeeze(1)).log_softmax(-1).reshape(batch, width, -1)
            next_scores[:, :, PAD_IDX] = -torch.inf
            next_scores[:, :, SOS_IDX] = -torch.inf
            next_scores = next_scores.masked_fill(finished[:, :, None], -torch.inf)
            next_scores[:, :, EOS_IDX] = torch.where(finished, 0.0, next_scores[:, :, EOS_IDX])
            candidates = scores[:, :, None] + next_scores
            candidate_lengths = lengths + (~finished).long()
            ranking = candidates / (((5 + candidate_lengths[:, :, None]) / 6) ** length_penalty)
            selected = ranking.flatten(1).topk(width, dim=1).indices
            parents, tokens = selected // candidates.size(-1), selected % candidates.size(-1)
            scores = candidates.flatten(1).gather(1, selected)
            lengths = candidate_lengths.gather(1, parents)
            finished = finished.gather(1, parents) | tokens.eq(EOS_IDX)
            sequences = torch.cat((sequences.gather(1, parents[:, :, None].expand(-1, -1, sequences.size(-1))),
                                   tokens[:, :, None]), dim=-1)
            rows = (parents + batch_offsets).flatten()
            state = tuple(item.index_select(1, rows) for item in state)
            if finished.all():
                break
        for row in sequences[:, 0].cpu():
            predictions.append(vocabulary.tensor2string(row))
    return predictions


def generate(model, data_iter, max_len=50, p=None):
    # Test the Model
    assert data_iter.batch_size == 1

    model.eval()

    if p is None:
        next_token_func = greedy_next_token
    else:
        next_token_func = partial(nucleus_sampling, p=p)

    predictions = []
    with torch.no_grad():
        for src, tgt in data_iter:
            src_lengths = (src != PAD_IDX).sum(1)
            src, tgt = src.to(device), tgt.to(device)
            src_lengths = src_lengths.to(device)

            # Initially, the generated sequence consists of only a start-of-sequence
            # token. Each subsequent generated token will be appended to this sequence.
            sos_token = torch.full(
                [data_iter.batch_size, 1],
                SOS_IDX,
                dtype=torch.long,
                device=device,
            )
            predicted_sequence = [sos_token]

            encoder_outputs, final_enc_state = model.encoder(src, src_lengths)
            dec_state = final_enc_state

            if dec_state[0].shape[0] == 2:
                dec_state = reshape_state(dec_state)

            for _ in range(max_len):
                prev_token = predicted_sequence[-1]

                output, dec_state = model.decoder(
                    prev_token, dec_state, encoder_outputs, src_lengths
                )
                logits = model.generator(output.view(-1))

                next_token = next_token_func(logits)

                predicted_sequence.append(next_token.view(1, 1))

                # Stop symbol index
                if int(next_token) == EOS_IDX:
                    break

            predicted_sequence = torch.cat(predicted_sequence).squeeze()
            predictions.append(predicted_sequence)

    return [data_iter.dataset.tgt_vocab.tensor2string(p) for p in predictions]


def evaluate(predictions, gold_data_iter):
    """
    Return
        - character error rate (the levenshtein distance normalized by the true length)
        - word error rate (rate of examples where the prediction does not exactly match the true target)
    """
    gold_len = 0
    total_distance = 0
    incorrect = 0
    for pred, (src, tgt) in zip(predictions, gold_data_iter.dataset.pairs):
        tgt = "".join(tgt)

        d_list = distance(tgt, pred)

        total_distance += d_list
        gold_len += len(tgt)
        if tgt != pred:
            incorrect += 1

    cer = total_distance / gold_len
    wer = incorrect / len(predictions)
    return cer, wer


def test(model, data_iter, max_len=50, p=None):
    predictions = generate(model, data_iter, max_len=max_len, p=p)
    cer, wer = evaluate(predictions, data_iter)
    return cer, wer


def compute_wer_at_k(model, gold_data_iter, max_len=50, p=None, k=1, ex_to_print=10):
    multipreds = []
    true_targets = []
    for i in range(k):
        predictions = generate(model, gold_data_iter, max_len=max_len, p=p)
        multipreds.append(predictions)
    pred_sets = [set(p) for p in zip(*multipreds)]

    incorrect = 0
    for pred_set, (src, tgt) in zip(pred_sets, gold_data_iter.dataset.pairs):
        tgt = "".join(tgt)
        true_targets.append(tgt)

        if tgt not in pred_set:
            incorrect += 1

    wer_at_k = incorrect / len(predictions)
    examples = [(t, p) for t, p in zip(true_targets, pred_sets) if len(p) > 1]
    if ex_to_print > 0:
        print(f"Printing first {ex_to_print} examples with multiple predictions:")
    for ex in examples[: ex_to_print]:
        print(ex)
    return wer_at_k


def greedy_next_token(logits):
    """
    Performs greedy decoding.
    logits: 1d tensor of unnormalized scores for each class. Shape: (vocab_size,)

    Returns:
        next_token: index of the next predicted token. Shape: (1,)
    """
    return logits.argmax(-1, keepdim=True)


def nucleus_sampling(logits, p=0.8):
    """
    Realiza amostragem com top-p (nucleus sampling).
    logits: 1D tensor de scores não normalizados para cada classe. Shape: (vocab_size,)
    p: Probabilidade cumulativa limite para amostragem.
    """
    # Converter logits para probabilidades
    probs = torch.softmax(logits, dim=-1)

    # Ordenar tokens por probabilidade (em ordem decrescente)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)

    # Calcular soma cumulativa e encontrar o índice de corte
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    cutoff_index = torch.searchsorted(cumulative_probs, p).item()

    # Selecionar apenas os tokens válidos
    valid_probs = sorted_probs[:cutoff_index + 1]
    valid_indices = sorted_indices[:cutoff_index + 1]

    # Normalizar probabilidades válidas e amostrar
    valid_probs /= valid_probs.sum(dim=-1, keepdim=True)
    sampled_index = torch.multinomial(valid_probs, 1).item()

    # Retornar o índice do token amostrado
    return valid_indices[sampled_index]



def main(args):

    configure_seed(args.seed)

    print("Loading data...")
    train_dataset = Seq2SeqDataset(join(args.data_dir, "train.tsv"))
    valid_dataset = Seq2SeqDataset(
        join(args.data_dir, "valid.tsv"),
        src_vocab=train_dataset.src_vocab,
        tgt_vocab=train_dataset.tgt_vocab
    )
    test_dataset = Seq2SeqDataset(
        join(args.data_dir, "test.tsv"),
        src_vocab=train_dataset.src_vocab,
        tgt_vocab=train_dataset.tgt_vocab
    )

    collate_fn = partial(collate_samples, padding_idx=PAD_IDX)

    train_iter = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_iter = DataLoader(valid_dataset, batch_size=1, shuffle=False)
    test_iter = DataLoader(test_dataset, batch_size=1, shuffle=False)

    data_iters = (train_iter, val_iter, test_iter)

    src_vocab_size = train_dataset.src_vocab.vocab_size
    tgt_vocab_size = train_dataset.tgt_vocab.vocab_size

    encoder = Encoder(
        src_vocab_size,
        args.hidden_size,
        PAD_IDX,
        args.dropout,
    )

    if args.use_attn:
        attn = BahdanauAttention(args.hidden_size)
    else:
        attn = None

    decoder = Decoder(
        args.hidden_size,
        tgt_vocab_size,
        attn,
        PAD_IDX,
        args.dropout,
    )

    model = Seq2Seq(encoder, decoder).to(device)

    if args.checkpoint_name is not None:
        checkpoint_name = args.checkpoint_name
    elif args.use_attn:
        checkpoint_name = "model-attn.pt"
    else:
        checkpoint_name = "model.pt"

    if args.mode == "train":
        if args.init_checkpoint:
            if Path(args.init_checkpoint).resolve() == Path(checkpoint_name).resolve():
                raise ValueError("Use a different output path when fine-tuning a checkpoint.")
            model.load_state_dict(torch.load(args.init_checkpoint, map_location=device, weights_only=True))
        print("Training...")
        min_val_err, val_errs = train(
            data_iters,
            model,
            args.lr,
            args.n_epochs,
            checkpoint_name,
            max_len=args.max_len,
            monitor_wer=args.monitor_wer,
            keep_initial=bool(args.init_checkpoint),
        )

        print("Best validation error rate: %.4f" % (min_val_err))
        plt.plot(np.arange(1, args.n_epochs + 1), val_errs, label="Validation Set")

        plt.xticks(np.arange(0, args.n_epochs + 1, step=2))
        plt.grid(True)
        plt.xlabel("Epochs")
        plt.ylabel("Error Rate")
        plt.legend()
        plt.savefig(
            "attn_%s_err_rate.pdf" % (str(args.use_attn),),
            bbox_inches="tight",
        )
    else:
        print("Testing...")

        model.load_state_dict(torch.load(checkpoint_name, map_location=device, weights_only=True))

        evaluation_iter = val_iter if args.eval_split == "validation" else test_iter
        if args.beam_width > 1:
            predictions = generate_beam_batch(model, evaluation_iter, args.max_len,
                                              args.beam_width, args.length_penalty)
            test_cer, test_wer = evaluate(predictions, evaluation_iter)
        elif args.topp is None:
            started = perf_counter()
            predictions = generate_greedy_batch(model, evaluation_iter, args.max_len)
            batch_seconds = perf_counter() - started
            if args.benchmark:
                started = perf_counter()
                reference = generate(model, evaluation_iter, max_len=args.max_len)
                single_seconds = perf_counter() - started
                if predictions != reference:
                    raise RuntimeError("Batched and single-example greedy predictions differ")
                print(f"Identical predictions. Batched: {batch_seconds:.3f} s. "
                      f"Single-example: {single_seconds:.3f} s. "
                      f"Speedup: {single_seconds / batch_seconds:.2f}x.")
            test_cer, test_wer = evaluate(predictions, evaluation_iter)
        else:
            test_cer, test_wer = test(model, evaluation_iter, max_len=args.max_len, p=args.topp)
        split = args.eval_split.capitalize()
        print(f"{split} CER: {test_cer:.4f}, {split} WER: {test_wer:.4f}")

        if args.topp is not None:
            test_wer_at_k = compute_wer_at_k(model, evaluation_iter, max_len=args.max_len, p=args.topp, k=args.k)
            print(f"{split} WER@{args.k}: {test_wer_at_k:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("mode", choices=["train", "test"])
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--n_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_attn", action="store_true")
    parser.add_argument("--data_dir", default="data/")
    parser.add_argument("--checkpoint_name", default=None)
    parser.add_argument("--topp", type=float, default=None)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=50)
    parser.add_argument("--benchmark", action="store_true", help="Compare greedy batch and single-example decoding")
    parser.add_argument("--eval-split", choices=["validation", "test"], default="test")
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--length-penalty", type=float, default=0.0)
    parser.add_argument("--monitor-wer", action="store_true", help="Select the training checkpoint by validation WER.")
    parser.add_argument("--init-checkpoint", help="Load an initial model for fine-tuning without overwriting it.")
    args = parser.parse_args()
    if args.beam_width < 1 or args.length_penalty < 0 or args.max_len < 1:
        parser.error("beam width and max length must be positive; length penalty must be nonnegative")
    if args.beam_width > 1 and (args.topp is not None or args.benchmark):
        parser.error("beam decoding is incompatible with nucleus sampling and the greedy benchmark")
    main(args)
