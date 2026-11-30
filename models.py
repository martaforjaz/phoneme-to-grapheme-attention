import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence as pack
from torch.nn.utils.rnn import pad_packed_sequence as unpack


def reshape_state(state):
    h_state = state[0]
    c_state = state[1]
    new_h_state = torch.cat([h_state[:-1], h_state[1:]], dim=2)
    new_c_state = torch.cat([c_state[:-1], c_state[1:]], dim=2)
    return (new_h_state, new_c_state)


class BahdanauAttention(nn.Module):
    """
    Bahdanau attention mechanism:
    score(h_i, s_j) = v^T * tanh(W_h h_i + W_s s_j)
    """

    def __init__(self, hidden_size):
        super(BahdanauAttention, self).__init__()
        self.W_h = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_s = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, query, encoder_outputs, src_lengths):
        # query: (batch_size, 1, hidden_size)
        # encoder_outputs: (batch_size, max_src_len, hidden_size)

        # Pontuação: v^T * tanh(W_h * encoder_outputs + W_s * query)
        scores = self.v(torch.tanh(self.W_h(encoder_outputs) + self.W_s(query)))

        # Máscara para ignorar posições de padding
        mask = self.sequence_mask(src_lengths)
        scores = scores.squeeze(-1).masked_fill(~mask, -float('inf'))

        # Softmax nas pontuações
        attn_weights = torch.softmax(scores, dim=1).unsqueeze(1)

        # Calcular vetor de atenção
        context = torch.bmm(attn_weights, encoder_outputs)  # (batch_size, 1, hidden_size)

        return context

    def sequence_mask(self, lengths):
        """
        Creates a boolean mask from sequence lengths.
        True for valid positions, False for padding.
        """
        batch_size = lengths.numel()
        max_len = lengths.max()
        return (torch.arange(max_len, device=lengths.device)
                .unsqueeze(0)
                .repeat(batch_size, 1)
                .lt(lengths.unsqueeze(1)))


class Encoder(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        hidden_size,
        padding_idx,
        dropout,
    ):
        super(Encoder, self).__init__()
        self.hidden_size = hidden_size // 2
        self.dropout = dropout

        self.embedding = nn.Embedding(
            src_vocab_size,
            hidden_size,
            padding_idx=padding_idx,
        )
        self.lstm = nn.LSTM(
            hidden_size,
            self.hidden_size,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(self.dropout)

    def forward(self, src, lengths):
        # src: (batch_size, max_src_len)
        # lengths: (batch_size)
        embedded = self.embedding(src)  # (batch_size, max_src_len, hidden_size)
        embedded = self.dropout(embedded)

        # Empacotar sequências para lidar com padding
        packed_embedded = pack(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)

        # Passar pelo LSTM
        packed_output, (hidden, cell) = self.lstm(packed_embedded)

        # Desempacotar as saídas
        output, _ = unpack(packed_output, batch_first=True)

        return output, (hidden, cell)

        #############################################
        # END OF YOUR CODE
        #############################################
        # enc_output: (batch_size, max_src_len, hidden_size)
        # final_hidden: tuple with 2 tensors
        # each tensor is (num_layers * num_directions, batch_size, hidden_size)
        #raise NotImplementedError("Add your implementation.")


class Decoder(nn.Module):
    def __init__(
        self,
        hidden_size,
        tgt_vocab_size,
        attn,
        padding_idx,
        dropout,
    ):
        super(Decoder, self).__init__()
        self.hidden_size = hidden_size
        self.tgt_vocab_size = tgt_vocab_size
        self.dropout = dropout

        self.embedding = nn.Embedding(
            self.tgt_vocab_size, self.hidden_size, padding_idx=padding_idx
        )

        self.dropout = nn.Dropout(self.dropout)
        self.lstm = nn.LSTM(
            self.hidden_size,
            self.hidden_size,
            batch_first=True,
        )

        self.attn = attn

    def forward(self, tgt, dec_state, encoder_outputs, src_lengths):
        # Ajustar estado oculto se for bidirecional
        if dec_state[0].shape[0] == 2:
            dec_state = reshape_state(dec_state)

        # Embedding dos tokens de destino
        embedded = self.embedding(tgt)  # (batch_size, max_tgt_len, hidden_size)
        embedded = self.dropout(embedded)

        outputs = []
        for t in range(tgt.size(1)):
            token_emb = embedded[:, t, :].unsqueeze(1)  # (batch_size, 1, hidden_size)
            output, dec_state = self.lstm(token_emb, dec_state)

            # Incorporar atenção, se aplicável
            if self.attn is not None:
                context = self.attn(output, encoder_outputs, src_lengths)
                output = output + context

            outputs.append(output)

        outputs = torch.cat(outputs, dim=1)  # (batch_size, max_tgt_len, hidden_size)
        return outputs, dec_state

        

        #############################################
        # END OF YOUR CODE
        #############################################
        # outputs: (batch_size, max_tgt_len, hidden_size)
        # dec_state: tuple with 2 tensors
        # each tensor is (num_layers, batch_size, hidden_size)
        #raise NotImplementedError("Add your implementation.")


class Seq2Seq(nn.Module):
    def __init__(
        self,
        encoder,
        decoder,
    ):
        super(Seq2Seq, self).__init__()

        self.encoder = encoder
        self.decoder = decoder

        self.generator = nn.Linear(decoder.hidden_size, decoder.tgt_vocab_size)

        self.generator.weight = self.decoder.embedding.weight

    def forward(
        self,
        src,
        src_lengths,
        tgt,
        dec_hidden=None,
    ):

        encoder_outputs, final_enc_state = self.encoder(src, src_lengths)

        if dec_hidden is None:
            dec_hidden = final_enc_state

        output, dec_hidden = self.decoder(
            tgt, dec_hidden, encoder_outputs, src_lengths
        )

        return self.generator(output), dec_hidden
