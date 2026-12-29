
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalMultiHeadAttention(nn.Module):

    def __init__(self, embed_size, num_heads):

        super().__init__()

        assert embed_size % num_heads == 0

        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        self.query = nn.Linear(embed_size, embed_size)
        self.key = nn.Linear(embed_size, embed_size)
        self.value = nn.Linear(embed_size, embed_size)

        self.output = nn.Linear(embed_size, embed_size)

    def manual_attention(self, x):

        batch_size, seq_length, embed_size = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        ).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        mask = torch.tril(
            torch.ones(seq_length, seq_length, device=x.device)
        ).bool()

        scores = scores.masked_fill(~mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)

        context = weights @ V

        return context

    def forward(self, x):

        batch_size, seq_length, embed_size = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        )
        K = K.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        )
        V = V.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        )

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        mask = torch.tril(
            torch.ones(seq_length, seq_length, device=x.device)
        ).bool()

        scores = scores.masked_fill(~mask, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)

        context = attention_weights @ V

        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size, seq_length, embed_size
        )

        output = self.output(context)

        return output
