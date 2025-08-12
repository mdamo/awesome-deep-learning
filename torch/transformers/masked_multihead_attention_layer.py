## Code from training course on Transformers
# This code is part of a training course on Transformers.
# https://learn.deeplearning.ai/courses/attention-in-transformers-concepts-and-code-in-pytorch/lesson/bn91t/coding-encoder-decoder-attention-and-multi-head-attention-in-pytorch

import torch ## torch let's us create tensors and also provides helper functions
import torch.nn as nn ## torch.nn gives us nn.module() and nn.Linear()
import torch.nn.functional as F # This gives us the softmax()
from torch import Tensor

class Attention(nn.Module):

    def __init__(self, d_model=2,
                 row_dim=0,
                 col_dim=1):
        super().__init__()

        self.W_q = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.W_k = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.W_v = nn.Linear(in_features=d_model, out_features=d_model, bias=False)

        self.row_dim = row_dim
        self.col_dim = col_dim

    def forward(self,  encodings_for_q,
                       encodings_for_k,
                       encodings_for_v,
                       fmask=False):
        q = self.W_q(encodings_for_q)
        k = self.W_k(encodings_for_k)
        v = self.W_v(encodings_for_v)

        ## Softmax(QKt / sqrt(d_k)+M) * V
        ## step QKt
        kt = k.transpose(dim0=self.row_dim, dim1=self.col_dim)
        sims = torch.matmul(q, kt)

        ## Attention scores
        ## QKt / sqrt(d_k)
        scaled_sims = sims / torch.tensor(k.size(self.col_dim) ** 0.5)

        ## Masked Attention scores
        if fmask:
            ## Here we are masking out things we don't want to pay attention to
            ##
            ## We replace values we wanted masked out
            ## with a very small negative number so that the SoftMax() function
            ## will give all masked elements an output value (or "probability") of 0.
            # QKt / sqrt(d_k) + M
            mask: Tensor = torch.tril(torch.ones(scaled_sims.shape[0], scaled_sims.shape[0]))
            mask = mask == 0
            scaled_sims = scaled_sims.masked_fill(mask=mask,
                                                  value=-1e9)  # I've also seen -1e20 and -9e15 used in masking

        ## Softmax(QKt / sqrt(d_k) + M)
        attention_percents = F.softmax(scaled_sims, dim=self.col_dim)

        ## Softmax(QKt / sqrt(d_k)+M) * V
        attention_scores = torch.matmul(attention_percents, v)

        return attention_scores


class MultiHeadAttention(nn.Module):

    def __init__(self,
                 d_model=2,
                 row_dim=0,
                 col_dim=1,
                 num_heads=1):
        super().__init__()

        ## create a bunch of attention heads
        self.heads = nn.ModuleList(
            [Attention(d_model, row_dim, col_dim)
             for _ in range(num_heads)]
        )

        self.col_dim = col_dim

    def forward(self,
                encodings_for_q,
                encodings_for_k,
                encodings_for_v,
                fmask=False):

        ## run the data through all of the attention heads
        return torch.cat([head(encodings_for_q,
                               encodings_for_k,
                               encodings_for_v,
                               fmask=fmask)
                          for head in self.heads], dim=self.col_dim)


if __name__ == '__main__':
    ## Calculate Encoder-Decoder Attention
    encodings_for_q = torch.tensor([[1.16, 0.23],
                                    [0.57, 1.36],
                                    [4.41, -2.16]])

    encodings_for_k = torch.tensor([[1.16, 0.23],
                                    [0.57, 1.36],
                                    [4.41, -2.16]])

    encodings_for_v = torch.tensor([[1.16, 0.23],
                                    [0.57, 1.36],
                                    [4.41, -2.16]])

    ## set the seed for the random number generator
    torch.manual_seed(42)

    ## create an attention object
    multiHeadAttention = MultiHeadAttention(d_model=2,
                                            row_dim=0,
                                            col_dim=1,
                                            num_heads=2)

    ## calculate encoder-decoder attention
    r = multiHeadAttention(encodings_for_q, encodings_for_k, encodings_for_v, fmask=True)

    print(r)

