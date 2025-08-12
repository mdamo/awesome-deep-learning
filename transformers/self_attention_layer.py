## Code from training course on Transformers
# This code is part of a training course on Transformers.
# https://learn.deeplearning.ai/courses/attention-in-transformers-concepts-and-code-in-pytorch/lesson/uheue/coding-masked-self-attention-in-pytorch

import torch ## torch let's us create tensors and also provides helper functions
import torch.nn as nn ## torch.nn gives us nn.module() and nn.Linear()
import torch.nn.functional as F # This gives us the softmax()

class SelfAttention(nn.Module):

    def __init__(self, d_model=2,
                 row_dim=0,
                 col_dim=1):
        super().__init__()

        self.W_q = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.W_k = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.W_v = nn.Linear(in_features=d_model, out_features=d_model, bias=False)

        self.row_dim = row_dim
        self.col_dim = col_dim

    def forward(self, token_encodings):
        q = self.W_q(token_encodings)
        k = self.W_k(token_encodings)
        v = self.W_v(token_encodings)

        ## Softmax(QKt / sqrt(d_k)+M) * V
        ## step QKt
        kt = k.transpose(dim0=self.row_dim, dim1=self.col_dim)
        sims = torch.matmul(q, kt)

        ## Attention scores
        ## QKt / sqrt(d_k)
        scaled_sims = sims / torch.tensor(k.size(self.col_dim) ** 0.5)

        ## Softmax(QKt / sqrt(d_k) + M)
        attention_percents = F.softmax(scaled_sims, dim=self.col_dim)

        ## Softmax(QKt / sqrt(d_k)+M) * V
        attention_scores = torch.matmul(attention_percents, v)

        return attention_scores


if __name__ == '__main__':
    ## create a matrix of token encodings...
    encodings_matrix = torch.tensor([[1.16, 0.23],
                                     [0.57, 1.36],
                                     [4.41, -2.16]])

    ## set the seed for the random number generator
    torch.manual_seed(42)

    ## create a masked self-attention object
    SelfAttention = SelfAttention(d_model=2,
                                  row_dim=0,
                                  col_dim=1)

    ## calculate masked self-attention
    print(SelfAttention(encodings_matrix))
