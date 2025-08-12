
# Architecture from https://dugas.ch/artificial_curiosity/GPT_architecture.html

from masked_multihead_attention_layer import MultiHeadAttention


import torch ## torch let's us create tensors and also provides helper functions
import torch.nn as nn ## torch.nn gives us nn.module() and nn.Linear()
import torch.nn.functional as F # This gives us the softmax()
from torch import Tensor


class ChatGPT3(nn.Module):

    def __init__(self):
        super().__init__()

        self.multihead_attention = MultiHeadAttention(d_model=2,
                                                      row_dim=0,
                                                      col_dim=1,
                                                      num_heads=1)

        self.linear = nn.Linear(in_features=2, out_features=3)

    def forward(self, embeddings: Tensor, fmask=True) -> Tensor:
        """
        Forward pass of the ChatGPT3 model.
        :param input_ids:
        :return:
        """

        # Apply multi-head attention
        attention_output = self.multihead_attention(embeddings, embeddings, embeddings, fmask=fmask)

        # Pass through linear layer
        logits = self.linear(attention_output)

        return logits

if __name__ == '__main__':
    ## create a matrix of token encodings...
    ## Num of words x Embedding size
    encodings = torch.tensor([[1.16, 0.23],
                              [0.57, 1.36],
                              [4.41, -2.16]])

    ## set the seed for the random number generator
    torch.manual_seed(42)

    ## create a ChatGPT3 object
    chatgpt3 = ChatGPT3()

    ## calculate output
    print(chatgpt3(encodings,fmask=True))






