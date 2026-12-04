import torch 
import torch.nn as nn


class InputEmbeddings(nn.Module):
    def __init__(self, config):
        
        super().__init__()
        
        self.max_seq_len = config.max_seq_len
        self.dropout = nn.Dropout(config.dropout)
        self.token_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embeddings = nn.Embedding(
            config.max_seq_len,
            config.d_model)
        
        self.config = config
        
    def forward(self, input_ids, position_offset: int=0):
    
        _, seq_len = input_ids.shape
        if position_offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {position_offset + seq_len} exceeds "
                f"max_seq_len={self.max_seq_len}"
            )
        positions = torch.arange(
            position_offset, position_offset + seq_len, device=input_ids.device
        )

        toekns = self.token_embeddings(input_ids)
        pos = self.position_embeddings(positions)

        return self.dropout(toekns + pos) # (B, seq_length, d_model)


# Keep the singular public name used by the model and package API.
InputEmbedding = InputEmbeddings
