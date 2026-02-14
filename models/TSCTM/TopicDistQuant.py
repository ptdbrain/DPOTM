import torch
import torch.nn as nn
import torch.nn.functional as F


class TopicDistQuant(nn.Module):
    """
    Short Text Topic Modeling with Topic Distribution Quantization and
    Negative Sampling Decoder. EMNLP 2020.
    """

    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.1):
        super().__init__()
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        # Deterministic identity-like initialization without sampling RNG.
        init_weight = torch.zeros(
            (self._num_embeddings, self._embedding_dim), dtype=torch.float32
        )
        diag_size = min(self._num_embeddings, self._embedding_dim)
        init_weight[:diag_size, :diag_size] = torch.eye(diag_size, dtype=torch.float32)
        self._embedding = nn.Embedding.from_pretrained(init_weight, freeze=False)
        self._commitment_cost = commitment_cost

    def forward(self, inputs):
        # NOTE: keep explicit distance formula instead of torch.cdist for stability.
        distances = (
            torch.sum(inputs ** 2, dim=1, keepdim=True)
            + torch.sum(self._embedding.weight ** 2, dim=1)
            - 2 * torch.matmul(inputs, self._embedding.weight.t())
        )

        encoding_indices = torch.argmin(distances, dim=1)
        quantized = self._embedding(encoding_indices)

        e_latent_loss = F.mse_loss(
            quantized.detach(), inputs, reduction="none"
        ).sum(axis=1).mean()
        q_latent_loss = F.mse_loss(
            quantized, inputs.detach(), reduction="none"
        ).sum(axis=1).mean()
        loss = q_latent_loss + self._commitment_cost * e_latent_loss

        quantized = inputs + (quantized - inputs).detach()

        return {
            "loss": loss,
            "quantized": quantized,
            "encoding_indices": encoding_indices,
        }
