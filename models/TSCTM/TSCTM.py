import torch
import torch.nn as nn
import torch.nn.functional as F

from .TopicDistQuant import TopicDistQuant
from .TSC import TSC


class TSCTM(nn.Module):
    """
    Mitigating Data Sparsity for Short Text Topic Modeling by
    Topic-Semantic Contrastive Learning. EMNLP 2022.
    """

    def __init__(
        self,
        vocab_size,
        num_topics=50,
        en_units=200,
        temperature=0.5,
        weight_contrast=1.0,
        commitment_cost=0.1,
    ):
        super().__init__()

        self.fc11 = nn.Linear(vocab_size, en_units)
        self.fc12 = nn.Linear(en_units, en_units)
        self.fc21 = nn.Linear(en_units, num_topics)

        self.mean_bn = nn.BatchNorm1d(num_topics)
        self.mean_bn.weight.requires_grad = False
        self.decoder_bn = nn.BatchNorm1d(vocab_size)
        self.decoder_bn.weight.requires_grad = False

        self.fcd1 = nn.Linear(num_topics, vocab_size, bias=False)

        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.topic_dist_quant = TopicDistQuant(
            num_topics, num_topics, commitment_cost=commitment_cost
        )
        self.contrast_loss = TSC(temperature=temperature, weight_contrast=weight_contrast)

    def get_beta(self):
        return self.fcd1.weight.T

    def encode(self, inputs):
        hidden = F.softplus(self.fc11(inputs))
        hidden = F.softplus(self.fc12(hidden))
        return self.mean_bn(self.fc21(hidden))

    def decode(self, theta):
        return F.softmax(self.decoder_bn(self.fcd1(theta)), dim=1)

    def get_theta(self, inputs):
        theta_logits = self.encode(inputs)
        return F.softmax(theta_logits, dim=1)

    def forward(self, inputs):
        bow = inputs["data"] if isinstance(inputs, dict) else inputs

        theta_logits = self.encode(bow)
        softmax_theta = F.softmax(theta_logits, dim=1)

        quant_rst = self.topic_dist_quant(softmax_theta)
        recon = self.decode(quant_rst["quantized"])

        recon_loss = self.loss_function(recon, bow)
        quant_loss = quant_rst["loss"]

        features = F.normalize(theta_logits, dim=1).unsqueeze(1)
        contrastive_loss = self.contrast_loss(
            features, quant_idx=quant_rst["encoding_indices"]
        )

        loss = recon_loss + quant_loss + contrastive_loss
        return {
            "loss": loss,
            "loss_recon": recon_loss,
            "loss_quant": quant_loss,
            "contrastive_loss": contrastive_loss,
        }

    def loss_function(self, recon_x, x):
        loss = -(x * (recon_x + 1e-10).log()).sum(axis=1)
        return loss.mean()

