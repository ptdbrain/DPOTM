import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .ECR import ECR
from models.TSCTM.TopicDistQuant import TopicDistQuant
from models.TSCTM.TSC import TSC


class ECRTM(nn.Module):
    '''
        Effective Neural Topic Modeling with Embedding Clustering Regularization. ICML 2023

        Xiaobao Wu, Xinshuai Dong, Thong Thanh Nguyen, Anh Tuan Luu.
    '''
    def __init__(self, vocab_size, num_topics=50, en_units=200, dropout=0., 
                 pretrained_WE=None, train_WE=False, embed_size=200, beta_temp=0.2, 
                 weight_loss_ECR=100.0, sinkhorn_alpha=20.0, sinkhorn_max_iter=1000,
                 theta_contrast_temperature=0.5, theta_contrast_weight=1.0,
                 theta_quant_commitment=0.1,
                 theta_contrast_top_k=2,
                 theta_contrast_min_shared=1):
        super().__init__()

        self.num_topics = num_topics
        self.beta_temp = beta_temp

        self.a = 1 * np.ones((1, num_topics)).astype(np.float32)
        self.mu2 = nn.Parameter(torch.as_tensor((np.log(self.a).T - np.mean(np.log(self.a), 1)).T))
        self.var2 = nn.Parameter(torch.as_tensor((((1.0 / self.a) * (1 - (2.0 / num_topics))).T + (1.0 / (num_topics * num_topics)) * np.sum(1.0 / self.a, 1)).T))

        self.mu2.requires_grad = False
        self.var2.requires_grad = False

        self.fc11 = nn.Linear(vocab_size, en_units)
        self.fc12 = nn.Linear(en_units, en_units)
        self.fc21 = nn.Linear(en_units, num_topics)
        self.fc22 = nn.Linear(en_units, num_topics)
        self.fc1_dropout = nn.Dropout(dropout)
        self.theta_dropout = nn.Dropout(dropout)

        self.mean_bn = nn.BatchNorm1d(num_topics)
        self.mean_bn.weight.requires_grad = False
        self.logvar_bn = nn.BatchNorm1d(num_topics)
        self.logvar_bn.weight.requires_grad = False
        self.decoder_bn = nn.BatchNorm1d(vocab_size, affine=True)
        self.decoder_bn.weight.requires_grad = False

        if pretrained_WE is not None:
            self.word_embeddings = torch.from_numpy(pretrained_WE).float()
        else:
            self.word_embeddings = nn.init.trunc_normal_(torch.empty(vocab_size, embed_size))
        self.word_embeddings = nn.Parameter(F.normalize(self.word_embeddings))
        if not train_WE:
            self.word_embeddings.requires_grad = False

        self.topic_embeddings = torch.empty((num_topics, self.word_embeddings.shape[1]))
        nn.init.trunc_normal_(self.topic_embeddings, std=0.1)
        self.topic_embeddings = nn.Parameter(F.normalize(self.topic_embeddings))

        self.ECR = ECR(weight_loss_ECR, sinkhorn_alpha, sinkhorn_max_iter)
        self.theta_contrast_weight = float(theta_contrast_weight)
        self.theta_contrast_active = False
        self.theta_contrast_top_k = int(theta_contrast_top_k)
        self.theta_contrast_min_shared = int(theta_contrast_min_shared)
        self.theta_contrast_doc_topics = None
        self.theta_quant = TopicDistQuant(
            num_topics, num_topics, commitment_cost=theta_quant_commitment
        )
        self.theta_contrast = TSC(
            temperature=theta_contrast_temperature,
            weight_contrast=self.theta_contrast_weight,
        )

    def get_beta(self):
        dist = self.pairwise_euclidean_distance(self.topic_embeddings, self.word_embeddings)
        beta = F.softmax(-dist / self.beta_temp, dim=0)
        return beta

    def get_beta_logits(self):
        dist = self.pairwise_euclidean_distance(self.topic_embeddings, self.word_embeddings)
        logits = -dist / self.beta_temp
        return logits

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + (eps * std)
        else:
            return mu

    def encode(self, input):
        e1 = F.softplus(self.fc11(input))
        e1 = F.softplus(self.fc12(e1))
        e1 = self.fc1_dropout(e1)
        mu = self.mean_bn(self.fc21(e1))
        logvar = self.logvar_bn(self.fc22(e1))
        z = self.reparameterize(mu, logvar)
        theta = F.softmax(z, dim=1)

        loss_KL = self.compute_loss_KL(mu, logvar)

        return theta, loss_KL

    def get_theta(self, input):
        theta, loss_KL = self.encode(input)
        if self.training:
            return theta, loss_KL
        else:
            return theta

    def compute_loss_KL(self, mu, logvar):
        var = logvar.exp()
        var_division = var / self.var2
        diff = mu - self.mu2
        diff_term = diff * diff / self.var2
        logvar_division = self.var2.log() - logvar
        # KLD: N*K
        KLD = 0.5 * ((var_division + diff_term + logvar_division).sum(axis=1) - self.num_topics)
        KLD = KLD.mean()
        return KLD

    def get_loss_ECR(self):
        cost = self.pairwise_euclidean_distance(self.topic_embeddings, self.word_embeddings)
        loss_ECR = self.ECR(cost)
        return loss_ECR

    def pairwise_euclidean_distance(self, x, y):
        cost = torch.sum(x ** 2, axis=1, keepdim=True) + torch.sum(y ** 2, dim=1) - 2 * torch.matmul(x, y.t())
        return cost

    def set_theta_contrast_active(self, active=True):
        self.theta_contrast_active = bool(active)

    def set_theta_contrast_doc_topics(self, doc_top_topics):
        if doc_top_topics is None:
            self.theta_contrast_doc_topics = None
            return
        normalized = []
        for topics in doc_top_topics:
            topic_ids = [int(t) for t in topics[: self.theta_contrast_top_k]]
            normalized.append(set(topic_ids))
        self.theta_contrast_doc_topics = normalized

    def _build_positive_mask_from_doc_id(self, doc_id, device):
        if self.theta_contrast_doc_topics is None:
            return None
        if doc_id is None:
            return None
        doc_id = torch.as_tensor(doc_id, device=device, dtype=torch.long).view(-1)
        batch_size = int(doc_id.shape[0])
        pos_mask = torch.zeros((batch_size, batch_size), device=device, dtype=torch.float32)

        for i in range(batch_size):
            topics_i = self.theta_contrast_doc_topics[int(doc_id[i].item())]
            for j in range(batch_size):
                if i == j:
                    pos_mask[i, j] = 1.0
                    continue
                topics_j = self.theta_contrast_doc_topics[int(doc_id[j].item())]
                if len(topics_i & topics_j) >= self.theta_contrast_min_shared:
                    pos_mask[i, j] = 1.0

        return pos_mask

    def forward(self, input):
        bow = input["data"]
        theta, loss_KL = self.encode(input['data'])
        beta = self.get_beta()

        recon = F.softmax(self.decoder_bn(torch.matmul(theta, beta)), dim=-1)
        recon_loss = -(bow * recon.log()).sum(axis=1).mean()

        loss_TM = recon_loss + loss_KL

        loss_ECR = self.get_loss_ECR()
        loss = loss_TM + loss_ECR

        if self.theta_contrast_active and self.theta_contrast_weight > 0:
            quant_rst = self.theta_quant(theta)
            theta_features = F.normalize(theta, dim=1).unsqueeze(1)
            positive_mask = self._build_positive_mask_from_doc_id(
                input.get("doc_id") if isinstance(input, dict) else None,
                device=theta.device,
            )
            loss_theta_contrast = self.theta_contrast(
                theta_features,
                quant_idx=quant_rst["encoding_indices"],
                positive_mask=positive_mask,
            )
            loss_theta_quant = quant_rst["loss"]
            loss = loss + loss_theta_quant + loss_theta_contrast

        rst_dict = {
            'loss': loss,
            'loss_TM': loss_TM,
            'loss_ECR': loss_ECR
        }

        if self.theta_contrast_active and self.theta_contrast_weight > 0:
            rst_dict["loss_theta_quant"] = loss_theta_quant
            rst_dict["loss_theta_contrast"] = loss_theta_contrast

        return rst_dict
