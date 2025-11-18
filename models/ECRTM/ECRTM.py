import random
import json
import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .ECR import ECR
from utils.config import Config 
from utils import static_utils
from utils.llm import LLM
from transformers import BertModel,BertConfig
 

# Tổng quan :
# File này định nghĩa lớp ECRTM — một mô hình topic model kết hợp:
# - Autoencoding variational-style encoder (mu/logvar) → theta (document-topic)
# - Topic / word embeddings → tạo beta (topic-word distribution) bằng softmax trên khoảng cách âm
# - ECR (Embedding Clustering Regularization) dựa trên Optimal Transport (Sinkhorn)
# - Cơ chế fine-tune (is_finetuning) sử dụng các dataset preference (topic-word và doc-topic)
#   để tính DPO-like losses (pairwise logsigmoid hay Plackett-Luce) và các regularizers so với beta_ref / theta_ref
#
# Shape chú thích chung:
# - K: num_topics
# - V: vocab_size
# - N: batch size
# - theta: (N, K)
# - beta: (K, V)
# - word_embeddings: (V, D)
# - topic_embeddings: (K, D)


class ECRTM(nn.Module):
    """
    Effective Neural Topic Modeling with Embedding Clustering Regularization. ICML 2023

    Xiaobao Wu, Xinshuai Dong, Thong Thanh Nguyen, Anh Tuan Luu.
    """

    def __init__(
        self,
        args,
        vocab,
        vocab_size,
        num_topics=50,
        en_units=200,
        dropout=0.0,
        pretrained_WE=None,
        embed_size=200,
        beta_temp=0.2,
        weight_loss_ECR=100.0,
        sinkhorn_alpha=20.0,
        sinkhorn_max_iter=1000,
        current_run_dir=None,
    ):
        super().__init__()
        self.args = args
        self.is_finetuning = False
        self.finetune_beta = args.finetune_beta
        self.finetune_theta = args.finetune_theta
        self.device = Config.DEVICE
        self.vocab = vocab
        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.num_top_words = args.num_top_words
        self.beta_temp = beta_temp
        self.current_run_dir = current_run_dir

        self.beta_ref_path = None
        self.beta_ref = None
        self.preference_dataset_path = None
        self.topic_word_preference_dataset = None

        self.theta_ref_path = None
        self.theta_ref = None
        self.doc_topic_preference_dataset_path = None
        self.doc_topic_preference_dataset = None

        self.weight_topic_word_dpo = args.weight_topic_word_dpo
        self.weight_topic_word_reg = args.weight_topic_word_reg
        self.weight_doc_topic_dpo = args.weight_doc_topic_dpo
        self.weight_doc_topic_reg = args.weight_doc_topic_reg

        # Methods to calculate DPO loss
        self.loss_topic_word_dpo_calculation_method = (
            args.loss_topic_word_dpo_calculation_method
        )
        self.use_jaccard = args.use_jaccard
        self.loss_dpo_topic_word_type = args.loss_dpo_topic_word_type
        self.loss_dpo_doc_topic_type = args.loss_dpo_doc_topic_type
        self.count_drift_topics = 0

        # for Jaccard Overlap method
        self.beta_prev = None

        self.a = 1 * np.ones((1, num_topics)).astype(np.float32)
        self.mu2 = nn.Parameter(
            torch.as_tensor((np.log(self.a).T - np.mean(np.log(self.a), 1)).T)
        )
        self.var2 = nn.Parameter(
            torch.as_tensor(
                (
                    ((1.0 / self.a) * (1 - (2.0 / num_topics))).T
                    + (1.0 / (num_topics * num_topics)) * np.sum(1.0 / self.a, 1)
                ).T
            )
        )

        self.mu2.requires_grad = False
        self.var2.requires_grad = False

        if args.use_bert_encoder:
            self.encoder=PrefixBERTEncoder(vocab_size=vocab_size,
                                           num_topics=num_topics,
                                           bert_model_name=args.bert_model_name,
                                           prefix_length=args.prefix_length,
                                           freeze_bert=args.freeze_bert,
                                           dropout=dropout)
            
        else:
            self.fc11 = nn.Linear(vocab_size, en_units)
            self.fc12 = nn.Linear(en_units, en_units)
            self.fc21 = nn.Linear(en_units, num_topics)
            self.fc22 = nn.Linear(en_units, num_topics)
            self.fc1_dropout = nn.Dropout(dropout)

            self.mean_bn = nn.BatchNorm1d(num_topics)
            self.mean_bn.weight.requires_grad = False
            self.logvar_bn = nn.BatchNorm1d(num_topics)
            self.logvar_bn.weight.requires_grad = False
        
        self.theta_dropout = nn.Dropout(dropout)
        self.decoder_bn = nn.BatchNorm1d(vocab_size, affine=True)
        self.decoder_bn.weight.requires_grad = False
        
        if pretrained_WE is not None:
            self.word_embeddings = torch.from_numpy(pretrained_WE).float()
        else:
            self.word_embeddings = nn.init.trunc_normal_(
                torch.empty(vocab_size, embed_size)
            )
        self.word_embeddings = nn.Parameter(F.normalize(self.word_embeddings))

        self.topic_embeddings = torch.empty((num_topics, self.word_embeddings.shape[1]))
        nn.init.trunc_normal_(self.topic_embeddings, std=0.1)
        self.topic_embeddings = nn.Parameter(F.normalize(self.topic_embeddings))

        self.weight_loss_ECR = weight_loss_ECR
        self.sinkhorn_alpha = sinkhorn_alpha
        self.sinkhorn_max_iter = sinkhorn_max_iter
        self.ECR = ECR(weight_loss_ECR, sinkhorn_alpha, sinkhorn_max_iter)

    def get_beta(self):
        dist = self.pairwise_euclidean_distance(
            self.topic_embeddings, self.word_embeddings
        )
        beta = F.softmax(-dist / self.beta_temp, dim=0)
        return beta

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + (eps * std)
        else:
            return mu

    def encode(self, input):
        if self.args.use_bert_encoder:
            mu,logvar=self.encoder(input_ids=input['input_ids'],
                                   attention_mask=input['attention_mask'])
        else:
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
            return self.theta_dropout(theta)
        else:
            return theta

    def compute_loss_KL(self, mu, logvar):
        var = logvar.exp()
        var_division = var / self.var2
        diff = mu - self.mu2
        diff_term = diff * diff / self.var2
        logvar_division = self.var2.log() - logvar
        # KLD: N*K
        KLD = 0.5 * (
            (var_division + diff_term + logvar_division).sum(axis=1) - self.num_topics
        )
        KLD = KLD.mean()
        return KLD

    def get_loss_ECR(self):
        cost = self.pairwise_euclidean_distance(
            self.topic_embeddings, self.word_embeddings
        )
        loss_ECR = self.ECR(cost)
        return loss_ECR

    def load_topic_word_preference_dataset(self):
        self.preference_dataset_path = os.path.join(
            self.current_run_dir, "topic_word_preference_dataset.jsonl" # gọi data mối quan hệ giữa từ và chủ đề
        )
        self.topic_word_preference_dataset = []  # tạo list rỗng để chứa dữ liệu đọc từ cái trên
        with open(self.preference_dataset_path, "r") as f:
            for line in f:
                self.topic_word_preference_dataset.append(line) # thêm từng dòng của data vào cái list trên 

        print("Loaded topic-word preference dataset")

    def load_doc_topic_preference_dataset(self): 
        self.doc_topic_preference_dataset_path = os.path.join(
            "data", "preference_dataset", "doc_topic_preference_dataset.jsonl"   # hàm này tương tự như trên nhưng mà là quan hệ giữa doc và chủ đề
        )
        self.doc_topic_preference_dataset = []
        with open(self.doc_topic_preference_dataset_path, "r") as f:
            for line in f:
                self.doc_topic_preference_dataset.append(line)

        print("Loaded doc-topic preference dataset")

    def load_preference_beta(self):
        # Load reference beta and froze it
        self.beta_ref_path = os.path.join(self.current_run_dir, "beta.npy")  # lấy ma trận beta(xác suất giữa từ và chủ đề) và đóng băng 
        self.beta_ref = (
            torch.from_numpy(np.load(self.beta_ref_path)).float().to(self.device)
        )
        self.beta_ref.requires_grad = False

    def load_preference_theta(self):
        # Load reference theta and froze it
        self.theta_ref_path = os.path.join(self.current_run_dir, "train_theta.npy") # tương tự như trên nhưng mà là giữa doc và chủ đề
        self.theta_ref = (
            torch.from_numpy(np.load(self.theta_ref_path)).float().to(self.device)
        )
        self.theta_ref.requires_grad = False






    def get_loss_topic_word_dpo(self, beta, epoch, batch):
        if self.beta_ref is None:
            self.load_preference_beta()  # β_ref là phân phối từ-chủ đề gốc (topic-word distribution) từ mô hình pretrained hoặc checkpoint trước đó
                                        #được sử dụng để:
                                            # So sánh với β hiện tại.
                                            # Làm “chuẩn” cho preference loss.
                                            # Đảm bảo huấn luyện DPO/ECR không đi lệch khỏi mô hình gốc

        # Create new preference dataset manually for robustness
        if epoch % 100 == 1 and batch == 0:
            self.load_topic_word_preference_dataset()   # mỗi 100 epoch thì tải lại dữ liệu preference 
            """self.weight_loss_ECR -= 150      khi huấn luyện lâu thì có thể giảm dần trọng số  này để mô hình tự do hơn với chủ đề mới
            self.ECR = ECR(self.weight_loss_ECR, self.sinkhorn_alpha, self.sinkhorn_max_iter)""" # phần này giúp mô hình ổn định, linh hoạt

        if self.loss_dpo_topic_word_type == "bradley_terry":    # chọn hàm mất mát kiểu bradley_terry cho DPO

            if self.use_jaccard == True:
                """
                Đây là điều kiện kiểm tra xem mô hình có bật chế độ giám sát độ thay đổi (drift detection) hay không.

                use_jaccard là một cờ (flag) trong mô hình, quy định rằng:

                    Nếu True, mô hình sẽ so sánh các top words của chủ đề hiện tại với chủ đề trước đó bằng Jaccard similarity.

                    Nếu False, bỏ qua bước kiểm tra này để tiết kiệm thời gian

                This loop check if at least one word in top-words has just drift, then create a new preference dataset.
                """

                # Detach to prevent gradient tracking
                beta_curr = beta.detach().cpu().numpy() 
                # beta : ma trận phân phối tỉ lệ từ và chủ đề
                # detach : Tách tensor này khỏi đồ thị tính gradient — vì ta không muốn tính gradient cho bước đánh giá drift (nó chỉ để kiểm tra, không để train)
                #beta_curr là bản snapshot của phân phối từ–chủ đề hiện tại, không chứa thông tin gradient, chỉ là dữ liệu tĩnh.
               
                # mô tả cơ bản, sau một vài epoch, tập top word bị thay đổi đi, bắt đầu lệch ra khỏi chủ đề (tức jaccard thấp) nên mô hình phát hiện drift -> tạo lại preference dataset để mô hình học lại các topic-word mới       
                if self.beta_prev is not None:  # kiểm tra xem đã lưu beta cur chưa, nếu chưa thì nhảy xuống else để lưu bêt_cur = betaprev 
                    """
                    If self.beta_prev is not None then check if half of the topics have drift (at least one top-word changed).
                    If it is, then we will create a new preference dataset.
                    """
                    # TODO
                    # Take current top word indices for k topics
                    _, top_word_indices_list_curr = static_utils.print_topic_words(  # lấy ra danh sách chỉ số top word
                        beta_curr, self.vocab, self.num_top_words, False
                    )
                    _, top_word_indices_list_prev = static_utils.print_topic_words( # cái này thì là trong list prev
                        self.beta_prev, self.vocab, self.num_top_words, False
                    )

                    # Check drifted topics
                    drift_topics = [] # tạo mảng lưu các topic thay đổi
                    for k in range(self.num_topics):
                        set_top_word_indices_curr = set(top_word_indices_list_curr[k]) # chuyển thành set để tính toán giao/hợp
                        set_top_word_indices_prev = set(top_word_indices_list_prev[k])

                        # Calculate Jaccard Overlap
                        intersection = len(
                            set_top_word_indices_curr.intersection(set_top_word_indices_prev)  # phép giao 
                            )
                        union = len(
                            set_top_word_indices_curr.union(set_top_word_indices_prev) # phép hợp
                        )

                        jaccard_ratio = intersection / union   # |A ∩ B| / |A ∪ B|.

                        # If Jaccard ratio is not 1.0, this topic has drifted
                        if jaccard_ratio < 1.0: # tức là có ít nhất 1 từ đã thay đổi, thêm topic đó vào danh sách 
                            drift_topics.append(k)

                    # If there are more than 5/50 topics have drifted, we create a new preference dataset
                    if len(drift_topics) >= 5:  
                        self.count_drift_topics += 1    # nếu  số topic thay đổi quá 5
                        if self.count_drift_topics >= 5:  # và việc này xảy ra hơn 5 lần
                            self.count_drift_topics = 0  # khởi tạo lại  bộ đếm
                            llm = LLM(               # khởi tạo lại  bộ đếm
                                dir_path=self.current_run_dir,
                                num_top_words=self.num_top_words,  
                            )
                            llm.generate_topic_word_preference_dataset() 
                            self.load_topic_word_preference_dataset()# sau đó load lại dataset

                else:
                    self.beta_prev = beta_curr

            # Indices for preference dataset
            k_indices, w_plus_indices, w_minus_indices = [], [], []
            # k là chỉ số 1 topic
            # w_plus-indices là danh sách từ tốt 
            # w_minus danh sách từ xấu
            # Những list này sau đó sẽ chuyển thành tensor và dùng để tính loss

            if self.loss_topic_word_dpo_calculation_method == "multiply":  #Phương pháp tính DPO  Multiply nghĩa là nhân chéo w+ và w-

                for line in self.topic_word_preference_dataset:#List các string, mỗi string là một line từ file jsonl (loaded trước đó qua load_topic_word_preference_dataset). Mỗi line đại diện cho một chủ đề k
                    data = json.loads(line)
                    k = data["k"]

                    for w_plus_idx in data["w_plus_indices"]:#
                        for w_minus_idx in data["w_minus_indices"]:  # tạo các cặp w+- để so sánh, 
                            k_indices.append(k)
                            w_plus_indices.append(w_plus_idx)
                            w_minus_indices.append(w_minus_idx)

            elif self.loss_topic_word_dpo_calculation_method == "hard_negative":
                """
                We should use this block since in topic model, there are some cases where some stop words can pass the
                data preprocessing phase, and they get very high beta score -> hard negative words.
                """
                for line in self.topic_word_preference_dataset:
                    data = json.loads(line)
                    k = data["k"]

                    # Find the index of the hardest negative word (the bad word which has highest beta score)
                    hardest_w_minus_idx = -1  #tìm ra từ sai nhưng mà lại được chấm cao 
                    max_score = -float("inf")

                    # Detach beta score to prevent gradient tracking
                    beta_k_detached = beta[k].detach()

                    # tìm w_minus_idx có score lớn nhất (tức negative có score cao nhất)
                    for w_minus_idx in data["w_minus_indices"]:
                        score = beta_k_detached[w_minus_idx]

                        if score > max_score:
                            max_score = score
                            hardest_w_minus_idx = w_minus_idx

                    # If there is at least one bad word <=> preference dataset is not None
                    if hardest_w_minus_idx != -1:
                        for w_plus_idx in data["w_plus_indices"]:
                            k_indices.append(k)
                            w_plus_indices.append(w_plus_idx)
                            w_minus_indices.append(hardest_w_minus_idx)

            elif self.loss_topic_word_dpo_calculation_method == "hard_positive":
                for line in self.topic_word_preference_dataset:
                    data = json.loads(line)
                    k = data["k"]

                    # Find the index of the hardest positve word (the good word which has loweset beta score)
                    hardest_w_plus_idx = -1
                    min_score = float("inf")

                    # Detach beta score to prevent gradient tracking
                    beta_k_detached = beta[k].detach()

                    for w_plus_idx in data["w_plus_indices"]:
                        score = beta_k_detached[w_plus_idx]

                        if score < min_score:
                            min_score = score
                            hardest_w_plus_idx = w_plus_idx

                    # If there is at least one good word <=> preference dataset is not None
                    if hardest_w_plus_idx != -1:
                        for w_minus_idx in data["w_minus_indices"]:
                            k_indices.append(k)
                            w_plus_indices.append(hardest_w_plus_idx)
                            w_minus_indices.append(w_minus_idx)

            elif self.loss_topic_word_dpo_calculation_method == "combined_hard":
                for line in self.topic_word_preference_dataset:
                    data = json.loads(line)
                    k = data["k"]

                    # Find the index of the hardest negative word (the bad word which has highest beta score)
                    hardest_w_minus_idx = -1
                    max_score = -float("inf")

                    # Find the index of the hardest positve word (the good word which has loweset beta score)
                    hardest_w_plus_idx = -1
                    min_score = float("inf")

                    # Detach beta score to prevent gradient tracking
                    beta_k_detached = beta[k].detach()

                    for w_minus_idx in data["w_minus_indices"]:
                        score = beta_k_detached[w_minus_idx]

                        if score > max_score:
                            max_score = score
                            hardest_w_minus_idx = w_minus_idx

                    for w_plus_idx in data["w_plus_indices"]:
                        score = beta_k_detached[w_plus_idx]

                        if score < min_score:
                            min_score = score
                            hardest_w_plus_idx = w_plus_idx

                    # If there is at least one bad word <=> preference dataset is not None
                    if hardest_w_minus_idx != -1:
                        for w_plus_idx in data["w_plus_indices"]:
                            k_indices.append(k)
                            w_plus_indices.append(w_plus_idx)
                            w_minus_indices.append(hardest_w_minus_idx)

                    # If there is at least one good word <=> preference dataset is not None
                    if hardest_w_plus_idx != -1:
                        for w_minus_idx in data["w_minus_indices"]:
                            k_indices.append(k)
                            w_plus_indices.append(hardest_w_plus_idx)
                            w_minus_indices.append(w_minus_idx)

            else:
                raise NotImplementedError("Loss DPO calculation method not supported")

            # If preference data is not None
            if len(k_indices) == 0:
                return torch.tensor(0.0, device=self.device) 

            # Convert to tensor for parallel computing
            k_indices = torch.tensor(k_indices, device=self.device, dtype=torch.int64)
            w_plus_indices = torch.tensor(
                w_plus_indices, device=self.device, dtype=torch.int64
            )
            w_minus_indices = torch.tensor(
                w_minus_indices, device=self.device, dtype=torch.int64
            )

            # Calculate delta(s)
            deltas = beta[k_indices, w_plus_indices] - beta[k_indices, w_minus_indices]  # beta là điểm số mà mô hình gán cho từ w với topic k, delta là hiệu của từ tốt với từ xấu , delta càng lớn thì mô hình càng ưu ái từ tốt hơn từ xấu
            deltas_ref = (
                self.beta_ref[k_indices, w_plus_indices]
                - self.beta_ref[k_indices, w_minus_indices]
            )

            loss_topic_word_dpo = -F.logsigmoid(deltas - deltas_ref).mean()   # tính loss của mô hình DPO

            return loss_topic_word_dpo

        elif self.loss_dpo_topic_word_type == "plackett_luce":
            loss_topic_word_dpo = [] # danh sách chứa loss cho từng topic

            for line in self.topic_word_preference_dataset:
                data = json.loads(line)
                k = data["k"]
                w_indices = data["w_indices"]

                loss_dpo_per_topic = torch.tensor(1.0, device=self.device)
                for i in range(self.num_top_words):
                    denominator = torch.tensor(0.0, device=self.device)
                    for j in range(i, self.num_top_words):
                        delta = beta[k][w_indices[j]] - beta[k][w_indices[i]]
                        delta_ref = (
                            self.beta_ref[k][w_indices[j]]
                            - self.beta_ref[k][w_indices[i]]
                        )
                        denominator += torch.exp(delta - delta_ref)

                    loss_dpo_per_topic *= 1.0 / denominator  #  

                loss_topic_word_dpo.append(loss_dpo_per_topic)

            loss_topic_word_dpo = torch.stack(loss_topic_word_dpo)
            loss_topic_word_dpo = -torch.log(loss_topic_word_dpo).mean()

            return loss_topic_word_dpo

        else:
            raise NotImplementedError("Loss DPO type not supported")








    # tương tự phần trên nhưng mà là doc-topic, thay vì là xếp từ vào topic thì là xếp topic vào doc
    def get_loss_doc_topic_dpo(self, theta, epoch, batch, batch_indices):
        random.seed(epoch + batch)
        if self.theta_ref is None:
            self.load_preference_theta()

        # Create new preference dataset manually for robustness
        if epoch % 100 == 1 and batch == 0:
            self.load_doc_topic_preference_dataset()

        # Collect all preference pairs
        all_pairs = []   # chứa các tuple (doc_batch_idx, doc_global_idx, topic_i, topic_j, ranking_list) cho mọi pair (i before j) của từng document trong batch.
        batch_indices_set = set(batch_indices.cpu().numpy()) # 
        global_to_batch_idx = {    #tạo dict map từ global index → vị trí tương ứng trong batch (0..B-1), để khi đọc dataset (dòng chứa global doc index) ta biết doc đó nằm ở vị trí nào trong batch tensor theta.
            global_idx.item(): batch_idx  
            for batch_idx, global_idx in enumerate(batch_indices)              
        }  
        # @QUESTION: why need .item() here?
        ''' batch_indices là tensor, mỗi global_idx là một 0-dim PyTorch tensor; dict keys muốn là Python ints (hoặc hashable types). .item() chuyển 0-d tensor → python int.  
            Nếu không .item(), key là tensor object — có thể hoạt động nhưng thường không hashable theo cách mong muốn 
            và sẽ gây khó khăn khi so sánh với doc_global_idx (một int từ JSON). Dùng .item() đảm bảo key là int tương thích.

            Ngoài ra, khi in/logging hay dùng trong JSON lookup, int thuần là thuận tiện.
        '''


        for line in self.doc_topic_preference_dataset:
            data = json.loads(line)
            doc_global_idx = data.get("doc_index", 0)   #index global của document
            if doc_global_idx in batch_indices_set:
                doc_batch_idx = global_to_batch_idx[doc_global_idx] 
                ranking = data.get("ranking", data.get("top_5_topics"))    # lấy ra 5 topic có tỉ lệ cao nhất với topic
                # Generate all pairwise preferences from ranking
                for i in range(len(ranking)):
                    for j in range(i + 1, len(ranking)):  #Tạo tất cả các cặp (i,j) với i<j (pairwise preferences) từ ranking: tức là topic ở vị trí i được ưa thích hơn topic ở vị trí j.
                        all_pairs.append(
                            (
                                doc_batch_idx,
                                doc_global_idx,
                                ranking[i],
                                ranking[j],
                                ranking,
                            )
                        )
        keep_ratio = 1.0 - self.args.dropout   #Thực hiện dropout (random subsample) trên tập cặp để giảm số lượng pair, dropout là tỉ lệ bị loại. 
        num_keep = int(len(all_pairs) * keep_ratio)
        all_pairs = random.sample(all_pairs, num_keep) #random.sample lấy num_keep phần tử ngẫu nhiên (seeded ở đầu).
        d_indices_batch, d_indices_global, t_plus_indices, t_minus_indices = (
            [], #vị trí document trong batch
            [],#global doc idx
            [],#topic được ưa thích
            [],#topic bị kém
        )

        if self.loss_dpo_doc_topic_type == "bradley_terry":
            """d_indices_batch, t_plus_indices, t_minus_indices = [], [], []
            d_indices_global = [] # For accessing theta_ref

            batch_indices_set = set(batch_indices.cpu().numpy())
            global_to_batch_idx = {global_idx.item(): batch_idx for batch_idx, global_idx in enumerate(batch_indices)}

            # Since number of topics is much smaller number of top words, we use simply Multiply method here to calculate Loss DPO
            for line in self.doc_topic_preference_dataset:
                data = json.loads(line)
                doc_global_idx = data['d']

                # Only process documents which are in current batch
                if doc_global_idx in batch_indices_set:
                    doc_batch_idx = global_to_batch_idx[doc_global_idx]

                    for t_plus_idx in data['t_plus_indices']:
                        for t_minus_idx in data['t_minus_indices']:
                            d_indices_batch.append(doc_batch_idx)
                            d_indices_global.append(doc_global_idx)
                            t_plus_indices.append(t_plus_idx)
                            t_minus_indices.append(t_minus_idx)

            if len(d_indices_batch) == 0:
                return torch.tensor(0.0, device=self.device)

            # Convert to tensor for parallel computing
            d_indices_batch = torch.tensor(d_indices_batch, device=self.device, dtype=torch.int64)
            d_indices_global = torch.tensor(d_indices_global, device=self.device, dtype=torch.int64)
            t_plus_indices = torch.tensor(t_plus_indices, device=self.device, dtype=torch.int64)
            t_minus_indices = torch.tensor(t_minus_indices, device=self.device, dtype=torch.int64)

            # Calculate deltas
            deltas = theta[d_indices_batch, t_plus_indices] - theta[d_indices_batch, t_minus_indices]
            deltas_ref = self.theta_ref[d_indices_global, t_plus_indices] - self.theta_ref[d_indices_global, t_minus_indices]

            loss_doc_topic_dpo = -F.logsigmoid(deltas - deltas_ref).mean()

            return loss_doc_topic_dpo"""
            method=self.args.loss_doc_topic_dpo_calculation_method
            if method == 'multiply':
                # Use all pairs
                for doc_batch_idx, doc_global_idx, t_plus_idx, t_minus_idx, _ in all_pairs:
                    d_indices_batch.append(doc_batch_idx)
                    d_indices_global.append(doc_global_idx)
                    t_plus_indices.append(t_plus_idx)
                    t_minus_indices.append(t_minus_idx)
            elif method == 'hard_negative':
                # For each ranking, pick the hardest negative (lowest theta score)
                for doc_batch_idx, doc_global_idx, _, _, ranking in all_pairs:
                    # Find hardest negative topic for this document
                    theta_doc = theta[doc_batch_idx].detach()
                    hardest_t_minus_idx = min(ranking, key=lambda idx: theta_doc[idx])
                    # For each positive, pair with hardest negative
                    for t_plus_idx in ranking:
                        if t_plus_idx != hardest_t_minus_idx:
                            d_indices_batch.append(doc_batch_idx)
                            d_indices_global.append(doc_global_idx)
                            t_plus_indices.append(t_plus_idx)
                            t_minus_indices.append(hardest_t_minus_idx)
            elif method == 'hard_positive':
                # For each ranking, pick the hardest positive (highest theta score)
                for doc_batch_idx, doc_global_idx, _, _, ranking in all_pairs:
                    theta_doc = theta[doc_batch_idx].detach()
                    hardest_t_plus_idx = max(ranking, key=lambda idx: theta_doc[idx])
                    # For each negative, pair with hardest positive
                    for t_minus_idx in ranking:
                        if t_minus_idx != hardest_t_plus_idx:
                            d_indices_batch.append(doc_batch_idx)
                            d_indices_global.append(doc_global_idx)
                            t_plus_indices.append(hardest_t_plus_idx)
                            t_minus_indices.append(t_minus_idx)
            elif method == 'combined_hard':
                # For each ranking, pair hardest positive with hardest negative
                for doc_batch_idx, doc_global_idx, _, _, ranking in all_pairs:
                    theta_doc = theta[doc_batch_idx].detach()
                    hardest_t_plus_idx = max(ranking, key=lambda idx: theta_doc[idx])
                    hardest_t_minus_idx = min(ranking, key=lambda idx: theta_doc[idx])
                    if hardest_t_plus_idx != hardest_t_minus_idx:
                        d_indices_batch.append(doc_batch_idx)
                        d_indices_global.append(doc_global_idx)
                        t_plus_indices.append(hardest_t_plus_idx)
                        t_minus_indices.append(hardest_t_minus_idx)
            else:
                raise NotImplementedError('Loss DPO calculation method not supported for doc-topic')

            if len(d_indices_batch) == 0:
                return torch.tensor(0.0, device=self.device)

            # Convert to tensor for parallel computing
            d_indices_batch = torch.tensor(d_indices_batch, device=self.device, dtype=torch.int64)
            d_indices_global = torch.tensor(d_indices_global, device=self.device, dtype=torch.int64)
            t_plus_indices = torch.tensor(t_plus_indices, device=self.device, dtype=torch.int64)
            t_minus_indices = torch.tensor(t_minus_indices, device=self.device, dtype=torch.int64)

            # Calculate deltas
            deltas = theta[d_indices_batch, t_plus_indices] - theta[d_indices_batch, t_minus_indices]
            deltas_ref = self.theta_ref[d_indices_global, t_plus_indices] - self.theta_ref[d_indices_global, t_minus_indices]

            loss_doc_topic_dpo = -F.logsigmoid(deltas - deltas_ref).mean()
            return loss_doc_topic_dpo
        elif self.loss_dpo_doc_topic_type == "plackett_luce":
            loss_topic_word_dpo = []

            batch_indices_set = set(batch_indices.cpu().numpy())
            global_to_batch_idx = {
                global_idx.item(): batch_idx
                for batch_idx, global_idx in enumerate(batch_indices)
            }

            for line in self.doc_topic_preference_dataset:
                data = json.loads(line)
                # Update field names to match your new format
                doc_global_idx = data["doc_index"]  # Changed from 'd' to 'doc_index'

                # Only process documents which are in current batch
                if doc_global_idx in batch_indices_set:
                    doc_batch_idx = global_to_batch_idx[doc_global_idx]
                    t_indices = data["ranking"]  # Changed from 't_indices' to 'ranking'

                    # Calculate Plackett-Luce probability for this ranking
                    log_prob = torch.tensor(0.0, device=self.device)

                    for i in range(len(t_indices)):
                        # At position i, we need P(t_indices[i] | remaining topics)
                        numerator = (
                            theta[doc_batch_idx, t_indices[i]]
                            - self.theta_ref[doc_global_idx, t_indices[i]]
                        )

                        # Denominator: sum over all remaining topics (positions i to end)
                        denominator_terms = []
                        for j in range(i, len(t_indices)):
                            score_diff = (
                                theta[doc_batch_idx, t_indices[j]]
                                - self.theta_ref[doc_global_idx, t_indices[j]]
                            )
                            denominator_terms.append(score_diff)

                        # Use logsumexp for numerical stability
                        log_denominator = torch.logsumexp(
                            torch.stack(denominator_terms), dim=0
                        )

                        # Add log probability for this position
                        log_prob += numerator - log_denominator

                    # Negate for loss (we want to maximize log probability)
                    loss_topic_word_dpo.append(-log_prob)

            if len(loss_topic_word_dpo) > 0:
                loss_doc_topic_dpo = torch.stack(loss_topic_word_dpo).mean()
            else:
                loss_doc_topic_dpo = torch.tensor(0.0, device=self.device)

            return loss_doc_topic_dpo

        else:
            raise NotImplementedError("Loss DPO type not supported")








    def get_loss_regularization(self, beta):
        """beta = self.get_beta()"""
        regularization_term = torch.mean((beta - self.beta_ref) ** 2)
        return regularization_term

    def get_loss_doc_topic_regularization(self, theta, batch_indices):
        theta_ref_batch = self.theta_ref[batch_indices]
        regularization_term = torch.mean((theta - theta_ref_batch) ** 2)
        return regularization_term

    def pairwise_euclidean_distance(self, x, y):
        cost = (
            torch.sum(x**2, axis=1, keepdim=True)
            + torch.sum(y**2, dim=1)
            - 2 * torch.matmul(x, y.t())
        )
        return cost

    def forward(self, input, epoch, batch):
        bow = input["data"]
        theta, loss_KL = self.encode(input)
        beta = self.get_beta()

        recon = F.softmax(self.decoder_bn(torch.matmul(theta, beta)), dim=-1)
        recon_loss = -(bow * recon.log()).sum(axis=1).mean()

        loss_TM = recon_loss + loss_KL

        loss_ECR = self.get_loss_ECR()

        if not self.is_finetuning:
            loss = loss_TM + loss_ECR

            rst_dict = {"loss": loss, "loss_TM": loss_TM, "loss_ECR": loss_ECR}

        else:
            loss = loss_TM + loss_ECR
            if self.finetune_beta:
                loss_topic_word_dpo = self.get_loss_topic_word_dpo(beta, epoch, batch)
                loss_topic_word_reg = self.get_loss_regularization(beta)
                loss += (
                    self.weight_topic_word_dpo * loss_topic_word_dpo + self.weight_topic_word_reg * loss_topic_word_reg
                )

            batch_indices = input["indices"]

            if self.finetune_theta:
                loss_doc_topic_dpo = self.get_loss_doc_topic_dpo(
                    theta, epoch, batch, batch_indices
                )
                loss_doc_topic_reg = self.get_loss_doc_topic_regularization(
                    theta, batch_indices
                )
                loss += (
                    self.weight_doc_topic_dpo * loss_doc_topic_dpo + self.weight_doc_topic_reg * loss_doc_topic_reg
                )

            """if self.finetune_beta and self.finetune_theta:
                print(f'Epoch: {epoch} - Batch: {batch} - Loss TM: {loss_TM} - Loss ECR: {loss_ECR} - Loss topic-word DPO: {loss_topic_word_dpo} - Loss topic-word Reg: {loss_topic_word_reg} - Loss doc-topic DPO: {loss_doc_topic_dpo} - Loss doc-topic Reg: {loss_doc_topic_reg}')
            elif self.finetune_beta:
                print(f'Epoch: {epoch} - Batch: {batch} - Loss TM: {loss_TM} - Loss ECR: {loss_ECR} - Loss topic-word DPO: {loss_topic_word_dpo} - Loss topic-word Reg: {loss_topic_word_reg}')
            elif self.finetune_theta:
                print(f'Epoch: {epoch} - Batch: {batch} - Loss TM: {loss_TM} - Loss ECR: {loss_ECR} - Loss doc-topic DPO: {loss_doc_topic_dpo} - Loss doc-topic Reg: {loss_doc_topic_reg}')"""

            if self.finetune_beta and self.finetune_theta:
                rst_dict = {
                    "loss": loss,
                    "loss_TM": loss_TM,
                    "loss_ECR": loss_ECR,
                    "loss_topic_word_dpo": loss_topic_word_dpo,
                    "loss_topic_word_reg": loss_topic_word_reg,
                    "loss_doc_topic_dpo": loss_doc_topic_dpo,
                    "loss_doc_topic_reg": loss_doc_topic_reg
                }
            elif self.finetune_beta:
                rst_dict = {
                    "loss": loss,
                    "loss_TM": loss_TM,
                    "loss_ECR": loss_ECR,
                    "loss_topic_word_dpo": loss_topic_word_dpo,
                    "loss_topic_word_reg": loss_topic_word_reg
                }
            elif self.finetune_theta:
                rst_dict = {
                    "loss": loss,
                    "loss_TM": loss_TM,
                    "loss_ECR": loss_ECR,
                    "loss_doc_topic_dpo": loss_doc_topic_dpo,
                    "loss_doc_topic_reg": loss_doc_topic_reg
                }

        return rst_dict








class PrefixBERTEncoder(nn.Module):
    def __init__(self,vocab_size,num_topics,dropout,bert_model_name,prefix_length,freeze_bert):
        super().__init__()
        self.vocab_size=vocab_size
        self.num_topics=num_topics
        self.dropout=nn.Dropout(dropout)
        self.bert_model_name=bert_model_name
        self.prefix_length=prefix_length
        self.freeze_bert=freeze_bert
        self.bert=BertModel.from_pretrained(bert_model_name)
        self.hidden_size=self.bert.config.hidden_size
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad=False
        self.prefix_tokens=nn.Parameter(
            torch.randn(prefix_length,self.hidden_size)
        )
        self.fc_mu=nn.Linear(self.hidden_size,num_topics)
        self.fc_logvar=nn.Linear(self.hidden_size,num_topics)
        self.mean_bn=nn.BatchNorm1d(num_topics)
        self.mean_bn.weight.requires_grad=False
        self.logvar_bn=nn.BatchNorm1d(num_topics)
        self.logvar_bn.weight.requires_grad=False
    def forward(self,input_ids,attention_mask):
        """

        Args:
            input_ids: shape is (batch_size, seq_len) - tokenized input
            attention_mask: shape is (batch_size, seq_len) - attention mask
        
        Returns:
            mu, logvar
        """
        batch_size=input_ids.size(0)
        
        # Expand prefix for batch
        prefix_embeddings=self.prefix_tokens.unsqueeze(0).expand(batch_size,-1,-1) # Shape is (batch_size, prefix_length, hidden_size) 
        
        bert_outputs=self.bert(input_ids=input_ids,
                               attention_mask=attention_mask,
                               return_dict=True) # Get BERT embedding
        
        # @QUESTION 
        # Use [CLS] token representation
        cls_output=bert_outputs.last_hidden_state[:,0,:] # (batch_size, hidden_size)
        
        # @QUESTION
        # Add prefix information to CLS token
        prefix_mean=prefix_embeddings.mean(dim=1) # (batch_size, hidden_size) 
        combined=cls_output+prefix_mean
        combined=self.dropout(combined)
        
        mu=self.mean_bn(self.fc_mu(combined))
        logvar=self.logvar_bn(self.fc_logvar(combined))
        return mu,logvar
        
