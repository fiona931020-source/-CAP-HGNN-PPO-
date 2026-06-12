import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from graph.hgnn import GATedge, MLPsim
from mlp import MLPCritic, MLPActor


def get_candidate_emb_dim(model_paras):
    return model_paras.get("candidate_emb_dim", min(32, model_paras["n_latent_actor"]))


def get_pair_node_dim(model_paras):
    out_size_ope = model_paras["out_size_ope"]
    out_size_ma = model_paras["out_size_ma"]
    if out_size_ope == out_size_ma:
        return out_size_ope
    return model_paras.get("pair_node_dim", model_paras["n_latent_actor"])


def get_pair_actor_input_dim(model_paras):
    out_size_ope = model_paras["out_size_ope"]
    out_size_ma = model_paras["out_size_ma"]
    pair_node_dim = get_pair_node_dim(model_paras)
    use_candidate_aware_hgnn = model_paras.get("use_candidate_aware_hgnn", True)
    use_candidate_edge_in_actor = (
        use_candidate_aware_hgnn
        and model_paras.get("use_candidate_edge_in_actor", True)
    )
    candidate_info_dim = (
        model_paras.get("candidate_edge_dim", 64)
        if use_candidate_edge_in_actor
        else get_candidate_emb_dim(model_paras)
    )
    return out_size_ope * 2 + out_size_ma * 2 + pair_node_dim * 2 + candidate_info_dim


def get_bottleneck_critic_input_dim(model_paras):
    return model_paras["out_size_ope"] * 3 + model_paras["out_size_ma"] * 3


class Memory:
    def __init__(self):
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.action_indexes = []

        self.ope_ma_adj = []
        self.ope_pre_adj = []
        self.ope_sub_adj = []
        self.batch_idxes = []
        self.raw_opes = []
        self.raw_mas = []
        self.proc_time = []
        self.jobs_gather = []
        self.eligible = []
        self.nums_opes = []

        # Candidate-conditioned machine-aware features
        self.candidate_feats = []

    def clear_memory(self):
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.action_indexes[:]

        del self.ope_ma_adj[:]
        del self.ope_pre_adj[:]
        del self.ope_sub_adj[:]
        del self.batch_idxes[:]
        del self.raw_opes[:]
        del self.raw_mas[:]
        del self.proc_time[:]
        del self.jobs_gather[:]
        del self.eligible[:]
        del self.nums_opes[:]
        del self.candidate_feats[:]


def load_compatible_state_dict(module, checkpoint, module_name="model"):
    """
    Load matching checkpoint tensors and skip new or resized layers.

    This keeps old v2 checkpoints usable when candidate-aware modules are added
    or when the actor input dimension changes under the new config.
    """
    current_state = module.state_dict()
    compatible_state = {}
    skipped = []

    for name, tensor in checkpoint.items():
        if name not in current_state:
            skipped.append((name, "unexpected"))
            continue
        if current_state[name].shape != tensor.shape:
            skipped.append(
                (
                    name,
                    "shape {} -> {}".format(
                        tuple(tensor.shape),
                        tuple(current_state[name].shape),
                    ),
                )
            )
            continue
        compatible_state[name] = tensor

    load_result = module.load_state_dict(compatible_state, strict=False)
    print(
        "[Checkpoint] {0}: loaded {1}/{2} tensors, skipped {3}, missing {4}".format(
            module_name,
            len(compatible_state),
            len(current_state),
            len(skipped),
            len(load_result.missing_keys),
        )
    )
    if skipped:
        preview = ", ".join(name for name, _ in skipped[:5])
        print("[Checkpoint] skipped preview:", preview)
    return load_result, skipped


class CandidateEdgeEncoder(nn.Module):
    def __init__(self, candidate_feat_dim, hidden_dim, candidate_edge_dim):
        super(CandidateEdgeEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(candidate_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, candidate_edge_dim),
            nn.LayerNorm(candidate_edge_dim),
        )

    def forward(self, candidate_feats):
        return self.encoder(candidate_feats)


class CandidateConditionedMessagePassing(nn.Module):
    def __init__(
        self,
        ope_dim,
        ma_dim,
        edge_dim,
        hidden_dim,
        num_layers=1,
    ):
        super(CandidateConditionedMessagePassing, self).__init__()
        self.num_layers = max(int(num_layers), 1)
        pair_dim = ope_dim + ma_dim + edge_dim

        self.ope_msg_mlps = nn.ModuleList()
        self.ma_msg_mlps = nn.ModuleList()
        self.ope_attn_mlps = nn.ModuleList()
        self.ma_attn_mlps = nn.ModuleList()

        for _ in range(self.num_layers):
            self.ope_msg_mlps.append(
                nn.Sequential(
                    nn.Linear(pair_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, ope_dim),
                )
            )
            self.ma_msg_mlps.append(
                nn.Sequential(
                    nn.Linear(pair_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, ma_dim),
                )
            )
            self.ope_attn_mlps.append(
                nn.Sequential(
                    nn.Linear(pair_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1),
                )
            )
            self.ma_attn_mlps.append(
                nn.Sequential(
                    nn.Linear(pair_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1),
                )
            )

    @staticmethod
    def _masked_softmax(logits, mask, dim):
        mask = mask.bool()
        masked_logits = logits.masked_fill(~mask, -1e9)
        weights = F.softmax(masked_logits, dim=dim)
        weights = weights * mask.to(weights.dtype)
        weights_sum = weights.sum(dim=dim, keepdim=True).clamp_min(1e-9)
        return weights / weights_sum

    def forward(self, h_opes_base, h_mas_base, candidate_edge_emb, edge_mask):
        h_opes = h_opes_base
        h_mas = h_mas_base
        h_opes_candidate = torch.zeros_like(h_opes_base)
        h_mas_candidate = torch.zeros_like(h_mas_base)

        edge_mask = edge_mask.bool()
        for layer_idx in range(self.num_layers):
            h_ope_pair = h_opes.unsqueeze(2).expand(
                -1,
                -1,
                h_mas.size(1),
                -1,
            )
            h_ma_pair = h_mas.unsqueeze(1).expand(
                -1,
                h_opes.size(1),
                -1,
                -1,
            )
            pair_input = torch.cat(
                (
                    h_ope_pair,
                    h_ma_pair,
                    candidate_edge_emb,
                ),
                dim=-1,
            )

            ma_messages = self.ma_msg_mlps[layer_idx](pair_input)
            ma_attn_logits = self.ma_attn_mlps[layer_idx](pair_input).squeeze(-1)
            ma_attn = self._masked_softmax(ma_attn_logits, edge_mask, dim=1)
            h_mas_candidate = (ma_messages * ma_attn.unsqueeze(-1)).sum(dim=1)

            ope_messages = self.ope_msg_mlps[layer_idx](pair_input)
            ope_attn_logits = self.ope_attn_mlps[layer_idx](pair_input).squeeze(-1)
            ope_attn = self._masked_softmax(ope_attn_logits, edge_mask, dim=2)
            h_opes_candidate = (ope_messages * ope_attn.unsqueeze(-1)).sum(dim=2)

            if layer_idx + 1 < self.num_layers:
                h_opes = h_opes_base + h_opes_candidate
                h_mas = h_mas_base + h_mas_candidate

        return h_opes_candidate, h_mas_candidate


class MLPs(nn.Module):
    """
    MLPs in operation node embedding.
    """

    def __init__(self, W_sizes_ope, hidden_size_ope, out_size_ope, num_head, dropout):
        super(MLPs, self).__init__()

        self.in_sizes_ope = W_sizes_ope
        self.hidden_size_ope = hidden_size_ope
        self.out_size_ope = out_size_ope
        self.num_head = num_head
        self.dropout = dropout
        self.gnn_layers = nn.ModuleList()

        for i in range(len(self.in_sizes_ope)):
            self.gnn_layers.append(
                MLPsim(
                    self.in_sizes_ope[i],
                    self.out_size_ope,
                    self.hidden_size_ope,
                    self.num_head,
                    self.dropout,
                    self.dropout,
                )
            )

        self.project = nn.Sequential(
            nn.ELU(),
            nn.Linear(self.out_size_ope * len(self.in_sizes_ope), self.hidden_size_ope),
            nn.ELU(),
            nn.Linear(self.hidden_size_ope, self.hidden_size_ope),
            nn.ELU(),
            nn.Linear(self.hidden_size_ope, self.out_size_ope),
        )

    def forward(self, ope_ma_adj_batch, ope_pre_adj_batch, ope_sub_adj_batch, batch_idxes, feats):
        h = (feats[1], feats[0], feats[0], feats[0])

        self_adj = torch.eye(
            feats[0].size(-2),
            dtype=torch.int64,
            device=feats[0].device,
        ).unsqueeze(0).expand_as(ope_pre_adj_batch[batch_idxes])

        adj = (
            ope_ma_adj_batch[batch_idxes],
            ope_pre_adj_batch[batch_idxes],
            ope_sub_adj_batch[batch_idxes],
            self_adj,
        )

        mlp_embeddings = []
        for i in range(len(adj)):
            mlp_embeddings.append(self.gnn_layers[i](h[i], adj[i]))

        mlp_embedding_in = torch.cat(mlp_embeddings, dim=-1)
        mu_ij_prime = self.project(mlp_embedding_in)

        return mu_ij_prime


class HGNNScheduler(nn.Module):
    def __init__(self, model_paras):
        super(HGNNScheduler, self).__init__()

        self.device = model_paras["device"]
        self.in_size_ma = model_paras["in_size_ma"]
        self.out_size_ma = model_paras["out_size_ma"]
        self.in_size_ope = model_paras["in_size_ope"]
        self.out_size_ope = model_paras["out_size_ope"]
        self.hidden_size_ope = model_paras["hidden_size_ope"]

        # Actor / critic dimensions are derived from the current architecture.
        self.base_actor_dim = model_paras.get(
            "actor_in_dim",
            self.out_size_ma * 2 + self.out_size_ope * 2,
        )
        self.critic_dim = get_bottleneck_critic_input_dim(model_paras)

        self.n_latent_actor = model_paras["n_latent_actor"]
        self.n_latent_critic = model_paras["n_latent_critic"]
        self.n_hidden_actor = model_paras["n_hidden_actor"]
        self.n_hidden_critic = model_paras["n_hidden_critic"]
        self.action_dim = model_paras["action_dim"]

        self.num_heads = model_paras["num_heads"]
        self.dropout = model_paras["dropout"]

        # Candidate-conditioned machine-aware features:
        # [job_ready, machine_ready, proc_time, projected_start,
        #  projected_completion, wait_job, proc_minus_mean]
        self.candidate_feat_dim = 7
        self.candidate_emb_dim = get_candidate_emb_dim(model_paras)
        self.use_candidate_aware_hgnn = model_paras.get("use_candidate_aware_hgnn", True)
        self.candidate_edge_dim = model_paras.get("candidate_edge_dim", 64)
        self.candidate_msg_hidden_dim = model_paras.get("candidate_msg_hidden_dim", 128)
        self.candidate_msg_layers = model_paras.get("candidate_msg_layers", 1)
        self.candidate_gate_init = model_paras.get("candidate_gate_init", 0.1)
        self.use_candidate_edge_in_actor = (
            self.use_candidate_aware_hgnn
            and model_paras.get("use_candidate_edge_in_actor", True)
        )
        self.use_candidate_edge_in_critic = (
            self.use_candidate_aware_hgnn
            and model_paras.get("use_candidate_edge_in_critic", False)
        )
        self.pair_node_dim = get_pair_node_dim(model_paras)
        self.actor_dim = get_pair_actor_input_dim(model_paras)

        # Original FJSP heterogeneous HGNN: machine node embedding
        self.get_machines = nn.ModuleList()
        self.get_machines.append(
            GATedge(
                (self.in_size_ope, self.in_size_ma),
                self.out_size_ma,
                self.num_heads[0],
                self.dropout,
                self.dropout,
                activation=F.elu,
            )
        )

        for i in range(1, len(self.num_heads)):
            self.get_machines.append(
                GATedge(
                    (self.out_size_ope, self.out_size_ma),
                    self.out_size_ma,
                    self.num_heads[i],
                    self.dropout,
                    self.dropout,
                    activation=F.elu,
                )
            )

        # Original FJSP heterogeneous HGNN: operation node embedding
        self.get_operations = nn.ModuleList()
        self.get_operations.append(
            MLPs(
                [self.out_size_ma, self.in_size_ope, self.in_size_ope, self.in_size_ope],
                self.hidden_size_ope,
                self.out_size_ope,
                self.num_heads[0],
                self.dropout,
            )
        )

        for i in range(len(self.num_heads) - 1):
            self.get_operations.append(
                MLPs(
                    [self.out_size_ma, self.out_size_ope, self.out_size_ope, self.out_size_ope],
                    self.hidden_size_ope,
                    self.out_size_ope,
                    self.num_heads[i],
                    self.dropout,
                )
            )

        if self.out_size_ope == self.pair_node_dim:
            self.op_pair_project = nn.Identity()
        else:
            self.op_pair_project = nn.Linear(self.out_size_ope, self.pair_node_dim)

        if self.out_size_ma == self.pair_node_dim:
            self.ma_pair_project = nn.Identity()
        else:
            self.ma_pair_project = nn.Linear(self.out_size_ma, self.pair_node_dim)

        candidate_hidden_dim = max(self.candidate_emb_dim, self.candidate_feat_dim)
        self.candidate_feat_encoder = nn.Sequential(
            nn.Linear(self.candidate_feat_dim, candidate_hidden_dim),
            nn.Tanh(),
            nn.Linear(candidate_hidden_dim, self.candidate_emb_dim),
            nn.Tanh(),
        )
        self.candidate_edge_encoder = CandidateEdgeEncoder(
            self.candidate_feat_dim,
            self.candidate_msg_hidden_dim,
            self.candidate_edge_dim,
        )
        self.candidate_msg_passing = CandidateConditionedMessagePassing(
            self.out_size_ope,
            self.out_size_ma,
            self.candidate_edge_dim,
            self.candidate_msg_hidden_dim,
            self.candidate_msg_layers,
        )
        gate_init = min(max(float(self.candidate_gate_init), 1e-4), 1.0 - 1e-4)
        gate_logit = math.log(gate_init / (1.0 - gate_init))
        self.candidate_gate_ope_logit = nn.Parameter(
            torch.tensor(gate_logit, dtype=torch.float)
        )
        self.candidate_gate_ma_logit = nn.Parameter(
            torch.tensor(gate_logit, dtype=torch.float)
        )
        self.candidate_ope_fusion_norm = nn.LayerNorm(self.out_size_ope)
        self.candidate_ma_fusion_norm = nn.LayerNorm(self.out_size_ma)

        pair_layers = []
        pair_layers.append(nn.Linear(self.actor_dim, self.n_latent_actor))
        pair_layers.append(nn.Tanh())
        for _ in range(max(self.n_hidden_actor - 1, 0)):
            pair_layers.append(nn.Linear(self.n_latent_actor, self.n_latent_actor))
            pair_layers.append(nn.Tanh())
        self.pair_interaction_encoder = nn.Sequential(*pair_layers)
        self.actor_score_head = nn.Linear(self.n_latent_actor, self.action_dim)

        self.ope_attn_pool = nn.Sequential(
            nn.Linear(self.out_size_ope, self.n_latent_critic),
            nn.Tanh(),
            nn.Linear(self.n_latent_critic, 1),
        )
        self.ma_attn_pool = nn.Sequential(
            nn.Linear(self.out_size_ma, self.n_latent_critic),
            nn.Tanh(),
            nn.Linear(self.n_latent_critic, 1),
        )

        self.critic = MLPCritic(
            self.n_hidden_critic,
            self.critic_dim,
            self.n_latent_critic,
            1,
        ).to(self.device)

        print(
            "[CandidateAwareHGNN] use_candidate_aware_hgnn={0}, "
            "candidate_edge_dim={1}, candidate_msg_hidden_dim={2}, "
            "gate_ope_init={3:.4f}, gate_ma_init={4:.4f}, "
            "actor_pair_input_dim={5}".format(
                self.use_candidate_aware_hgnn,
                self.candidate_edge_dim,
                self.candidate_msg_hidden_dim,
                torch.sigmoid(self.candidate_gate_ope_logit).item(),
                torch.sigmoid(self.candidate_gate_ma_logit).item(),
                self.actor_dim,
            )
        )

    def forward(self):
        raise NotImplementedError

    def feature_normalize(self, data):
        return (data - torch.mean(data)) / (data.std() + 1e-5)

    def get_normalized(self, raw_opes, raw_mas, proc_time, batch_idxes, nums_opes, flag_sample=False, flag_train=False):
        """
        Normalize operation features, machine features, and processing times.
        """
        batch_size = batch_idxes.size(0)

        if not flag_sample and not flag_train:
            mean_opes = []
            std_opes = []

            for i in range(batch_size):
                mean_opes.append(
                    torch.mean(raw_opes[i, :nums_opes[i], :], dim=-2, keepdim=True)
                )
                std_opes.append(
                    torch.std(raw_opes[i, :nums_opes[i], :], dim=-2, keepdim=True)
                )

                proc_idxes = torch.nonzero(proc_time[i])
                proc_values = proc_time[i, proc_idxes[:, 0], proc_idxes[:, 1]]
                proc_norm = self.feature_normalize(proc_values)
                proc_time[i, proc_idxes[:, 0], proc_idxes[:, 1]] = proc_norm

            mean_opes = torch.stack(mean_opes, dim=0)
            std_opes = torch.stack(std_opes, dim=0)

            mean_mas = torch.mean(raw_mas, dim=-2, keepdim=True)
            std_mas = torch.std(raw_mas, dim=-2, keepdim=True)

            proc_time_norm = proc_time

        else:
            mean_opes = torch.mean(raw_opes, dim=-2, keepdim=True)
            mean_mas = torch.mean(raw_mas, dim=-2, keepdim=True)
            std_opes = torch.std(raw_opes, dim=-2, keepdim=True)
            std_mas = torch.std(raw_mas, dim=-2, keepdim=True)
            proc_time_norm = self.feature_normalize(proc_time)

        return (
            (raw_opes - mean_opes) / (std_opes + 1e-5),
            (raw_mas - mean_mas) / (std_mas + 1e-5),
            proc_time_norm,
        )

    def _encode_with_hgnn(
        self,
        ope_ma_adj,
        ope_pre_adj,
        ope_sub_adj,
        batch_idxes,
        norm_opes,
        norm_mas,
        norm_proc,
    ):
        """
        Run only the original heterogeneous HGNN branch.

        Only the original HGNN branch is used.
        """
        features = (norm_opes, norm_mas, norm_proc)

        for i in range(len(self.num_heads)):
            h_mas = self.get_machines[i](ope_ma_adj, batch_idxes, features)
            features = (features[0], h_mas, features[2])

            h_opes = self.get_operations[i](
                ope_ma_adj,
                ope_pre_adj,
                ope_sub_adj,
                batch_idxes,
                features,
            )
            features = (h_opes, features[1], features[2])

        return h_opes, h_mas

    def _build_candidate_features(
        self,
        ope_step_batch,
        raw_opes,
        raw_mas,
        raw_proc,
        compatible_mask,
        batch_idxes,
    ):
        """
        Build candidate-conditioned machine-aware features for each (job, machine).

        Output shape:
            [B, n_jobs, n_mas, 7]

        Features:
            0. job_ready
            1. machine_ready
            2. proc_time
            3. projected_start
            4. projected_completion
            5. wait_job
            6. proc_minus_mean
        """
        op_idx = ope_step_batch[batch_idxes]

        op_feat_idx = op_idx[..., None].expand(-1, -1, raw_opes.size(-1))
        cur_ope_feats = raw_opes.gather(1, op_feat_idx)

        if raw_opes.size(-1) > 5:
            job_ready = cur_ope_feats[:, :, 5]
        else:
            job_ready = torch.zeros(
                cur_ope_feats.size(0),
                cur_ope_feats.size(1),
                device=cur_ope_feats.device,
            )

        if raw_mas.size(-1) > 1:
            machine_ready = raw_mas[:, :, 1]
        else:
            machine_ready = torch.zeros(
                raw_mas.size(0),
                raw_mas.size(1),
                device=raw_mas.device,
            )

        proc_candidates = raw_proc.gather(
            1,
            op_idx[..., None].expand(-1, -1, raw_proc.size(-1)),
        )

        machine_ready_expand = machine_ready[:, None, :].expand_as(proc_candidates)
        job_ready_expand = job_ready[:, :, None].expand_as(proc_candidates)

        projected_start = torch.maximum(job_ready_expand, machine_ready_expand)
        projected_completion = projected_start + proc_candidates
        wait_job = projected_start - job_ready_expand

        compat = compatible_mask.float()
        compat_cnt = compat.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_proc = (proc_candidates * compat).sum(dim=-1, keepdim=True) / compat_cnt
        proc_minus_mean = proc_candidates - mean_proc

        candidate_feats = torch.stack(
            [
                job_ready_expand,
                machine_ready_expand,
                proc_candidates,
                projected_start,
                projected_completion,
                wait_job,
                proc_minus_mean,
            ],
            dim=-1,
        )

        compat_expand = compat[..., None]
        compat_count = compat_expand.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
        masked_candidate_feats = candidate_feats * compat_expand
        mean = masked_candidate_feats.sum(dim=(1, 2), keepdim=True) / compat_count
        var = (((candidate_feats - mean) * compat_expand) ** 2).sum(
            dim=(1, 2),
            keepdim=True,
        ) / compat_count
        candidate_feats = (candidate_feats - mean) / torch.sqrt(var + 1e-5)

        # Zero out infeasible operation-machine pairs after masked normalization.
        candidate_feats = candidate_feats * compat_expand

        return candidate_feats

    def _scatter_candidate_to_operations(self, candidate_tensor, jobs_gather, num_opes):
        op_idxes = jobs_gather[..., 0].long().clamp(min=0, max=num_opes - 1)

        if candidate_tensor.dim() == 4:
            batch_size, num_jobs, num_mas, feat_dim = candidate_tensor.size()
            output = candidate_tensor.new_zeros(
                batch_size,
                num_opes,
                num_mas,
                feat_dim,
            )
            scatter_idx = op_idxes[:, :, None, None].expand(
                -1,
                -1,
                num_mas,
                feat_dim,
            )
            return output.scatter(1, scatter_idx, candidate_tensor)

        if candidate_tensor.dim() == 3:
            batch_size, num_jobs, num_mas = candidate_tensor.size()
            output = candidate_tensor.new_zeros(
                batch_size,
                num_opes,
                num_mas,
            )
            scatter_idx = op_idxes[:, :, None].expand(-1, -1, num_mas)
            return output.scatter(1, scatter_idx, candidate_tensor)

        raise ValueError(
            "candidate_tensor must have shape [B,J,M] or [B,J,M,D], got {0}".format(
                tuple(candidate_tensor.shape)
            )
        )

    def _apply_candidate_aware_hgnn(
        self,
        h_opes_base,
        h_mas_base,
        candidate_feats,
        candidate_edge_mask,
        jobs_gather,
    ):
        if not self.use_candidate_aware_hgnn:
            return h_opes_base, h_mas_base, None

        candidate_edge_mask = candidate_edge_mask.bool()
        candidate_edge_emb = self.candidate_edge_encoder(candidate_feats)
        candidate_edge_emb = (
            candidate_edge_emb * candidate_edge_mask.unsqueeze(-1).to(candidate_edge_emb.dtype)
        )

        h_candidate_opes_base = h_opes_base.gather(1, jobs_gather)

        h_candidate_opes_msg, h_mas_candidate = self.candidate_msg_passing(
            h_candidate_opes_base,
            h_mas_base,
            candidate_edge_emb,
            candidate_edge_mask,
        )
        h_opes_candidate = self._scatter_candidate_to_operations(
            h_candidate_opes_msg,
            jobs_gather,
            h_opes_base.size(1),
        )

        gate_ope = torch.sigmoid(self.candidate_gate_ope_logit)
        gate_ma = torch.sigmoid(self.candidate_gate_ma_logit)
        h_opes_final = self.candidate_ope_fusion_norm(
            h_opes_base + gate_ope * h_opes_candidate
        )
        h_mas_final = self.candidate_ma_fusion_norm(
            h_mas_base + gate_ma * h_mas_candidate
        )

        return h_opes_final, h_mas_final, candidate_edge_emb

    def _pool_operations(self, h_opes, nums_opes):
        num_opes = h_opes.size(1)
        ope_idxes = torch.arange(num_opes, device=h_opes.device).unsqueeze(0)
        ope_mask = ope_idxes < nums_opes[:, None]
        ope_mask_expand = ope_mask.unsqueeze(-1)
        ope_count = ope_mask_expand.sum(dim=1).clamp_min(1).to(h_opes.dtype)

        h_opes_masked = h_opes * ope_mask_expand
        ope_mean = h_opes_masked.sum(dim=1) / ope_count

        h_opes_for_max = h_opes.masked_fill(~ope_mask_expand, float("-inf"))
        ope_max = h_opes_for_max.max(dim=1)[0]
        ope_max = torch.where(torch.isfinite(ope_max), ope_max, torch.zeros_like(ope_max))

        attn_scores = self.ope_attn_pool(h_opes).squeeze(-1)
        attn_scores = attn_scores.masked_fill(~ope_mask, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=1)
        ope_attn = (h_opes * attn_weights.unsqueeze(-1)).sum(dim=1)

        return ope_mean, ope_max, ope_attn

    def _pool_machines(self, h_mas):
        ma_mean = h_mas.mean(dim=1)
        ma_max = h_mas.max(dim=1)[0]

        attn_scores = self.ma_attn_pool(h_mas).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)
        ma_attn = (h_mas * attn_weights.unsqueeze(-1)).sum(dim=1)

        return ma_mean, ma_max, ma_attn

    def _build_critic_input(self, h_opes, h_mas, nums_opes):
        ope_mean, ope_max, ope_attn = self._pool_operations(h_opes, nums_opes)
        ma_mean, ma_max, ma_attn = self._pool_machines(h_mas)
        return torch.cat(
            (
                ope_mean,
                ope_max,
                ope_attn,
                ma_mean,
                ma_max,
                ma_attn,
            ),
            dim=-1,
        )

    def _score_action_pairs(
        self,
        h_jobs_padding,
        h_mas_padding,
        h_opes_pooled_padding,
        h_mas_pooled_padding,
        candidate_feats,
        eligible_mask,
        candidate_edge_emb=None,
    ):
        if self.use_candidate_edge_in_actor and candidate_edge_emb is not None:
            candidate_info = candidate_edge_emb
        else:
            candidate_info = self.candidate_feat_encoder(candidate_feats)

        h_jobs_pair = self.op_pair_project(h_jobs_padding)
        h_mas_pair = self.ma_pair_project(h_mas_padding)

        pair_input = torch.cat(
            (
                h_jobs_padding,
                h_mas_padding,
                h_jobs_pair * h_mas_pair,
                torch.abs(h_jobs_pair - h_mas_pair),
                h_opes_pooled_padding,
                h_mas_pooled_padding,
                candidate_info,
            ),
            dim=-1,
        )

        pair_emb = self.pair_interaction_encoder(pair_input)
        scores = self.actor_score_head(pair_emb).squeeze(-1)

        mask = eligible_mask.transpose(1, 2).flatten(1)
        scores = scores.transpose(1, 2).flatten(1)
        scores = scores.masked_fill(~mask, -1e9)

        return scores

    def get_action_prob(self, state, memories, flag_sample=False, flag_train=False):
        """
        Get the probability of selecting each operation-machine action.
        """
        batch_idxes = state.batch_idxes

        raw_opes = state.feat_opes_batch.transpose(1, 2)[batch_idxes]
        raw_mas = state.feat_mas_batch.transpose(1, 2)[batch_idxes]
        proc_time = state.proc_times_batch[batch_idxes]

        # Preserve raw-scale features for candidate-conditioned features.
        raw_opes_for_candidates = raw_opes.clone()
        raw_mas_for_candidates = raw_mas.clone()
        raw_proc_for_candidates = proc_time.clone()

        nums_opes = state.nums_opes_batch[batch_idxes]

        features = self.get_normalized(
            raw_opes,
            raw_mas,
            proc_time,
            batch_idxes,
            nums_opes,
            flag_sample,
            flag_train,
        )

        norm_opes = copy.deepcopy(features[0])
        norm_mas = copy.deepcopy(features[1])
        norm_proc = copy.deepcopy(features[2])

        h_opes_base, h_mas_base = self._encode_with_hgnn(
            state.ope_ma_adj_batch,
            state.ope_pre_adj_batch,
            state.ope_sub_adj_batch,
            state.batch_idxes,
            norm_opes,
            norm_mas,
            norm_proc,
        )

        ope_step_batch = torch.where(
            state.ope_step_batch > state.end_ope_biases_batch,
            state.end_ope_biases_batch,
            state.ope_step_batch,
        )

        jobs_gather = ope_step_batch[..., :, None].expand(
            -1,
            -1,
            h_opes_base.size(-1),
        )[batch_idxes]

        compatible_proc = state.ope_ma_adj_batch[batch_idxes].gather(
            1,
            ope_step_batch[..., :, None]
            .expand(-1, -1, state.ope_ma_adj_batch.size(-1))[batch_idxes],
        )

        ma_eligible = ~state.mask_ma_procing_batch[batch_idxes].unsqueeze(1).expand_as(
            compatible_proc
        )

        job_eligible = ~(
            state.mask_job_procing_batch[batch_idxes]
            + state.mask_job_finish_batch[batch_idxes]
        )[:, :, None].expand_as(compatible_proc)

        eligible = job_eligible & ma_eligible & (compatible_proc == 1)

        if (~eligible).all():
            print("No eligible O-M pair!")
            return

        candidate_feats = self._build_candidate_features(
            ope_step_batch=ope_step_batch,
            raw_opes=raw_opes_for_candidates,
            raw_mas=raw_mas_for_candidates,
            raw_proc=raw_proc_for_candidates,
            compatible_mask=compatible_proc,
            batch_idxes=batch_idxes,
        )

        h_opes, h_mas, candidate_edge_emb = self._apply_candidate_aware_hgnn(
            h_opes_base,
            h_mas_base,
            candidate_feats,
            eligible,
            jobs_gather,
        )

        h_opes_pooled, _, _ = self._pool_operations(h_opes, nums_opes)
        h_mas_pooled = h_mas.mean(dim=-2)

        h_jobs = h_opes.gather(1, jobs_gather)

        h_jobs_padding = h_jobs.unsqueeze(-2).expand(
            -1,
            -1,
            state.proc_times_batch.size(-1),
            -1,
        )

        num_jobs = h_jobs.size(1)
        num_mas = h_mas.size(1)
        h_mas_padding = h_mas.unsqueeze(1).expand(-1, num_jobs, -1, -1)
        h_mas_pooled_padding = h_mas_pooled[:, None, None, :].expand(
            -1,
            num_jobs,
            num_mas,
            -1,
        )
        h_opes_pooled_padding = h_opes_pooled[:, None, None, :].expand(
            -1,
            num_jobs,
            num_mas,
            -1,
        )

        h_pooled = self._build_critic_input(h_opes, h_mas, nums_opes)
        scores = self._score_action_pairs(
            h_jobs_padding,
            h_mas_padding,
            h_opes_pooled_padding,
            h_mas_pooled_padding,
            candidate_feats,
            eligible,
            candidate_edge_emb,
        )

        action_probs = F.softmax(scores, dim=1)

        if flag_train:
            memories.ope_ma_adj.append(copy.deepcopy(state.ope_ma_adj_batch))
            memories.ope_pre_adj.append(copy.deepcopy(state.ope_pre_adj_batch))
            memories.ope_sub_adj.append(copy.deepcopy(state.ope_sub_adj_batch))
            memories.batch_idxes.append(copy.deepcopy(state.batch_idxes))
            memories.raw_opes.append(copy.deepcopy(norm_opes))
            memories.raw_mas.append(copy.deepcopy(norm_mas))
            memories.proc_time.append(copy.deepcopy(norm_proc))
            memories.nums_opes.append(copy.deepcopy(nums_opes))
            memories.jobs_gather.append(copy.deepcopy(jobs_gather))
            memories.eligible.append(copy.deepcopy(eligible))
            memories.candidate_feats.append(copy.deepcopy(candidate_feats))

        return action_probs, ope_step_batch, h_pooled

    def act(self, state, memories, dones, flag_sample=True, flag_train=True):
        action_probs, ope_step_batch, _ = self.get_action_prob(
            state,
            memories,
            flag_sample,
            flag_train=flag_train,
        )

        dist = Categorical(action_probs)

        if flag_sample:
            action_indexes = dist.sample()
        else:
            action_indexes = action_probs.argmax(dim=1)

        mas = (action_indexes / state.mask_job_finish_batch.size(1)).long()
        jobs = (action_indexes % state.mask_job_finish_batch.size(1)).long()
        opes = ope_step_batch[state.batch_idxes, jobs]

        if flag_train:
            memories.logprobs.append(dist.log_prob(action_indexes))
            memories.action_indexes.append(action_indexes)

        return torch.stack((opes, mas, jobs), dim=1).t()

    def evaluate(
        self,
        ope_ma_adj,
        ope_pre_adj,
        ope_sub_adj,
        raw_opes,
        raw_mas,
        proc_time,
        nums_opes,
        jobs_gather,
        eligible,
        action_envs,
        candidate_feats,
        flag_sample=False,
    ):
        batch_idxes = torch.arange(
            0,
            ope_ma_adj.size(-3),
            device=raw_opes.device,
        ).long()

        h_opes_base, h_mas_base = self._encode_with_hgnn(
            ope_ma_adj,
            ope_pre_adj,
            ope_sub_adj,
            batch_idxes,
            raw_opes,
            raw_mas,
            proc_time,
        )

        h_opes, h_mas, candidate_edge_emb = self._apply_candidate_aware_hgnn(
            h_opes_base,
            h_mas_base,
            candidate_feats,
            eligible,
            jobs_gather,
        )

        h_opes_pooled, _, _ = self._pool_operations(h_opes, nums_opes)
        h_mas_pooled = h_mas.mean(dim=-2)

        h_jobs = h_opes.gather(1, jobs_gather)

        h_jobs_padding = h_jobs.unsqueeze(-2).expand(
            -1,
            -1,
            proc_time.size(-1),
            -1,
        )

        num_jobs = h_jobs.size(1)
        num_mas = h_mas.size(1)
        h_mas_padding = h_mas.unsqueeze(1).expand(-1, num_jobs, -1, -1)
        h_mas_pooled_padding = h_mas_pooled[:, None, None, :].expand(
            -1,
            num_jobs,
            num_mas,
            -1,
        )
        h_opes_pooled_padding = h_opes_pooled[:, None, None, :].expand(
            -1,
            num_jobs,
            num_mas,
            -1,
        )

        h_pooled = self._build_critic_input(h_opes, h_mas, nums_opes)
        scores = self._score_action_pairs(
            h_jobs_padding,
            h_mas_padding,
            h_opes_pooled_padding,
            h_mas_pooled_padding,
            candidate_feats,
            eligible,
            candidate_edge_emb,
        )
        action_probs = F.softmax(scores, dim=1)

        state_values = self.critic(h_pooled)

        dist = Categorical(action_probs)
        action_logprobs = dist.log_prob(action_envs)
        dist_entropys = dist.entropy()

        return action_logprobs, state_values.squeeze(-1).double(), dist_entropys


class PPO:
    def __init__(self, model_paras, train_paras, num_envs=None):
        self.lr = train_paras["lr"]
        self.betas = train_paras["betas"]
        self.gamma = train_paras["gamma"]
        self.eps_clip = train_paras["eps_clip"]
        self.K_epochs = train_paras["K_epochs"]
        self.A_coeff = train_paras["A_coeff"]
        self.vf_coeff = train_paras["vf_coeff"]
        self.entropy_coeff = train_paras["entropy_coeff"]
        self.num_envs = num_envs
        self.device = model_paras["device"]

        self.policy = HGNNScheduler(model_paras).to(self.device)
        self.policy_old = copy.deepcopy(self.policy)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.lr,
            betas=self.betas,
        )

        self.MseLoss = nn.MSELoss()

    def update(self, memory, env_paras, train_paras):
        device = env_paras["device"]
        minibatch_size = train_paras["minibatch_size"]

        old_ope_ma_adj = torch.stack(memory.ope_ma_adj, dim=0).transpose(0, 1).flatten(0, 1)
        old_ope_pre_adj = torch.stack(memory.ope_pre_adj, dim=0).transpose(0, 1).flatten(0, 1)
        old_ope_sub_adj = torch.stack(memory.ope_sub_adj, dim=0).transpose(0, 1).flatten(0, 1)
        old_raw_opes = torch.stack(memory.raw_opes, dim=0).transpose(0, 1).flatten(0, 1)
        old_raw_mas = torch.stack(memory.raw_mas, dim=0).transpose(0, 1).flatten(0, 1)
        old_proc_time = torch.stack(memory.proc_time, dim=0).transpose(0, 1).flatten(0, 1)
        old_nums_opes = torch.stack(memory.nums_opes, dim=0).transpose(0, 1).flatten(0, 1)
        old_jobs_gather = torch.stack(memory.jobs_gather, dim=0).transpose(0, 1).flatten(0, 1)
        old_eligible = torch.stack(memory.eligible, dim=0).transpose(0, 1).flatten(0, 1)
        old_candidate_feats = torch.stack(memory.candidate_feats, dim=0).transpose(0, 1).flatten(0, 1)

        memory_rewards = torch.stack(memory.rewards, dim=0).transpose(0, 1)
        memory_is_terminals = torch.stack(memory.is_terminals, dim=0).transpose(0, 1)
        old_logprobs = torch.stack(memory.logprobs, dim=0).transpose(0, 1).flatten(0, 1)
        old_action_envs = torch.stack(memory.action_indexes, dim=0).transpose(0, 1).flatten(0, 1)

        rewards_envs = []
        discounted_rewards = 0

        for i in range(self.num_envs):
            rewards = []
            discounted_reward = 0

            for reward, is_terminal in zip(
                reversed(memory_rewards[i]),
                reversed(memory_is_terminals[i]),
            ):
                if is_terminal:
                    discounted_rewards += discounted_reward
                    discounted_reward = 0

                discounted_reward = reward + (self.gamma * discounted_reward)
                rewards.insert(0, discounted_reward)

            discounted_rewards += discounted_reward

            rewards = torch.tensor(rewards, dtype=torch.float64).to(device)
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
            rewards_envs.append(rewards)

        rewards_envs = torch.cat(rewards_envs)

        loss_epochs = 0
        full_batch_size = old_ope_ma_adj.size(0)

        for _ in range(self.K_epochs):
            for start_idx in range(0, full_batch_size, minibatch_size):
                end_idx = min(start_idx + minibatch_size, full_batch_size)

                if start_idx >= end_idx:
                    continue

                logprobs, state_values, dist_entropy = self.policy.evaluate(
                    old_ope_ma_adj[start_idx:end_idx, :, :],
                    old_ope_pre_adj[start_idx:end_idx, :, :],
                    old_ope_sub_adj[start_idx:end_idx, :, :],
                    old_raw_opes[start_idx:end_idx, :, :],
                    old_raw_mas[start_idx:end_idx, :, :],
                    old_proc_time[start_idx:end_idx, :, :],
                    old_nums_opes[start_idx:end_idx],
                    old_jobs_gather[start_idx:end_idx, :, :],
                    old_eligible[start_idx:end_idx, :, :],
                    old_action_envs[start_idx:end_idx],
                    old_candidate_feats[start_idx:end_idx, :, :, :],
                )

                old_logprobs_batch = old_logprobs[start_idx:end_idx].detach()
                rewards_batch = rewards_envs[start_idx:end_idx]

                ratios = torch.exp(logprobs - old_logprobs_batch)
                advantages = rewards_batch - state_values.detach()

                surr1 = ratios * advantages
                surr2 = torch.clamp(
                    ratios,
                    1 - self.eps_clip,
                    1 + self.eps_clip,
                ) * advantages

                loss = (
                    -self.A_coeff * torch.min(surr1, surr2)
                    + self.vf_coeff * self.MseLoss(state_values, rewards_batch)
                    - self.entropy_coeff * dist_entropy
                )

                loss_epochs += loss.mean().detach()

                self.optimizer.zero_grad()
                loss.mean().backward()
                self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())

        return (
            loss_epochs.item() / self.K_epochs,
            discounted_rewards.item() / (self.num_envs * train_paras["update_timestep"]),
        )
