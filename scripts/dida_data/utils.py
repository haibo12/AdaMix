import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv,SAGEConv,GINConv,GATConv,GraphConv,SAGEConv, global_mean_pool, global_max_pool, GATv2Conv
import numpy as np
from torch_geometric.utils import add_self_loops
from router import PrototypeGuidedRouting



class MultiplyPredictor(torch.nn.Module):
    def __init__(self):
        super(MultiplyPredictor, self).__init__()
    def forward(self, z, e):
        x_i = z[e[0]]
        x_j = z[e[1]]
        x = (x_i * x_j).sum(dim=1)
        return torch.sigmoid(x)
    
class SpatioTemporalDistributionDetector(nn.Module):
    """Spatio-temporal distribution detector (Module 1, Sec. 4.2 of the paper).

    Infers the evolving distribution shift of every node by jointly leveraging
    the current snapshot and the historical information stored in the memory
    bank:
      * the Router GNN (GNN_r) encodes the current snapshot into the
        node-level routing vector R^t (Eq. 5), taking the memory-augmented
        feature \tilde{x}^t = Linear([x^t || m^{t-1}]) as input (Eq. 6);
      * the memory bank M = {m_v} accumulates historical distributional
        information through a gate-controlled update with the MoE node
        embedding (Eq. 7).
    """

    def __init__(self, router, router_norms, router_input_proj, gate_proj, hidden_dim):
        super().__init__()
        self.router = router
        self.router_norms = router_norms
        self.router_input_proj = router_input_proj
        self.gate_proj = gate_proj
        self.hidden_dim = hidden_dim
        self.memory = None

    def compute_routing_vector(self, x, edge_index, time_step):
        """Routing vector R^t of all nodes from snapshot and memory (Eq. 5-6)."""
        N = x.size(0)
        if time_step == 0:
            self.memory = torch.zeros((N, self.hidden_dim), device=x.device)
        router_input = torch.cat([x, self.memory], dim=-1)
        router_input = self.router_input_proj(router_input)
        router_x = router_input
        for i, conv in enumerate(self.router):
            router_x = conv(router_x, edge_index)
            if i < len(self.router) - 1:
                router_x = self.router_norms[i](router_x)
                router_x = F.relu(router_x)
        return router_x

    def update_memory(self, z):
        """Gate-controlled memory update with the MoE embedding (Eq. 7)."""
        gate = torch.sigmoid(self.gate_proj(torch.cat([z, self.memory], dim=-1)))
        self.memory = gate * z + (1 - gate) * self.memory


class PrototypeGuidedDisentangledExperts(nn.Module):
    """Prototype-guided disentangled experts (Module 2, Sec. 4.1 of the paper).

    K architecture experts {GNN_k} (e.g., GAT / GCN / GIN / GATv2) encode the
    input snapshot independently (Eq. 1). The routing vector R^t from Module 1
    is matched against the disentangled prototypes {p_k} to obtain the expert
    weights alpha (Eq. 3), and the expert outputs are aggregated into the MoE
    node embedding z^t_v = sum_k alpha^t_{v,k} h^t_{v,k} (Eq. 4).
    """

    def __init__(self, expert_types, experts, norms, prototype_routing):
        super().__init__()
        self.expert_types = expert_types
        self.n_experts = len(expert_types)
        self.experts = experts
        self.norms = norms
        self.prototype_routing = prototype_routing

    def forward(self, x, edge_index, routing_vector):
        weights, disentangle_loss = self.prototype_routing(routing_vector)
        expert_outputs = []
        for expert_layers, norm_layers in zip(self.experts, self.norms):
            h = self._forward_expert(x, edge_index, expert_layers, norm_layers)
            expert_outputs.append(h.unsqueeze(-1))
        embs = torch.cat(expert_outputs, dim=-1)
        w = weights.unsqueeze(1)
        fused = torch.bmm(w, embs.transpose(1, 2)).squeeze(1)
        bal_loss = self.cv_squared(weights.sum(0))
        return fused, weights, disentangle_loss, bal_loss

    def _forward_expert(self, x, edge_index, layers, norms):
        for i, conv in enumerate(layers):
            x = conv(x, edge_index)
            if i < len(layers) - 1:
                x = norms[i](x)
                x = F.relu(x)
        return x

    def cv_squared(self, x):
        """The squared coefficient of variation of a sample.
        Useful as a loss to encourage a positive distribution to be more uniform.
        Epsilons added for numerical stability.
        Returns 0 for an empty Tensor.
        Args:
        x: a `Tensor`.
        Returns:
        a `Scalar`.
        """
        eps = 1e-10

        return x.float().var() / (x.float().mean()**2 + eps)


class StaticNet(nn.Module):
    """AdaMix snapshot encoder: composes Module 1 (spatio-temporal distribution
    detector) and Module 2 (prototype-guided disentangled experts) to produce
    the MoE node embeddings Z^t of one snapshot (Fig. 3 of the paper)."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.input_dim = args.nfeat
        self.hidden_dim = 2 * args.nhid
        self.output_dim = 2 * args.nhid
        self.n_layers = args.n_layers
        self.n_heads = args.heads
        self.norm = args.norm
        self.dropout = args.dropout

        self.expert_types = ["GAT","GCN","GIN","GATv2"]
        self.n_experts = len(self.expert_types)

        experts = nn.ModuleList()
        norms = nn.ModuleList()
        for expert_type in self.expert_types:
            layers = nn.ModuleList()
            norm_layers = nn.ModuleList()
            for i in range(self.n_layers):
                in_dim = self.input_dim if i == 0 else self.hidden_dim
                layers.append(self._create_conv(in_dim, self.hidden_dim, expert_type))
                if i != self.n_layers - 1:
                    norm_layers.append(self._create_norm())
            experts.append(layers)
            norms.append(norm_layers)

        router = nn.ModuleList()
        router_norms = nn.ModuleList()
        for i in range(self.n_layers):
            in_dim = self.input_dim if i == 0 else self.hidden_dim
            router.append(self._create_conv(in_dim, self.hidden_dim, "GAT"))
            if i != self.n_layers - 1:
                router_norms.append(self._create_norm())

        router_input_proj = nn.Linear(self.input_dim + self.output_dim, self.input_dim)

        prototype_routing = PrototypeGuidedRouting(self.args, self.n_experts)

        gate_proj = nn.Linear(self.hidden_dim * 2, self.hidden_dim)

        self.distribution_detector = SpatioTemporalDistributionDetector(
            router, router_norms, router_input_proj, gate_proj, self.hidden_dim)
        self.disentangled_experts = PrototypeGuidedDisentangledExperts(
            self.expert_types, experts, norms, prototype_routing)

    @property
    def experts(self):
        """Direct handle to the architecture experts of Module 2 (e.g., for
        grouping them into the optimizer's expert parameter group)."""
        return self.disentangled_experts.experts

    def _create_conv(self, in_dim, out_dim, conv_type):
        if conv_type == "GCN":
            return GCNConv(in_dim, out_dim)
        elif conv_type == "GIN":
            return GINConv(nn=nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim)
            ))
        elif conv_type == "GAT":
            return GATConv(in_dim, out_dim, heads=self.n_heads, dropout=self.dropout, concat=False)
        elif conv_type == "GATv2":
            return GATv2Conv(in_dim, out_dim, heads=self.n_heads, dropout=self.dropout, concat=False)
        elif conv_type == "SAGE":
            return SAGEConv(in_dim, out_dim, normalize=True)
        elif conv_type == "GraphConv":
            return GraphConv(in_dim, out_dim)
        else:
            raise NotImplementedError(f"Unknown conv type: {conv_type}")

    def _create_norm(self):
        if self.norm == 0:
            return nn.Identity()
        elif self.norm == 1:
            return nn.LayerNorm(self.hidden_dim)
        elif self.norm == 2:
            return nn.BatchNorm1d(self.hidden_dim)
        else:
            raise NotImplementedError(f"Unknown norm type: {self.norm}")

    def forward(self, edge_index, x, time_step, weights_or_labels=None, hard=False):
        routing_vector = self.distribution_detector.compute_routing_vector(x, edge_index, time_step)
        fused, weights, disentangle_loss, bal_loss = self.disentangled_experts(x, edge_index, routing_vector)
        self.distribution_detector.update_memory(fused)
        return fused, bal_loss, disentangle_loss, weights

from sild.utils import DummyArgs
class SpaSeqNet(torch.nn.Module):
    def __init__(self, args):
        super(SpaSeqNet, self).__init__()
        self.static = StaticNet(DummyArgs(nfeat = args.nfeat, nhid = args.nhid, n_layers = args.n_layers, heads = args.heads, model = args.static_conv, norm = args.norm, dropout = args.dropout, router_temp = args.router_temp))
        hid_dim = args.nhid * 2
        self.cs_decoder = MultiplyPredictor()
        self.ss_decoder = LinkPredictor(2*hid_dim,hid_dim,1,1,0) if args.learns else MultiplyPredictor()
        
    def forward(self, edge_index_list, x_list):
        time_len = len(edge_index_list)

        x_and_bal_loss= [self.static(edge_index_list[i], x_list[i], i) for i in range(time_len)]

        x_list = [x[0] for x in x_and_bal_loss]

        bal_loss = torch.stack([x[1] for x in x_and_bal_loss], dim=0).mean()

        cosloss = torch.stack([x[2] for x in x_and_bal_loss], dim=0).mean()
        
        weights_list = [x[3] for x in x_and_bal_loss]

        return x_list, weights_list, bal_loss,cosloss

from torch_geometric.utils import negative_sampling
from DIDA.utils.mutils import bi_negative_sampling
def seq2str(xs):
    xs = [round(float(x),4) for x in xs]
    return xs
def get_edges(pos_edge_index, args):
    device = args.device
    if args.dataset == 'yelp':
        neg_edge_index = bi_negative_sampling(pos_edge_index,
                                                args.num_nodes,
                                                args.shift,
                                                num_neg_samples=int(pos_edge_index.size(1) * args.sampling_times)
                                                )
    else:
        neg_edge_index = negative_sampling(
            pos_edge_index,
            num_neg_samples=int(pos_edge_index.size(1) *args.sampling_times) )
    edges = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
    pos_y = torch.ones(pos_edge_index.size(1)).to(device)
    neg_y = torch.zeros(neg_edge_index.size(1)).to(device)
    edge_label = torch.cat([pos_y, neg_y], dim=0)
    return edges, edge_label

def get_edges_all(edge_list, args):
    edges_all = []
    edge_label_all = []
    for e in edge_list:
        edges, edge_label = get_edges(e, args)
        edges_all.append(edges)
        edge_label_all.append(edge_label)
    edge_label_all = torch.cat(edge_label_all, dim = 0)
    return edges_all, edge_label_all


import math
class RelTemporalEncoding(nn.Module):
    '''
        Implement the Temporal Encoding (Sinusoid) function.
    '''

    def __init__(self, n_hid, max_len=50, dropout=0.2):
        super(RelTemporalEncoding, self).__init__()
        position = torch.arange(0., max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, n_hid, 2) *
                             -(math.log(10000.0) / n_hid))
        emb = nn.Embedding(max_len, n_hid)
        emb.weight.data[:, 0::2] = torch.sin(position * div_term) / math.sqrt(n_hid)
        emb.weight.data[:, 1::2] = torch.cos(position * div_term) / math.sqrt(n_hid)
        emb.requires_grad = False
        self.emb = emb
        self.lin = nn.Linear(n_hid, n_hid)

    def forward(self, x, T):
        t = torch.arange(T).to(x.device)
        enc = self.lin(self.emb(t))
        enc = enc.expand_as(x)
        return x + enc
    
class PositionalEncoding(nn.Module):
    def __init__(self, n_hid, max_len=100, dropout=0.2):
        super(PositionalEncoding, self).__init__()
        self.emb = nn.Embedding(max_len, n_hid)
        
    def forward(self, x, T):
        t = torch.arange(T).to(x.device)
        enc = self.emb(t)
        enc = enc.expand_as(x)
        return x + enc
        

class SpecAttentionLayer(nn.Module):
    def __init__(self, 
                input_dim, 
                n_heads, 
                attn_drop, 
                residual,
                use_RTE = True,
                temporature = 1,
                norm = True,
                spec_res = True
                ):
        super(SpecAttentionLayer, self).__init__()
        self.n_heads = n_heads
        self.residual = residual
        self.temporature = temporature
        self.norm = norm
        self.input_dim = input_dim
        self.spec_res = spec_res

        hid_dim = input_dim*2
        self.update_norm = nn.LayerNorm(hid_dim)
        self.ffn_mlp = nn.Sequential(nn.Linear(hid_dim, 2*hid_dim), nn.GELU(), nn.Linear(2*hid_dim, hid_dim))

        self.tenc = PositionalEncoding(hid_dim)
        self.use_RTE = use_RTE
        
        self.Q_embedding_weights = nn.Parameter(torch.Tensor(hid_dim, hid_dim))
        self.K_embedding_weights = nn.Parameter(torch.Tensor(hid_dim, hid_dim))
        self.V_embedding_weights = nn.Parameter(torch.Tensor(hid_dim, hid_dim))

        self.xavier_init()

    def forward(self, inputs):
        """In:  attn_outputs (of StructuralAttentionLayer at each snapshot):= [N, T, F]"""
        input_dim = self.input_dim
        time_length = inputs.shape[1]
        
        temporal_inputs = torch.cat([inputs.real, inputs.imag],dim=-1)
        if self.use_RTE:
            temporal_inputs = self.tenc(temporal_inputs, time_length)
        q = torch.tensordot(temporal_inputs, self.Q_embedding_weights, dims=([2],[0]))
        k = torch.tensordot(temporal_inputs, self.K_embedding_weights, dims=([2],[0]))
        v = temporal_inputs
        
        outputs = torch.matmul(q, k.permute(0,2,1))
        outputs = outputs / (time_length ** 0.5)
        
        cau_att = F.softmax(outputs/self.temporature, dim=2)
        spu_att = F.softmax(-outputs/self.temporature, dim=2)
        
        cau_out = torch.matmul(cau_att, v)
        spu_out = torch.matmul(spu_att, v)
        
        if self.spec_res:
            cau_out = cau_out + v
        
        cau_out = torch.complex(cau_out[...,:input_dim], cau_out[...,input_dim:])
        spu_out = torch.complex(spu_out[...,:input_dim], spu_out[...,input_dim:])
        
        return cau_out, spu_out

    def xavier_init(self):
        nn.init.xavier_uniform_(self.Q_embedding_weights)
        nn.init.xavier_uniform_(self.K_embedding_weights)
        nn.init.xavier_uniform_(self.V_embedding_weights)

class TemporalAttentionLayer(nn.Module):
    def __init__(self, 
                input_dim, 
                n_heads, 
                attn_drop, 
                residual,
                use_RTE = True,
                only_last = True
                ):
        super(TemporalAttentionLayer, self).__init__()
        self.n_heads = n_heads
        self.residual = residual

        self.tenc = RelTemporalEncoding(input_dim)
        self.use_RTE = use_RTE
        self.only_last = only_last
        self.Q_embedding_weights = nn.Parameter(torch.Tensor(input_dim, input_dim))
        self.K_embedding_weights = nn.Parameter(torch.Tensor(input_dim, input_dim))
        self.V_embedding_weights = nn.Parameter(torch.Tensor(input_dim, input_dim))
        self.lin = nn.Linear(input_dim, input_dim, bias=True)
        self.attn_dp = nn.Dropout(attn_drop)
        self.xavier_init()

    def forward(self, inputs):
        """In:  attn_outputs (of StructuralAttentionLayer at each snapshot):= [N, T, F]"""
        temporal_inputs = inputs
        time_length = inputs.shape[1]
        if self.use_RTE:
            temporal_inputs = self.tenc(temporal_inputs, time_length) 
        q = torch.tensordot(temporal_inputs if not self.only_last else temporal_inputs[:, [-1], :], self.Q_embedding_weights, dims=([2],[0]))
        k = torch.tensordot(temporal_inputs, self.K_embedding_weights, dims=([2],[0]))
        v = torch.tensordot(temporal_inputs, self.V_embedding_weights, dims=([2],[0]))
            
        split_size = int(q.shape[-1]/self.n_heads)
        q_ = torch.cat(torch.split(q, split_size_or_sections=split_size, dim=2), dim=0)
        k_ = torch.cat(torch.split(k, split_size_or_sections=split_size, dim=2), dim=0)
        v_ = torch.cat(torch.split(v, split_size_or_sections=split_size, dim=2), dim=0)
        
        outputs = torch.matmul(q_, k_.permute(0,2,1))
        outputs = outputs / (time_length ** 0.5)
        outputs = F.softmax(outputs, dim=2)

        if self.training:
            outputs = self.attn_dp(outputs)
        outputs = torch.matmul(outputs, v_)
        outputs = torch.cat(torch.split(outputs, split_size_or_sections=int(outputs.shape[0]/self.n_heads), dim=0), dim=2)
        
        outputs = self.feedforward(outputs)
        if self.residual:
            outputs = outputs + temporal_inputs if not self.only_last else outputs + temporal_inputs[:, [-1], :]
        return outputs

    def feedforward(self, inputs):
        outputs = F.relu(self.lin(inputs))
        return outputs + inputs

    def xavier_init(self):
        nn.init.xavier_uniform_(self.Q_embedding_weights)
        nn.init.xavier_uniform_(self.K_embedding_weights)
        nn.init.xavier_uniform_(self.V_embedding_weights)
        
def prepare(data, t):
    edge_index = data['edge_index_list'][t]
    pos_index = data['pedges'][t]
    neg_index = data['nedges'][t]
    return edge_index, pos_index, neg_index

def is_empty_edges(edges):
    return edges.shape[1]==0

from sild.utils import setup_seed
from sild.utils import EarlyStopping, move_to, cal_metric
from sild.utils import COLLECTOR
from tqdm import tqdm,trange

class Trainer:
    def __init__(self, model, data, args):
        setup_seed(args.seed)
        self.model = model 
        self.earlystop = EarlyStopping('val_auc', mode="max", patience = args.patience)
        self.device = args.device
        self.metric = args.metric
        self.data = data
        self.args = args
        
    def train(self, data,*args,**kwargs):
        return self.model.train_epoch(data,*args,**kwargs)

    @torch.no_grad()
    def test(self, data,*args,**kwargs):
        return self.model.test_epoch(data,*args,**kwargs)
    
    def train_till_end(self, disable_progress = False):
        earlystop = self.earlystop
        with tqdm(range(self.args.max_epoch), disable=disable_progress) as bar:
            for epoch in bar:
                loss = self.train(self.data['train'], epoch = epoch)
                train_auc,val_auc,test_auc = self.test(self.data['train'],type = 'train')
                test_train_auc,test_val_auc,test_test_auc = self.test(self.data['test'], type = 'test')
                metrics = dict(zip('epoch,loss,train_auc,val_auc,test_auc,test_train_auc,test_val_auc,test_test_auc'.split(','),[epoch,loss,train_auc,val_auc,test_auc,test_train_auc,test_val_auc,test_test_auc]))
                bar_metrics = {m: metrics[m] for m in 'train_auc val_auc test_auc'.split()} 
                bar.set_postfix(**bar_metrics)
                for k,v in metrics.items():
                    COLLECTOR.add(key=f'{k}',value=v)
                if earlystop.step(**metrics) and epoch >= self.args.min_epoch:
                    break 
        best_metrics = earlystop.best_metrics
        for k,v in best_metrics.items():
            COLLECTOR.add(key=f'best_{k}',value=v)
        return best_metrics
    
class LinkPredictor(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 dropout):
        super(LinkPredictor, self).__init__()

        self.lins = torch.nn.ModuleList()
        self.lins.append(torch.nn.Linear(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
        self.lins.append(torch.nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()

    def forward(self, z, e):
        x_i = z[e[0]]
        x_j = z[e[1]]
        x = torch.concat([x_i, x_j], dim=1)
        for lin in self.lins[:-1]:
            x = lin(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return torch.sigmoid(x).squeeze()
    
    