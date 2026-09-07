import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv,SAGEConv,GINConv,GATConv
import numpy as np

from sild.utils import DummyArgs
from torch.fft import rfft,irfft,fft,ifft

from sklearn.metrics import f1_score,accuracy_score
from sild.utils import EarlyStopping, move_to, cal_metric
from sild.utils import COLLECTOR
from tqdm import tqdm,trange
from utils import *
class SpecMask(nn.Module):
    def __init__(self, hid_dim, temporature, K_len) -> None:
        super().__init__()
        self.K_len = K_len
        self.node_spec_map = nn.Sequential(nn.Linear(self.K_len * hid_dim * 2, hid_dim *2), nn.ReLU(), nn.Linear(hid_dim*2, self.K_len))
        self.temporature = temporature
        self.K_len = K_len 
        self.hid_dim = hid_dim
        self.spec_lin = nn.Sequential(
            nn.Linear(K_len * hid_dim * 2, K_len), 
            nn.ReLU(),
            nn.Linear(K_len, hid_dim) 
            )
        
    def forward(self, specs):
        spec_real, spec_imag = specs.real, specs.imag
        spec_real_imag = torch.stack([spec_real,spec_imag],dim=-1)
        node_choice = self.node_spec_map(spec_real_imag.view(-1, self.K_len * self.hid_dim *2))
        
        cmask_ = torch.sigmoid( node_choice / self.temporature)
        smask_ = torch.sigmoid( - node_choice / self.temporature)
        if len(COLLECTOR.cache.get('cmask0',[])) == len(COLLECTOR.cache.get('loss',[])):
            COLLECTOR.add('cmask0', seq2str(cmask_[0].detach().cpu().numpy()))
            COLLECTOR.add('smask0', seq2str(smask_[0].detach().cpu().numpy()))
            
        cmask = cmask_.unsqueeze(-1).expand_as(spec_imag)
        smask = smask_.unsqueeze(-1).expand_as(spec_imag)
        
        c_spec_real = spec_real * cmask
        c_spec_imag = spec_imag * cmask
        
        s_spec_real = spec_real * smask
        s_spec_imag = spec_imag * smask

        c_spec = torch.cat([c_spec_real, c_spec_imag], dim =-1).flatten(-2,-1)
        s_spec = torch.cat([s_spec_real, s_spec_imag], dim =-1).flatten(-2,-1)
        
        c_spec = self.spec_lin(c_spec)
        s_spec = self.spec_lin(s_spec)
        
        return c_spec, s_spec
    
class DistributionAwareIntervention(nn.Module):
    """Distribution-aware intervention mechanism (Module 3, Sec. 4.3 of the paper).

    (i) Invariant/variant pattern extraction: the MoE node embeddings Z
    (from Modules 1 & 2) are projected into the spectral domain by FFT, where
    disentangled invariant/variant spectrum masks (m_I, m_V) are learned to
    obtain the invariant patterns Z_I and the variant patterns Z_V (Eq. 8-9).
    (ii) Distribution-aware intervention: each node is intervened upon by the
    variant pattern of a sampled node u unless they share the same dominant
    expert (Eq. 10), i.e., nodes are intervened upon by others from different
    distributions, yielding the invariance loss L_inv (Eq. 11-12).
    """

    def __init__(self, args, hid_dim, K_len, spec_len):
        super().__init__()
        self.args = args
        self.spec_len = spec_len
        self.ctype = args.ctype
        if args.spec_filt == "mask":
            self.spec_filt = SpecMask(hid_dim, args.temporature, K_len)
        else:
            raise NotImplementedError()

    def extract_patterns(self, z):
        """Extract the invariant/variant patterns (Eq. 8-9) from the MoE node
        embeddings z: [T, N, d] -> ([N, d], [N, d])."""
        if not self.args.use_filt:
            return [z[-1],z[-1]]
        z = torch.permute(z,(1,0,2))
        specs = rfft(z, n = self.spec_len, norm = "ortho", dim = 1)
        
        c_spec, s_spec = self.spec_filt(specs)
        
        out = [c_spec, s_spec]
        return out

    def invariance_loss(self, cy, sy, node_labels, dominant_experts, intervention_times):
        """Invariance loss L_inv with distribution-aware interventions
        (Eq. 11-12), vectorized over the sampled interventions: nodes sharing
        the dominant expert (Eq. 10) with a sampled node u keep their
        prediction, the others are intervened with u's variant pattern."""
        select = torch.randperm(len(sy), device=sy.device)[:intervention_times]
        alls = torch.sigmoid(sy).detach()[select].unsqueeze(1)

        mask = (dominant_experts.unsqueeze(0) == dominant_experts[select].unsqueeze(1))
        mask = mask.unsqueeze(-1)

        cy_expand = cy.unsqueeze(0)

        scaled = alls * cy_expand

        conf = torch.where(mask, cy_expand, scaled)  
            
        I,N,C = conf.shape
        alle = node_labels.expand(intervention_times,node_labels.shape[0])
        crit = torch.nn.CrossEntropyLoss(reduction='none') 
        env_loss = crit(conf.reshape(I*N,C),alle.reshape(I*N))
        env_loss = env_loss.view(intervention_times,sy.shape[0]).mean(dim=-1)
        env_mean = env_loss.mean()
        env_var = torch.var(env_loss*intervention_times)
        COLLECTOR.add(key = 'intervene_mean', value = env_mean.item())
        COLLECTOR.add(key = 'intervene_var', value = env_var.item())
        return env_mean + env_var

class SGCNNet(torch.nn.Module):
    def __init__(self, args, data):
        super(SGCNNet, self).__init__()
        in_dim = args.nfeat
        hid_dim = 2 * args.nhid
        out_dim = 2 * args.nhid
        num_layers = args.n_layers
        time_length = args.length
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.time_length = time_length 
        self.spec_len = time_length
        self.K_len = 1 + self.spec_len//2
        self.args = args
        
        x = data['x']
        self.x = [x for _ in range(self.time_length)] if len(x.shape) <= 2 else x
        
        if args.backbone in 'GCN GIN GAT'.split():
            args.static_conv = args.backbone
            self.backbone = SpaSeqNet(args)
        else:
            raise NotImplementedError()
        
        self.intervention = DistributionAwareIntervention(args, hid_dim, self.K_len, self.spec_len)

        self.cs_decoder = self.backbone.cs_decoder
        self.ss_decoder = self.backbone.ss_decoder
        
        self.ctype = args.ctype
        
        experts_params = list(self.backbone.static.experts.parameters())

        params_to_opt = [ param for param in self.parameters() if id(param) not in [id(p) for p in experts_params] ]

        self.optim = torch.optim.Adam([
            {'params': params_to_opt, 'lr': args.lr},
            {'params': experts_params, 'lr': args.moe_lr},
            ], weight_decay=args.weight_decay
        )
    
    def cal_loss(self, zs, data, bal_loss, cosloss, weights_list):
        cs, ss = zs
        ss = ss.detach()
        args = self.args
        device = args.device
        intervention_times, la = args.intervene_times, args.intervene_lambda
        optimizer = self.optim
        beta = args.beta
        alpha = args.alpha
        
        
        
        def cal_y(embeddings, decoder, node_mask):
            pred = decoder(embeddings)[node_mask]
            return pred

        node_mask = data['train_mask']
        node_labels = data['y'][node_mask].squeeze().to(args.device)
        max_index = torch.argmax(weights_list[-1], dim = 1)[node_mask]
        criterion = torch.nn.CrossEntropyLoss()
        cy = cal_y(cs, self.cs_decoder, node_mask)
        sy = cal_y(ss, self.ss_decoder, node_mask)

        conf_loss = criterion(sy, node_labels)
        COLLECTOR.add(key = 'conf_loss', value = conf_loss.item())
        causal_loss = criterion(cy, node_labels)
        COLLECTOR.add(key = 'causal_loss', value = causal_loss.item())

        if intervention_times > 0 and la > 0:    
            penalty = la * self.intervention.invariance_loss(cy, sy, node_labels, max_index, intervention_times)
        else:
            penalty = torch.tensor(0).to(device)

        loss = causal_loss + penalty + alpha * bal_loss + beta * cosloss

        COLLECTOR.add(key = 'penalty', value = penalty.item())

        loss = loss + conf_loss
        
        return loss
    
    def get_final_emb(self, edge_list):
        x_list, weights_list, bal_loss, cosloss = self.backbone(edge_list, self.x[:len(edge_list)])
        x_list = torch.stack(x_list, dim=0)
        cz, sz = self.intervention.extract_patterns(x_list)
        return cz, sz, bal_loss, cosloss, weights_list
        
    def train_epoch(self, data):
        self.train()
        
        cz, sz, bal_loss, coslos,weights_list = self.get_final_emb(data['edge_index'])
        loss = self.cal_loss([cz,sz], data, bal_loss, coslos,weights_list)
        
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        
        return loss.item()
    
    def test_epoch(self, data):
        model = self
        model.eval()
        
        cz, sz, bal_loss, coslos,_= self.get_final_emb(data['edge_index'])
        pred = self.cs_decoder(cz)
        pred = pred.argmax(dim=-1).squeeze()
        target = data["y"].squeeze()
        
        auc_list = []
        for mode in "train val test".split(): 
            node_mask = data[f'{mode}_mask']
            p = pred[node_mask]
            t = target[node_mask]
            auc = cal_metric(p, t, self.args)
            auc_list.append(auc)
        train, val, test = auc_list
        COLLECTOR.add(key = 'auc_list', value = auc_list)
        return train, val, test
    


