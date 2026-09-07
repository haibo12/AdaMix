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
            nn.Linear(K_len * hid_dim * 2, hid_dim * 2), 
            nn.ReLU(),
            nn.Linear(hid_dim * 2, hid_dim) 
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
        self.post_gnn = args.post_gnn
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
        
        if self.post_gnn:
            c_spec = self.nodeconv(c_spec)
            s_spec = self.nodeconv(s_spec)
            
        out = [c_spec, s_spec]
        return out

    def invariance_loss(self, cy, sy, node_labels, dominant_experts, intervention_times):
        """Invariance loss L_inv with distribution-aware interventions
        (Eq. 11-12): cy/sy are the predictions from the invariant/variant
        patterns; dominant_experts holds the dominant expert (Eq. 10) of each
        node, so that nodes are intervened upon by nodes whose dominant expert
        differs, i.e., by nodes from different distributions."""
        criterion = torch.nn.CrossEntropyLoss()
        device = self.args.device
        env_loss = torch.tensor([]).to(device)
        for i in range(intervention_times):
            s1 = np.random.randint(len(sy))
            s = torch.sigmoid(sy[s1]).detach()
            conf = torch.where((dominant_experts == dominant_experts[s1]).unsqueeze(1), cy, s * cy )
            env_loss = torch.cat([env_loss, criterion(conf, node_labels).unsqueeze(0)])
        env_mean = env_loss.mean()
        env_var = torch.var(env_loss * intervention_times)
        COLLECTOR.add('env_mean', env_mean.item())
        COLLECTOR.add('env_var', env_var.item())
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
        self.len_train = self.time_length - args.testlength - args.vallength
        self.len_val = args.vallength
        self.len_test = args.testlength
        self.len = time_length
        
        x = data['x']
        self.x = [x for _ in range(self.time_length)] if len(x.shape) <= 2 else x
        
        if args.backbone in 'GCN GIN GAT'.split():
            args.static_conv = args.backbone
            self.backbone = SpaSeqNetLast(args)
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
    
    def cal_loss(self, zs, data,bal_loss, cosloss, weights_list):
        cs, ss = zs
        ss = ss.detach()
        args = self.args
        device = args.device
        intervention_times, la = args.intervene_times, args.intervene_lambda
        optimizer = self.optim
        beta = args.beta
        alpha = args.alpha
        len_train = self.len_train
        
        def cal_y(embeddings, decoder, node_masks):
            preds = torch.tensor([]).to(device)
            for t in range(self.len_train):
                z = embeddings[t]
                mask = node_masks[t]
                pred = decoder(z)[mask]
                preds = torch.cat([preds, pred])
            return preds

        node_masks = data['node_masks']
        node_labels = torch.LongTensor([]).to(device)
        weights_all = torch.tensor([]).to(device)
        for t in range(len_train):
            weights = weights_list[t]
            mask = node_masks[t]
            weights_node = weights[mask]
            weights_all = torch.cat([weights_all, weights_node])
            
        for t in range(self.len_train):
            label = data['y'][node_masks[t]].squeeze().to(args.device)
            node_labels = torch.cat([node_labels, label])
            
        criterion = torch.nn.CrossEntropyLoss()
        cy = cal_y(cs, self.cs_decoder, node_masks)
        sy = cal_y(ss, self.ss_decoder, node_masks)

        conf_loss = criterion(sy, node_labels)
        COLLECTOR.add(key = 'conf_loss', value = conf_loss.item())
        causal_loss = criterion(cy, node_labels)
        COLLECTOR.add(key = 'causal_loss', value = causal_loss.item())

        max_index = torch.argmax(weights_all, dim = 1)
                
        if self.args.intervene_times <= 0 or self.args.intervene_lambda <= 0:
            loss = causal_loss
        else:            
            penalty = self.intervention.invariance_loss(cy, sy, node_labels, max_index, intervention_times)
            loss = causal_loss + la * penalty + alpha * bal_loss + beta * cosloss
            
        loss = loss + conf_loss
    
        return loss
    
    def get_final_emb(self, edge_list):
        cs, ss = [], []
        for t in range(len(edge_list)):
            e = edge_list[:t+1]
            x = self.x[:t+1]
            
            x_list, weights_list, bal_loss, cosloss = self.backbone(e, x)
            cz, sz = self.intervention.extract_patterns(x_list)
            cs.append(cz)
            ss.append(sz)
        cs = torch.stack(cs, dim = 0)
        ss = torch.stack(ss, dim = 0)
        return cs, ss, bal_loss, cosloss,weights_list
        
    def train_epoch(self, data):
        self.train()
        
        cz, sz, bal_loss,cosloss,weights_list = self.get_final_emb(data['edge_index'][:self.len_train])
        loss = self.cal_loss([cz,sz], data,bal_loss,cosloss, weights_list)
        
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        
        return loss.item()
    @torch.no_grad()
    def test_epoch(self, data):
        model = self
        model.eval()
        
        cz, sz, bal_loss,cosloss, weights_list = self.get_final_emb(data['edge_index'])
        node0_list = []
        node1_list = []
        node2_list = []

        for w in weights_list:
            node0_list.append([round(float(x), 4) for x in w[0]])
            node1_list.append([round(float(x), 4) for x in w[1]])
            node2_list.append([round(float(x), 4) for x in w[2]])
        
        COLLECTOR.add(key = 'node0_list', value = node0_list)
        COLLECTOR.add(key = 'node1_list', value = node1_list)
        COLLECTOR.add(key = 'node2_list', value = node2_list)
        
        embeddings = cz
        
        auc_list = []
        for t in range(self.len):
            node_mask = data['node_masks'][t]
            preds = model.cs_decoder(embeddings[t])
            preds = preds[node_mask]
            preds = preds.argmax(dim=-1).squeeze()
            
            target = data['y'][node_mask].squeeze()
            auc = cal_metric(preds, target, self.args)
            auc_list.append(auc)
        train = np.mean(auc_list[:self.len_train])
        val = np.mean(auc_list[self.len_train:self.len_train + self.len_val])
        test = np.mean(auc_list[self.len_train + self.len_val:])
        
        COLLECTOR.add(key = 'auc_list', value = auc_list)
        
        return train, val, test,node0_list,node1_list,node2_list
    


