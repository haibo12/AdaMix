import torch
import torch.nn as nn
import torch.nn.functional as F

class PrototypeGuidedRouting(nn.Module):
    """Prototype-guided routing of the *Prototype-guided Disentangled Experts*
    module (Module 2, Sec. 4.1 of the AdaMix paper).

    It maintains the learnable prototypes {p_k}, one per architecture expert,
    where each prototype captures a distinct factor of variation of the data
    distribution. Given the routing vector R^t produced by the
    spatio-temporal distribution detector (Module 1), it computes:
      * the expert weights alpha^t_{v,k} by similarity matching between the
        routing vector r^t_v and the prototypes (Eq. 3);
      * the prototype disentanglement loss L_dis, i.e., the sum of pairwise
        cosine similarities among prototypes, whose minimization keeps the
        prototypes (and hence the experts) mutually disentangled (Eq. 2).
    """

    def __init__(self, args, num_experts):
        super().__init__()
        self.args = args
        self.prototypes = nn.Embedding(num_experts, 2 * args.nhid)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, routing_vector):
        p = self.prototypes.weight
        p = p / p.norm(2, dim=-1, keepdim=True)
        disentangle_loss = (p @ p.t()).sum()
        alpha = routing_vector @ p.t()
        alpha = alpha / self.args.router_temp
        alpha = F.softmax(alpha, dim=1)
        alpha = alpha * (alpha > 1/6)
        alpha = alpha / alpha.sum(dim=1, keepdim=True)
        return alpha, disentangle_loss
