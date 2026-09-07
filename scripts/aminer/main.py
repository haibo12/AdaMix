import os as _os, sys as _sys
_os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_os.path.join(_here, "..", ".."), _os.path.join(_here, "..", "..", "DIDA")):
    _p = _os.path.abspath(_p)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from config import get_args
import warnings
from sild.utils import COLLECTOR
from sild.utils import setup_seed, get_arg_dict, move_to
from sild.utils import load_synthetic_data
import os
import json
from os import path as osp
import torch
warnings.simplefilter("ignore")

import torch.backends.cudnn as _cudnn
if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) >= (2, 1):
    torch.use_deterministic_algorithms(True)
    _cudnn.deterministic = True
    _cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

args = get_args()
setup_seed(args.seed)
args.dataset = 'aminer'
args.testlength = 3
args.vallength = 3
args.length = 17
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.abspath(f'{CUR_DIR}/../../data/Aminer/processed_data_128.pt')
data = torch.load(data_file)
args.nfeat = data['x'].shape[1]
args.num_nodes = len(data['x'])
args.num_classes = max(data['y']).item() + 1
print(f'Loading dataset {args.dataset}')
data = move_to(data, args.device)

log_dir = args.log_dir
info_dict = get_arg_dict(args)
json.dump(info_dict,open(os.path.join(log_dir,'args.json'),'w'),indent=2)
print(args)

from model import SGCNNet, Trainer
model = SGCNNet(args, data).to(args.device)
trainer = Trainer(model, data, args)
results = trainer.train_till_end(data)

measure_dict=results
info_dict.update(measure_dict)
json.dump(info_dict, open(osp.join(log_dir, 'info.json'), 'w'))
COLLECTOR.add_GPU_MEM(args.device, id=False)
COLLECTOR.save_all_time()
COLLECTOR.save(os.path.join(log_dir,'collector.json'))

