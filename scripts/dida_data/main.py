import os as _os, sys as _sys
_os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_os.path.join(_here, "..", ".."), _os.path.join(_here, "..", "..", "DIDA")):
    _p = _os.path.abspath(_p)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from DIDA.utils.data_util import load_data
from config import get_args
import warnings
from sild.utils import COLLECTOR
from sild.utils import setup_seed, get_arg_dict, move_to
import os
import json
from os import path as osp
warnings.simplefilter("ignore")

import torch as _torch, torch.backends.cudnn as _cudnn
if tuple(int(x) for x in _torch.__version__.split('+')[0].split('.')[:2]) >= (2, 1):
    _torch.use_deterministic_algorithms(True)
    _cudnn.deterministic = True
    _cudnn.benchmark = False
    _torch.backends.cuda.matmul.allow_tf32 = False
    _torch.backends.cudnn.allow_tf32 = False

args = get_args()
args, data = load_data(args)
data = move_to(data, args.device)

log_dir = args.log_dir
info_dict = get_arg_dict(args)
json.dump(info_dict,open(os.path.join(log_dir,'args.json'),'w'),indent=2)
print(args)

from model import *
from utils import *

model = SGCNNetIter(args, data).to(args.device)

trainer = Trainer(model, data, args)
results = trainer.train_till_end(data)

measure_dict = results
info_dict.update(measure_dict)
json.dump(info_dict, open(osp.join(log_dir, 'info.json'), 'w'))
COLLECTOR.add_GPU_MEM(args.device,id=False)
COLLECTOR.save_all_time()
COLLECTOR.save(os.path.join(log_dir,'collector.json'))

