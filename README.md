<h1 align="center">AdaMix: Adaptive Mixture of Disentangled Experts for Dynamic Graph Out-of-Distribution Generalization</h1>

This repository contains the official implementation of **AdaMix**.

## Installation

We tested the code with the following requirements:

- Python == 3.9
- PyTorch == 2.0.1+cu117
- PyTorch-Geometric == 2.3.0
- torch_scatter == 2.1.2+pt20cu117

```bash
git clone <this repo>
cd Adamix

conda create --name adamix python=3.9 -y
conda activate adamix

pip install torch==2.0.1
pip install torch_geometric==2.3.0
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.0.0+cu117.html
pip install gensim==4.3.3 scikit-learn tqdm tensorboard pandas matplotlib

# install the DIDA data utils and this repo as libraries
pip install -e DIDA/
pip install -e .
```


## Datasets

The datasets can be downloaded from [google drive](https://drive.google.com/file/d/1GMuWLJUg5n-lYO7gH0RXn7Rr3b4WG18Z/view?usp=sharing). Unpack `data/` into the repository root:

```
Adamix/
├── data/            # unpack here
├── DIDA/            # data utils (installed as a library)
├── sild/            # shared utils (installed as a library)
└── scripts/
    ├── aminer/      # node classification on Aminer
    └── dida_data/   # link prediction on yelp / collab / synthetic-{0.4,0.6,0.8}
```

## Reproducing the Main Results

### Link Prediction on `collab` (OOD test AUC 85.57)

```bash
cd scripts/dida_data
python main.py \
    --dataset collab \
    --backbone GAT --spec_filt mask --post_temporal 0 \
    --intervene_lambda 1e-6 --intervene_times 100 \
    --alpha 1e-5 --beta 1e-5 \
    --min_epoch 0 --heads 2 --norm 1 --temporature 1 \
    --dropout 0.4 --lr 0.1 --moe_lr 0.005 \
    --weight_decay 5e-7 --nhid 8 --n_layers 2 \
    --router_temp 1.0 --seed 0 \
    --device_id 0 --log_dir logs/repro_collab
```

### Link Prediction on `yelp`

```bash
cd scripts/dida_data
python main.py \
    --dataset yelp \
    --backbone GAT --spec_filt mask --post_temporal 0 \
    --intervene_lambda 1e-6 --intervene_times 100 \
    --alpha 1e-5 --beta 1e-5 \
    --min_epoch 0 --heads 1 --norm 1 --temporature 1 \
    --dropout 0.4 --lr 0.003 --moe_lr 0.05 \
    --weight_decay 5e-7 --nhid 8 --n_layers 2 \
    --router_temp 0.5 --seed 0 \
    --device_id 0 --log_dir logs/repro_yelp
```

### Link Prediction on `synthetic-0.4`

```bash
cd scripts/dida_data
python main.py \
    --dataset synthetic-0.4 \
    --backbone GAT --spec_filt mask --post_temporal 0 \
    --intervene_lambda 1e-6 --intervene_times 100 \
    --alpha 1e-5 --beta 1e-5 \
    --min_epoch 0 --heads 2 --norm 1 --temporature 1 \
    --dropout 0.4 --lr 0.01 --moe_lr 0.0005 \
    --weight_decay 5e-7 --nhid 8 --n_layers 2 \
    --router_temp 0.1 --seed 0 \
    --device_id 0 --log_dir logs/repro_syn4
```

### Link Prediction on `synthetic-0.6`

```bash
cd scripts/dida_data
python main.py \
    --dataset synthetic-0.6 \
    --backbone GAT --spec_filt mask --post_temporal 0 \
    --intervene_lambda 1e-6 --intervene_times 100 \
    --alpha 1e-5 --beta 1e-5 \
    --min_epoch 0 --heads 2 --norm 1 --temporature 1 \
    --dropout 0.4 --lr 0.01 --moe_lr 0.001 \
    --weight_decay 5e-7 --nhid 8 --n_layers 2 \
    --router_temp 0.05 --seed 0 \
    --device_id 0 --log_dir logs/repro_syn6
```




### Node Classification on `aminer` (ACC, 3 seeds)

```bash
cd scripts/aminer
python main.py \
    --dataset Aminer \
    --backbone GAT --spec_filt mask --post_gnn 0 \
    --intervene_lambda 1e-6 --intervene_times 100 \
    --alpha 0.01 --beta 0.01 \
    --min_epoch 0 --heads 2 --norm 1 --temporature 1 \
    --dropout 0.2 --lr 0.005 --moe_lr 0.01 \
    --weight_decay 5e-7 --nhid 16 --n_layers 2 \
    --use_RTE 1 --spec_RTE 1 --spec_res 0 --learns 1 \
    --router_temp 2 \
    --device_id 0 --log_dir logs/repro_aminer --seed 0
```

## Acknowledgements

The data pipeline and several baselines are modified from [SILD](https://github.com/wondergo2017/sild) (NeurIPS 2023) and [DIDA](https://github.com/sunchenggao/DIDA). We sincerely appreciate their contributions to the research community.

## Reference

If you find our repo or paper useful, please star the repo or cite our paper:
```bibtex
@inproceedings{adamix2026,
  title={Adaptive Mixture of Disentangled Experts for Dynamic Graph Out-of-Distribution Generalization},
  author={AdaMix Authors},
  booktitle={ICLR},
  year={2026}
}
```
