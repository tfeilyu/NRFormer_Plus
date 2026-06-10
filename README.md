# NRFormer+

**A Physics-Guided Spatio-Temporal Transformer for Nationwide Nuclear Radiation Forecasting.**

This repository hosts the official PyTorch implementation of NRFormer+, the
journal extension (IEEE TKDE, under review) of our KDD 2025 paper
[*NRFormer*](https://dl.acm.org/doi/abs/10.1145/3711896.3737252). NRFormer+ couples
non-stationary temporal attention and density-adaptive spatial attention with a
new physics-informed atmospheric diffusion module, and is trained on two
nationwide benchmarks (Japan-4H and Japan-1D) covering 3,627 radiation and 228
meteorological stations over four years.

## Abstract

Nuclear radiation, the energy released during atomic decay, poses persistent
risks to public health and the environment, and concerns have only grown since
the Fukushima accident and the recent commencement of treated-water discharge.
Modern monitoring networks now record radiation levels and accompanying weather
conditions at thousands of stations, opening the door to nationwide forecasting
that can inform emergency response, agricultural advisories, and routine
public-safety decisions.

Turning this abundance of monitoring data into reliable forecasts is difficult
for three reasons. **(i)** The series at each station are highly
**non-stationary**, shaped by radioactive decay, weather variability, and
irregular human interventions. **(ii)** Monitoring stations are severely
**unevenly distributed** in space — roughly 78% of Japan's stations sit in less
than 6% of the country, clustered near Fukushima, which breaks the assumptions
of standard graph-based models. **(iii)** Radiation co-evolves with
**heterogeneous meteorological context** (wind, temperature, humidity) through
atmospheric transport processes that purely data-driven models struggle to
capture from observations alone.

We introduce **NRFormer+**, a spatio-temporal Transformer that couples
non-stationary temporal attention and density-adaptive spatial attention with a
new atmospheric diffusion module that estimates how meteorology drives
radiation dispersion and injects this physical signal into the network as an
architectural prior. NRFormer+ delivers state-of-the-art accuracy on both
benchmarks against 13 baselines, reducing sudden-change MAE by up to **19.1%**
over the strongest baseline at comparable inference latency.

## Framework

<p align="center">
  <img src="assets/framework.png" alt="NRFormer+ framework" width="100%"/>
</p>

NRFormer+ is organised around four components:

1. **Physics-Informed Atmospheric Diffusion** — encodes the governing equation
   $\partial C / \partial t = D\,\nabla^2 C$ with a station-wise diffusion
   coefficient $D_i$ estimated from local meteorology.
2. **Enhanced Meteorological Encoder** — separately models wind dynamics
   (advection) and thermal stability (mixing) through physically-motivated
   architectural designs.
3. **Context-Aware Propagation Prompting** — a deep location encoder + a
   day-of-year seasonal embedding + radiation–location cross features.
4. **Physics-Enriched Spatial Attention** — radiation features directly guide
   the query–key routing so spatial dependencies are grounded in radiation
   patterns rather than purely temporal embeddings.

The non-stationary temporal attention and imbalance-aware spatial attention
from the KDD 2025 NRFormer are retained.

## Repository layout

```
NRFormer_Plus/
├── src/
│   ├── DataProcessing.py        # Radiation + NOAA loader, scalers, adjacency
│   ├── trainer.py               # Training loop with early stopping
│   ├── utils.py                 # Metrics, graph helpers, logging
│   └── model/
│       ├── NRFormer.py          # Conference-version baseline (KDD'25)
│       └── NRFormer_Plus.py     # Proposed PGRT2 (NRFormer+)
├── model_settings/
│   ├── NRFormer.yaml            # Hyper-parameters for the baseline
│   └── NRFormer_Plus.yaml       # Hyper-parameters for NRFormer+
├── train.py                     # Training entry point
├── test.py                      # Generic test entry point
├── test_sudden_change.py        # Sudden-change benchmark probe
├── assets/                      # README images
├── requirements.txt
├── LICENSE                      # MIT
└── README.md
```

## Setup

```bash
git clone https://github.com/tfeilyu/NRFormer_Plus.git
cd NRFormer_Plus
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with **Python 3.10** and **PyTorch 2.0+** on a single NVIDIA A100. One
CUDA-capable GPU is sufficient for the Japan-1D experiments.

## Data

NRFormer+ is trained on **Japan-1D** (3,627 radiation stations paired with 228
NOAA ISD meteorological stations). The raw data are public:

- **Radiation** — Japan Nuclear Regulation Authority (NRA), 10-minute readings
  from March 2021 to May 2025
  <br>📡 <https://radioactivity.nra.go.jp/>
- **Meteorology** — NOAA Integrated Surface Dataset (ISD)
  <br>🌤 <https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database>

The data path is configured by the `DATA_PATH` key in
[`model_settings/NRFormer_Plus.yaml`](model_settings/NRFormer_Plus.yaml). Point
it at a directory laid out as

```
<DATA_PATH>/
└── 1D-data/
    ├── radiation_*.csv          # one file per station
    ├── locations.csv            # station coordinates
    └── noaa/                    # interpolated meteorological series
```

(See [`src/DataProcessing.py`](src/DataProcessing.py) for the exact filenames
the loader expects.) Pre-processed splits will be released alongside the
camera-ready version of the paper.

## Training

Single-GPU training with default hyper-parameters:

```bash
python train.py \
  --dataset 1D-data \
  --model_name NRFormer_Plus \
  --batch_size 8 \
  --gpu_ids 0
```

Common flags:

| Flag | Description | Default |
| --- | --- | --- |
| `--model_name` | `NRFormer` (baseline) or `NRFormer_Plus` | `NRFormer_Plus` |
| `--use_RevIN` | Reversible instance normalisation | `True` |
| `--IsLocationEncoder` | Enable the location encoder | `True` |
| `--Is_wind_speed` / `--Is_wind_angle` | Wind channels in the meteo encoder | `True` |
| `--Is_air_temperature` / `--Is_dew_point` | Thermal channels in the meteo encoder | `True` |
| `--IsDayOfYearEmbedding` | Day-of-year seasonal embedding | `False` |
| `--num_temporal_att_layer` / `--num_spatial_att_layer` | Attention depth | `4` / `2` |

Run `python train.py --help` for the full list.

## Evaluation

General test run:

```bash
python test.py --model_name NRFormer_Plus --dataset 1D-data --gpu_ids 0
```

Sudden-change benchmark (Table V in the paper):

```bash
python test_sudden_change.py --model_name NRFormer_Plus --dataset 1D-data --gpu_ids 0
```

## Weights & Biases

`train.py` logs metrics to Weights & Biases. Set your API key before training:

```bash
export WANDB_API_KEY=<your-key>
```

To run offline or disable the dashboard entirely:

```bash
export WANDB_MODE=offline    # or 'disabled'
```

## Citation

If you find this work useful, please cite the conference version (and once
published, the TKDE extension):

```bibtex
@inproceedings{lyu2025nrformer,
  title={NRFormer: Nationwide Nuclear Radiation Forecasting with Spatio-Temporal Transformer},
  author={Lyu, Tengfei and Han, Jindong and Liu, Hao},
  booktitle={Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 2},
  pages={4705--4716},
  year={2025}
}
```

## License

Released under the [MIT License](LICENSE).
