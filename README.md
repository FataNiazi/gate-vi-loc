# Gate-Based Visual-Inertial Localization for Drone Racing with Factor Graphs | Course Project for CSC477: Mobile Robotics

Code for Gate-Based Visual-Inertial Localization for Drone Racing with Factor Graphs (CSC477 project). Report: [report/report.pdf](report/report.pdf)

## Clone the Repository
```bash
git clone https://github.com/FataNiazi/gate-vi-loc.git
cd gate-vi-loc
```

## Setup
Create an environment and install the dependencies:

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Download the Dataset
From the repository root (`config/default.yaml` expects it at `drone-racing-dataset/`):

```bash
git clone https://github.com/tii-racing/drone-racing-dataset.git
cd drone-racing-dataset && chmod +x data_downloader.sh && ./data_downloader.sh && cd ..
```

## Run the Experiments
```bash
# camera-mount refinement on the tune flights
python scripts/sanity_check.py flight-01a-ellipse --refine
python scripts/sanity_check.py flight-07a-lemniscate --refine
python scripts/sanity_check.py flight-01p-ellipse flight-07p-lemniscate --refine
python scripts/sanity_check.py flight-13a-trackRATM --refine
python scripts/sanity_check.py flight-13p-trackRATM --refine

# main results (Table 1), then everything derived from the saved runs
python scripts/run_experiments.py --exp main --workers 6
python scripts/pnp_common_frames.py                      # Table 2
python scripts/racing_segment.py                         # Table 3
python scripts/run_experiments.py --exp noise --no-batch --seeds 0 1 2 --workers 6 \
    --flights flight-05a-ellipse flight-05p-ellipse flight-08a-lemniscate \
              flight-08p-lemniscate flight-14a-trackRATM flight-14p-trackRATM
python scripts/make_figures.py                           # gap + noise figures
python scripts/plot_rollout.py --flight flight-06p-ellipse --auto passes
```

## Where Things Are
| Report | Script |
|---|---|
| Table 1 | `run_experiments.py --exp main` |
| Table 2 | `pnp_common_frames.py` |
| Table 3 | `racing_segment.py` |
| Table 4 | `sanity_check.py --refine` |
| Fig. 3 | `plot_rollout.py` |
| Figs. 4-5 | `make_figures.py` |

- `src/graph.py`: the factor graph (iSAM2 and batch)
- `src/factors.py`: the gate-corner reprojection factor
- `src/correspondence.py`: data association
- `config/default.yaml`: all parameters

## Notes
- The main experiment is the slowest step, because of the batch solve on the piloted flights.
- Keep the versions in `requirements.txt`: GTSAM 4.2 segfaults with NumPy 2.
- Flights 01, 07 and 13 are tune flights, used only for the camera-mount refinement.

## Credit
Dataset: [Race Against the Machine](https://github.com/tii-racing/drone-racing-dataset) (Bosello et al., RA-L 2024).
