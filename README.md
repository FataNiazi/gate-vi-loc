# Gate-Based Visual-Inertial Localization for Drone Racing with Factor Graphs | Course Project for CSC477: Mobile Robotics

## Setup
Create an environmnet and install the dependencies:

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Download the Dataset

```bash
git clone https://github.com/tii-racing/drone-racing-dataset.git ~/data/drone-racing-dataset
cd ~/data/drone-racing-dataset && chmod +x data_downloader.sh && ./data_downloader.sh
```

## Run the Experiments
```bash
# camera-mount refinement on the tune flights (skip if you ship results/extrinsics/)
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