# TinyMPCReference
A reference implementation of TinyMPC in pure Python. The original C++ implementation can be found [here](https://github.com/TinyMPC/TinyMPC) . 

## Features

- Quadrotor hover control
- Trajectory tracking with figure-8 pattern
- Adaptive MPC with penalty parameter (rho) adaptation
- Wind disturbance simulation
- Optional drag/spring/torque terms for spectrum shaping
- Performance metrics and visualization tools

## Installation

### Prerequisites
```bash
# Required Python packages
numpy
matplotlib
scipy
autograd
```

### Setup
```bash
git clone https://github.com/A2R-Lab/TinyMPCReference.git
cd TinyMPCReference
```

## Usage

Basic usage examples:
```bash
# Run hover control
python3 examples/hover/hover.py

# Run hover with rho adaptation
python3 examples/hover/hover.py --adapt

# Run trajectory tracking
python3 examples/traj/traj.py

# Run trajectory with rho adaptation
python3 examples/traj/traj.py --adapt

# Run with wind disturbance
python3 examples/traj/traj.py --wind

# Run hover with the shaped-spectrum preset
python3 examples/hover/hover.py --spectral-shaping

# Override shaping coefficients manually
python3 examples/hover/hover.py --k-drag 0.02 --k-pos 0.03 --payload-gravity-coeff 5e-6 5e-6 0

# Inspect hover linearization eigenvalues
python3 examples/analysis/quad_spectrum.py
```

### Command Line Arguments

- `--adapt`: Enable rho adaptation
- `--wind`: Enable wind disturbance (functionality enabled only for trajectory tracking for now) 
- `--spectral-shaping`: Enable the default drag/spring/torque preset
- `--k-drag`, `--k-pos`, `--k-ang-drag`, `--k-yaw-spring`, `--payload-gravity-coeff`: Override the quadrotor shaping coefficients from the CLI

## Project Structure
```
├── src/
│   ├── quadrotor.py         # Quadrotor dynamics
│   ├── tinympc.py          # MPC implementation
│   └── rho_adapter.py      # Adaptive parameter handling
├── utils/
│   ├── visualization.py    # Plotting utilities
│   ├── traj_simulation.py  # Simulation tools
│   ├── hover_simulation.py  # Simulation tools
│   └── reference_trajectories.py
├── examples/
│   ├── hover/
│   │   └── hover.py        # Hover control example
│   ├── analysis/
│   │   └── quad_spectrum.py # Hover linearization spectrum inspection
│   └── traj/
│       └── traj.py         # Trajectory tracking example
└── data/                   # Simulation results and metrics
```



## Contact

For any questions/concerns, free free to open issues/PRs, or contact the [developers](mailto:iam2141@columbia.edu) of this repository. 
