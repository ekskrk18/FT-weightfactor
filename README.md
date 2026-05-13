# Freeze–Thaw Damage Index Weight Optimization

This repository provides the Python code used in the manuscript entitled:

**Satellite Time-Series Data–Based Weight Optimization of a Freeze–Thaw Damage Index to Detect Precursors of Ground and Infrastructure Damage**

The study proposes a data-driven weight optimization framework for the Freeze–Thaw Damage Index (FTDI) using satellite-based time-series data. Four thermo–hydrological indicators are considered:

1. Cold intensity  
2. Soil moisture  
3. Temperature fluctuation  
4. Vertical thermal gradient  

The workflow includes global sensitivity analysis, Pareto-based multi-objective optimization, and bootstrap-based robustness analysis to identify stable and physically interpretable FTDI weight structures.

## Repository contents

- `weightfactor.py`  
  Python script for FTDI weight optimization, including:
  - preprocessing of SMAP Level 4 time-series data,
  - construction of normalized FTDI components,
  - grid-search-based weight optimization,
  - global sensitivity analysis,
  - Pareto-front analysis,
  - bootstrap-based robustness evaluation,
  - generation of output tables and figures.

## Input data

The analysis uses NASA SMAP Level 4 soil moisture and temperature data. The original SMAP data are publicly available from the NASA Earthdata portal.

Due to data size and redistribution considerations, the original satellite data files are not included in this repository. Users can download the SMAP Level 4 data from NASA Earthdata and organize the input files according to the directory and file naming structure specified in the Python script.

Expected input files follow the pattern:

```text
event_*_SMAP_L4_SPL4SMGP*.csv
