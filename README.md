# percolation_resolved_diffusion
Code and data for percolation-resolved pore characterization and methane diffusion analysis in disordered porous materials.

## Directory structure

- `software_benchmark_inputs/` — Parameters and material structures (including disordered porous materials and pseudomaterials) used for benchmark of Zeo++, PoreBlazer, and Mofography. (material structures are from Shi, K. et al. Two-Dimensional Energy Histograms as Features for Machine Learning to Predict Adsorption in Diverse Nanoporous Materials. https://doi.org/10.1021/acs.jctc.2c00798).
- `blocking_sphere_generation/` — Generates blocking spheres for accessible pore regions.
- `mc_example/` — Example Monte Carlo (MC) setup using `InvertBlockPockets` to initialize methane within the percolating pore network.
- `md_example/` — Example molecular dynamics simulation for methane diffusion.
- `property_calculation/` — Scripts for calculating structural and topology-related properties using Mofography.

Reference: Chao Zheng, Arun Gopalan, Kaihang Shi; Revisiting Percolation and Molecular Diffusion in Disordered Pore Networks. Journal of Materials Chemistry A, 2027, DOI: 10.1039/D6TA09314K
