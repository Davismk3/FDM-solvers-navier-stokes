# Navier-Stokes and Heat Equation Finite Difference Solver

The following repository contains scripts for solving and validating the incompressible Navier-Stokes equations using the finite difference / finite volume method. The finite volume method was originally intended, but because of the structured mesh, this method simplifies to be no different than the finite difference method. The intermediate velocities are solved for, then corrected later after solving for the pressure gradient. Each .py file contains a thorough summary of the script and problem statement.

## Results

This image shows two separate fluid domains. Fluid cannot pass between the central barrier, but heat can. Heat is initially present in the bottom domain only, but then heat travels across the barrier, creating a central plume in the top fluid domain. 

<img src="assets/heat_transfer.gif" alt="gif" width="640">
<img src="assets/heat_transfer.png" alt="png" width="640">

## Validation

`Couette_validation.py` and `Poiseuille_validation.py` each start from the analytical steady-state solution and check that the solver holds it. They print the error at three sample points and the global L2 norm.

## How to Run

```bash
pip install numpy matplotlib
python 2d_heat_transfer_flow.py
```

## Contents

[1d_advection_diffusion.py](1d_advection_diffusion.py)  
[2d_convection.py](2d_convection.py)  
[2d_heat_transfer_flow.py](2d_heat_transfer_flow.py)  
[Couette_validation.py](Couette_validation.py)  
[Poiseuille_validation.py](Poiseuille_validation.py)  
[supporting_mathematics.pdf](supporting_mathematics.pdf)  

## References

Professor Tony Saad (YouTube): https://www.youtube.com/@ProfessorSaadExplains
