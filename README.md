# mshydro
Multiple scattering hydrodynamics (mshydro) allows for efficiently computing the hydrodynamic coefficients of arrays of floating bodies. The code is written in Python, although it may be rewritten in Julia at some point. Computations are separated into two steps:

1) Solving a set of interaction problems - computing the isolated body properties (diffraction and radiation characteristics) of each floating body in isolation using Capytaine and the cylindrical surface method.

2) Solving a set of isolated body problems - computing the hydrodynamic coefficients of the array given the isolated body properties, location, and orientation of each floating body using multiple scattering theory.

There are many different multiple scattering variations that can be used:
- Noniterative multiple scattering 
- Iterative multiple scattering
- Point absorber approximation
- Plane wave approximation
- Interaction distance cut-off approximation
- Many body expansion approximation
- Uncoupled approximation

Many of these can be thought of as being an approximation of noniterative multiple scattering. Also, many of these variations can be used together. See the [tutorial](examples/mshydro_tutorial.ipynb) for more information.

Collin Treacy treacy@umich.edu

Google Gemini 3.6 Flash and Claude Opus 5.5 was used to assist with developing mshydro.

# License:
This project is licensed under the MIT License. See the LICENSE file for details.

