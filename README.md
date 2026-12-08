# GPU Particle Simulation

An interactive particle simulation written in Python, with OpenCL motion updates and OpenGL rendering. The application combines a movable attractor, free camera controls and shaders that show particle speed or redshift/blueshift effects based on motion relative to the camera.

During development, simulations with over ten million particles remained interactive. The checked-in default is ten million; achievable frame rates depend on the GPU, driver and particle count.

![Illustrative GPU pipeline and particle field](docs/images/overview.svg)

*Illustrative placeholder showing computation and rendering.*

## Design

Python manages the window, input and rendering loop. OpenCL kernels initialise particles in a sphere or cube and update their motion. OpenGL and OpenCL share particle buffers, allowing rendering to use the updated data without copying every particle back through the CPU.

The colour shift uses the direction of motion relative to the camera. It is a visual effect rather than a calculation of physical wavelengths.

## Requirements

- Python 3 and the packages in [`requirements.txt`](requirements.txt).
- An OpenGL-capable display and an OpenCL driver/device that supports sharing data with the active OpenGL context.
- PyOpenCL built with OpenGL interoperability enabled.

PyOpenCL is imported by the application but is not listed in `requirements.txt`. Install a suitable PyOpenCL build separately. [`interop.sh`](interop.sh) records one source-build setup; its CUDA paths are machine-specific and need adapting before use.

## Run

After installing PyOpenCL and the graphics/runtime prerequisites:

```sh
git clone https://github.com/gmehdevi/particle_system.git
cd particle_system
python3 -m pip install -r requirements.txt
python3 simulation.py
```

Run from the repository root so shader files can be found. Change `n_particles` near the top of [`simulation.py`](simulation.py) to choose the particle count. The current initialisation selects the first OpenCL platform and device; systems with multiple devices may need an explicit selection there.

## Controls

| Control | Action |
| --- | --- |
| Mouse | Look around |
| `W`, `A`, `S`, `D` | Move the camera |
| `Space`, left `Shift` | Move up/down |
| `C` | Toggle whether the attractor follows the view |
| Mouse wheel | Adjust the attractor's distance when it follows the view |
| `T` | Toggle the attractor force |
| `Q`, then `R` | Switch sphere/cube initialisation, then reset particles |
| `R` | Reset the current particle distribution |
| `V` | Switch between speed and direction-based colour modes |
| `F` | Toggle fullscreen/windowed mode |
| `Esc` | Exit |

## Source guide

- [`simulation.py`](simulation.py): context creation, shared buffers, input, camera and frame loop.
- [`shaders/kernel.compute`](shaders/kernel.compute): particle initialisation, integration and attraction.
- [`shaders/doppler.vs`](shaders/doppler.vs) and [`shaders/doppler.fs`](shaders/doppler.fs): direction-based red/blue colouring.
- [`shaders/velocity.vs`](shaders/velocity.vs) and [`shaders/velocity.fs`](shaders/velocity.fs): speed visualisation.

The frame loop uses elapsed frame time for simulation steps. GPU/display access is required to exercise the application; installing the Python dependencies alone is insufficient.
