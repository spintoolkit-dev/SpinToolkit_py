# Getting Started

This guide walks you through setting up SpinToolkit and running your first spin-wave calculation.

---

## Step 1 — Download SpinToolkit

### Option 1: Install through PyPI

The quickest way to get SpinToolkit:
```
pip install spintoolkit
```
with a few caveats:

- A few extra dependencies are required to run the tutorials:

    ```
    pip install notebook matplotlib joblib pandas
    ```

    To render the tutorial figures, install a LaTeX distribution that includes `amsmath`, `newtxtext`, `newtxmath`, and `bm`.

- Support covers most machines and operating systems, but not all of them. See the [PyPI Page](https://pypi.org/project/spintoolkit/).

### Option 2: Install through virtualization image (docker/podman)

The more tedious way to get SpinToolkit. However, since the images have packed all the dependencies need to run the tutorials, this way gives you the most consistent experience.

Install one of the following container engines (only one is needed):

| Platform | Recommended Engine |
|---|---|
| Local (Linux/macOS/Windows) | [Docker](https://www.docker.com) or [Podman](https://podman.io) |
| HPC cluster | [Apptainer](https://apptainer.org) |

> **Podman users**: Podman supports standard Docker commands. To use them, you can create an alias (`alias docker=podman`) or, on Linux, install the `podman-docker` package to emulate the Docker CLI.

> **macOS/Windows users**: Containers run inside a Linux virtual machine that gets only part of your system RAM by default — for memory-hungry calculations, raise the limit in Docker Desktop → *Settings → Resources → Memory* (Windows/WSL2 backend: `.wslconfig`; Podman: `podman machine set --memory <MB>`).

Then pull the Image:

``` shell
docker pull ghcr.io/spintoolkit-dev/spintoolkit:1.7.0
```

Create a shorter tag for convenience:

``` shell
# Create the short alias
docker tag ghcr.io/spintoolkit-dev/spintoolkit:1.7.0 spintoolkit:1.7.0

# Remove the reference to the long name to clean up list
docker rmi ghcr.io/spintoolkit-dev/spintoolkit:1.7.0
```

> **Note 1**: The image is based on [Linux](https://en.wikipedia.org/wiki/Linux). To use SpinToolkit, some basic knowledge of [Linux Command-Line Tools](https://tldp.org/LDP/GNU-Linux-Tools-Summary/html/index.html) certainly helps.
> 
> **Note 2**: Older versions of SpinToolkit are also available at the [packages page](https://github.com/orgs/spintoolkit-dev/packages).
> 
> **Note 3**: If you find the download speed to be low, turning on proxy/vpn should help.
>
> **Note 4**: To download to Apptainer: `apptainer pull docker://ghcr.io/spintoolkit-dev/spintoolkit:1.7.0`


---

## Step 2 — Get the Tutorials

Through Git:
```shell
git clone https://github.com/spintoolkit-dev/SpinToolkit_py.git
```
or download the [zip file](https://github.com/spintoolkit-dev/SpinToolkit_py/archive/refs/heads/main.zip) and unzip it to your local machine.

---

## Step 3 — Run Your First Example

The fastest way to get started is via **Jupyter Notebook**. From the cloned or extracted directory that contains the tutorials, start Jupyter Notebook.

- If you install through PyPI, simply use:

    ```bash
    jupyter-notebook
    ```

- If you are using docker/podman:

   ```bash  
   docker run --rm -it \
          -p 8880:8880 \
          -v ${PWD}:/home/ubuntu/work:z \
          -w /home/ubuntu/work \
          spintoolkit:1.7.0 \
          jupyter-notebook --no-browser --ip=0.0.0.0 --port=8880 --allow-root
   ```

    >**Windows users**: Replace `<local_dir>:<container_dir>:z` with `<local_dir>:<container_dir>` (no `:z` flag).

   Copy the printed URL (starting with `http://127.0.0.1:8880/...`) into your browser and open any tutorial notebook.

---

## Available Tutorials

| Tutorial                          | Topic                                                             |
|-----------------------------------|-------------------------------------------------------------------|
| `triangular_XXZ_LSW.ipynb`        | LSW for triangular lattice XXZ model with spin-1/2                |
| `triangular_XXZ_GLSW.ipynb`       | GLSW for triangular lattice XXZ+D model with spin-1               |
| `kagome_Heisenberg_LSW_EOM.ipynb` | Spin wave of kagome lattice Heisenberg model with classical spin  |
| `honeycomb_Ising_MC.ipynb`        | MC simulation of Ising model on honeycomb lattice                 |
| `honeycomb_Ising_MC.py`           | MC simulation of Ising model on honeycomb lattice                 |
| `triangular_BBQ_MC_SUN.ipynb`     | MC simulation with SU(N) coherent states on triangular lattice    |
| `square_skyrmioin_LLG.ipynb`      | Landau-Lifshitz dynamics of a skyrmion on the square lattice      |

---

## SpinW Port

If you come from SpinW, feel free to take a look at the folder `spinW_port`. Equivalents of SpinW tutorials can be found here.

---

## What's Next?

- 🐳 [Container Reference](CONTAINER_REF.md)
- 📖 [API Docs](https://spintoolkit-py.readthedocs.io/stable/)
- 💬 [Open an Issue](https://github.com/spintoolkit-dev/SpinToolkit_py/issues)