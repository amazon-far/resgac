# Exit on error, and print commands
set -ex

# Use sudo only when not already root (EKS pods run as root with no sudo binary)
if [[ $EUID -eq 0 ]]; then
  SUDO=""
else
  SUDO="sudo"
fi

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname "$SCRIPT_DIR")

# Use CONDA_ENV_NAME if provided, otherwise default to "hssim"
CONDA_ENV_NAME=${CONDA_ENV_NAME:-hssim}
echo "conda environment name is set to: $CONDA_ENV_NAME"

# Create overall workspace
source ${SCRIPT_DIR}/source_common.sh
ENV_ROOT=$CONDA_ROOT/envs/$CONDA_ENV_NAME
SENTINEL_FILE=${WORKSPACE_DIR}/.env_setup_finished_$CONDA_ENV_NAME
echo "SENTINEL_FILE: $SENTINEL_FILE"

mkdir -p $WORKSPACE_DIR

# Guard against stale sentinel state from partial/manual cleanups.
if [[ -f $SENTINEL_FILE ]]; then
  SHOULD_RESET_SENTINEL=0
  if [[ ! -d $ENV_ROOT ]]; then
    echo "Found stale sentinel: missing conda env at $ENV_ROOT."
    SHOULD_RESET_SENTINEL=1
  elif [[ ! -x $ENV_ROOT/bin/python ]]; then
    echo "Found stale sentinel: missing python binary at $ENV_ROOT/bin/python."
    SHOULD_RESET_SENTINEL=1
  elif [[ ! -d $WORKSPACE_DIR/IsaacLab ]]; then
    echo "Found stale sentinel: missing IsaacLab checkout at $WORKSPACE_DIR/IsaacLab."
    SHOULD_RESET_SENTINEL=1
  elif ! $ENV_ROOT/bin/python -c "import isaaclab" &> /dev/null; then
    echo "Found stale sentinel: isaaclab is not importable in $CONDA_ENV_NAME."
    SHOULD_RESET_SENTINEL=1
  fi

  if [[ $SHOULD_RESET_SENTINEL -eq 1 ]]; then
    echo "Removing stale sentinel and reinstalling IsaacSim environment."
    rm -f $SENTINEL_FILE
  fi
fi

if [[ ! -f $SENTINEL_FILE ]]; then
  # Install miniconda
  if [[ ! -d $CONDA_ROOT ]]; then
    mkdir -p $CONDA_ROOT
    curl https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o $CONDA_ROOT/miniconda.sh
    bash $CONDA_ROOT/miniconda.sh -b -u -p $CONDA_ROOT
    rm $CONDA_ROOT/miniconda.sh
  fi

  # Create the conda environment
  if [[ ! -d $ENV_ROOT ]]; then
    $CONDA_ROOT/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
    $CONDA_ROOT/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    if [[ ! -f $CONDA_ROOT/bin/mamba ]]; then
      $CONDA_ROOT/bin/conda install -y mamba -c conda-forge -n base
    fi
    MAMBA_ROOT_PREFIX=$CONDA_ROOT $CONDA_ROOT/bin/mamba create -y -n $CONDA_ENV_NAME python=3.11 -c conda-forge --override-channels
  fi

  source $CONDA_ROOT/bin/activate $CONDA_ENV_NAME

  # Install ffmpeg for video encoding, with mamba rather than conda: installing
  # mamba from conda-forge into base pulls conda-forge's newest libmambapy, which
  # the base conda's libmamba solver plugin may not be able to call. On
  # 2026-10-23 (libmambapy 2.10.0, conda 26.9.4) every `conda install` after it
  # failed with "TypeError: __init__(): incompatible constructor arguments".
  MAMBA_ROOT_PREFIX=$CONDA_ROOT $CONDA_ROOT/bin/mamba install -y -n $CONDA_ENV_NAME -c conda-forge ffmpeg libiconv libglu

  # Below follows https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html
  # Install IsaacSim
  pip install --upgrade pip
  pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

  # Install dependencies from PyPI first
  pip install pyperclip
  # Then install isaacsim from NVIDIA index only
  pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

  if [[ ! -d $WORKSPACE_DIR/IsaacLab ]]; then
    git clone https://github.com/isaac-sim/IsaacLab.git --branch v2.3.0 $WORKSPACE_DIR/IsaacLab
  fi

  $SUDO apt install -y cmake build-essential
  cd $WORKSPACE_DIR/IsaacLab
  # work-around for egl_probe cmake max version issue
  export CMAKE_POLICY_VERSION_MINIMUM=3.5
  # Auto-accept Omniverse Kit EULA — isaaclab.sh --install boots a Kit kernel
  # for vscode settings generation, which would otherwise prompt on stdin.
  export OMNI_KIT_ACCEPT_EULA=YES
  export ACCEPT_EULA=Y

  # Pin setuptools<81 so pkg_resources stays available. isaaclab pins
  # flatdict==4.0.1, which is sdist-only and whose setup.py imports
  # pkg_resources — dropped from setuptools 81+.
  pip install "setuptools<81"

  ./isaaclab.sh --install

  # isaaclab.sh sometimes finishes the submodules but skips the core package
  # (observed when the EULA prompt aborted mid-install). Re-install the core
  # explicitly with --no-build-isolation so flatdict 4.0.1's sdist build uses
  # the env's setuptools<81 (pip's isolated build env would pull in latest).
  pip install -e $WORKSPACE_DIR/IsaacLab/source/isaaclab --no-build-isolation

 # Install Holosoma
  pip install -U pip
  pip install -e $ROOT_DIR/src/holosoma[unitree,booster]

  # Force upgrade wandb to override rl-games constraint
  pip install --upgrade 'wandb>=0.21.1'
  touch $SENTINEL_FILE
fi
