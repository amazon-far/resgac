# Remove the isaacsim environment so one can re-run the setup script
# Exit on error, and print commands

# Ask for confirmation
read -p "Are you sure you want to reset the isaacsim environment? This will remove the environment and IsaacLab. [y/N] " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]
then
    exit 1
fi

set -ex

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname "$SCRIPT_DIR")

# Use CONDA_ENV_NAME if provided, otherwise default to "hssim"
CONDA_ENV_NAME=${CONDA_ENV_NAME:-hssim}
echo "conda environment name is set to: $CONDA_ENV_NAME"

source ${SCRIPT_DIR}/source_common.sh
ENV_ROOT=$CONDA_ROOT/envs/$CONDA_ENV_NAME
SENTINEL_FILE=${WORKSPACE_DIR}/.env_setup_finished_$CONDA_ENV_NAME
LEGACY_SENTINEL_FILE=${WORKSPACE_DIR}/.env_setup_finished_isaacsim

rm -rf $ENV_ROOT
rm -rf $WORKSPACE_DIR/IsaacLab
rm -f $SENTINEL_FILE
rm -f $LEGACY_SENTINEL_FILE
