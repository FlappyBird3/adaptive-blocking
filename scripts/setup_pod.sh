#!/bin/bash
# Run once on a new RunPod machine, from inside the repo folder.
set -e
export HF_HOME=/workspace/hf
EM=external/model-organisms-for-EM
DATA=$EM/em_organism_dir/data/training_datasets.zip.enc

# The venv reuses the image's own torch, and lives in /workspace so it survives a stop.
if [ ! -f .venv/bin/activate ]; then
    python3 -m venv --system-site-packages .venv || {
        rm -rf .venv
        apt-get update -qq && apt-get install -y -qq python3-venv
        python3 -m venv --system-site-packages .venv
    }
fi
source .venv/bin/activate
pip install -q transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 pyyaml easy-dataset-share

[ -d $EM ] || git clone -q https://github.com/clarifying-EM/model-organisms-for-EM.git $EM
[ -d $DATA.extracted ] || easy-dataset-share unprotect-dir $DATA -p model-organisms-em-datasets --remove-canaries

python -c "import torch; assert torch.cuda.is_available(), 'no GPU found'; print(torch.__version__, torch.cuda.get_device_name(0))"
python -c "from huggingface_hub import whoami; whoami()" 2>/dev/null || hf auth login

echo "--- auto-stop check ---"
if runpodctl pod get "$RUNPOD_POD_ID" > /dev/null 2>&1; then
    echo "OK: this pod can see itself, so auto-stop should work"
else
    echo "WARNING: auto-stop may NOT work. Stop the pod by hand, or fix this first."
fi
echo "SETUP DONE"
