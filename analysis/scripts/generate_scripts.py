# Generate 28 SLURM shell scripts as requested and save them to /mnt/data/slurm_scripts
import os
from pathlib import Path

base_script = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --time=72:00:00
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --account=def-adhaj
#SBATCH --mail-user=wael.khemakhem.1@ulaval.ca
#SBATCH --mail-type=FAIL
#SBATCH --job-name={job_name}
#SBATCH --output=./outputs/{log_name}.out

module load python/3.10
module load gcc arrow/17.0.0

# Création d'un environnement propre
source ~/projects/def-adhaj/wakhe5/rllib_env/bin/activate

echo "Using Python: $(which python)"
echo "Ray version: $(python -c 'import ray; print(ray.__version__)')"

# Démarrer Ray sans dashboard
export RAY_DASHBOARD_HOST=127.0.0.1
export PYTHONWARNINGS="ignore::DeprecationWarning"

# Lancer le script
python ./generic_model_vs_best_performing_rules.py {arg_flag} {arg_value}

# Désactivation
deactivate
"""

out_dir = Path("slurm_scripts")
out_dir.mkdir(parents=True, exist_ok=True)

# Parameter sets
params = [
    ("n", [50, 80, 100, 120, 150]),
    ("m", [3, 4, 6, 8]),
    ("X", [3, 4, 6, 8]),
    ("arrival_rate", [25, 35, 45, 60, 100]),
    ("nb_f", ["-", 1, 2, 3, 4]),  # 0 => "-"
    ("nb_e", ["-", 1, 2, 3, 4]),  # 0 => "-"
]

generated = []

for key, values in params:
    for val in values:
        # Build arg part
        arg_flag = f"--{key}"
        arg_value = "-" if val == "-" else str(val)

        # Safe label for filenames/job names
        if val == "-":
            label_val = "dash"
        else:
            label_val = str(val)

        job_name = f"generic_vs_rules_{key}{label_val}"
        log_name = f"logs_generic_vs_rules_{key}{label_val}"

        script_text = base_script.format(
            job_name=job_name,
            log_name=log_name,
            arg_flag=arg_flag,
            arg_value=arg_value
        )

        file_name = f"run_generic_vs_rules_{key}_{label_val}.sh"
        path = out_dir / file_name
        path.write_text(script_text, encoding="utf-8")
        generated.append(str(path))

print(f"Generated {len(generated)} scripts in {out_dir.resolve()}:")
