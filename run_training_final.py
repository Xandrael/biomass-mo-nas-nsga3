from pathlib import Path
from tinynas.train_supernet import main as train_supernet
from tinynas.evo_moo import main as run_evolution

"""Run the complete multi-objective NAS pipeline for biomass estimation.

Inputs : patches_final.npz, metadata.csv, val_ids.csv,
         selected cross-validation fold, training and search parameters.
Output : trained supernet, Pareto-optimal subnet configurations and weights,
         INT8 TFLite models, evaluation and resource profiling results.

Objectives : minimize RMSE, FLASH, SRAM and FLOPs using NSGA-III.
"""


if __name__ == "__main__":

    dataset = "biomass"
    kfold_id = 5

    resolutions = [24]
    widths = [0.5]

    seed = 1602
    evo_seed = 1

    model_root = Path(
        f"models/biomass/8ch_soil_early/fold_{kfold_id}"
    )

    result_root = Path(
        f"results/biomass/8ch_soil_early/fold_{kfold_id}"
    )

    model_root.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)

    supernet_path = str(model_root / "supernet.pth")
    model_dir = str(model_root / "nsga3")
    json_path = str(result_root / "pareto.json")
    output_csv = str(result_root / "profile.csv")

    # 1. Supernet training
    train_supernet(
        supernet_path=supernet_path,
        dataset=dataset,
        batch_size=8,#16
        micro_batch_size=8,#16
        workers=0,
        epochs=50,#30
        lr=0.005, #0.01
        optimizer="adam", #sgd
        resolutions=resolutions,
        widths=widths,
        seed=seed,
        sandwich=True,#False
        kfold_id=kfold_id,
        augmentation=True,
    )

    # 2. NSGA-III architecture search
    run_evolution(
        supernet_path=supernet_path,
        model_dir=model_dir,
        json_path=json_path,
        dataset=dataset,
        resolutions=resolutions,
        widths=widths,
        pop_size=168,#168
        generations=50,#50
        sram_limit=320,
        flash_limit=1024,
        seed=evo_seed,
        algo_name="nsga3",
        kfold_id=kfold_id,
        n_partitions=8,
    )

    # 3. TFLite export
    from tinynas.to_tflite import main as export_tflite

    export_tflite(
        directory=model_dir,
        dataset=dataset,
        resolution=resolutions[0],
        seed=seed,
        kfold_id=kfold_id,
    )

    # 4. Final evaluation
    from utils.profile_pipeline import main as profile_models

    profile_models(
        directory=model_dir,
        dataset=dataset,
        output_csv=output_csv,
        kfold_id=kfold_id,
        split="test",
        seed=seed,
    )