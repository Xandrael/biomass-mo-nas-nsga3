# biomass-mo-nas-nsga3

## Option 1: Setup with Raw Data

0. Install the required packages using `requirements.txt`:

   Note: The project was developed and tested on Windows with an NVIDIA GPU and an Intel CPU. Some package versions differ from those used in the original project due to compatibility requirements.

1. Prepare and place the `drone_data_kapiti` folder inside the `data` directory (follow the same structure as in Sciebo) in the project root. Additionally, place the following files directly inside the `data` directory:

   - `data_split_train_test_5folds_10repeats.csv`
   - `dataframe_dry_season_biomass.csv`

2. Run `producepatches.py`. Set `n` to the number of plots and adjust the following path within the `main()` function according to the naming convention of the plot directories:

   ```python
   BASE = f"data/drone_data_kapiti/Plot_{plot_id}_shared_dataset"
   ```

3. Run `merge_patches.py`, specifying the subplot IDs to be excluded in `EXCLUDED_IDS`.

4. Run `filter_patches.py`, specifying the subplot IDs to be excluded in `EXCLUDED_IDS`.

5. Run `prepare_csv.py`.

6. Run `prep_val_ids.py`.

7. Run `run_training_final.py`. Adjust the execution parameters as required and specify the dataset and the desired cross-validation fold:

   ```python
   dataset = "biomass"
   kfold_id = 5
   ```

   Set `kfold_id` to the desired fold (1–5).

8. Wait for the pipeline to complete. With the current runner configuration and the same dataset, the entire process takes approximately 1.5 hours per fold on the following hardware:

   - **CPU:** Intel Core i7-9700K (Coffee Lake, 3.60 GHz)
   - **RAM:** 32 GB DDR4, 4300 MHz
   - **GPU:** NVIDIA GeForce RTX 3060, 12 GB VRAM

## Option 2: Setup with Preprocessed Data

1. Download the prepared `data` folder from Sciebo and place it in the root directory of the project. This allows you to skip the data preparation steps described in Option 1.

2. Run `run_training_final.py`. Adjust the execution parameters as required and specify the dataset and the desired cross-validation fold:

   ```python
   dataset = "biomass"
   kfold_id = 5
   ```

   Set `kfold_id` to the desired fold (1–5).

Make sure that the required packages are installed before running either option.
