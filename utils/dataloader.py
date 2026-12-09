import contextlib
import os
import random
from encodings.punycode import selective_find

from pathlib import Path
import pandas as pd
from torch.utils.data import Dataset

import albumentations as A
import numpy as np
import pyvww
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from albumentations.pytorch import ToTensorV2
from torchvision import transforms
from torchvision.datasets import CIFAR10, CocoDetection

import globals



def _custom_load(filepath, *args, **kwargs):
    data, sr = sf.read(filepath)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    waveform = torch.from_numpy(np.ascontiguousarray(data.T)).float()
    return waveform, sr


torchaudio.load = _custom_load


# NOTE: settings adapted from mcunet supplementary code release
def mcunet_spectrogram_transform(
    waveform: torch.Tensor, resolution: int
) -> torch.Tensor:
    """
    Converts 1D audio to a 2D normalized spectrogram repeated across 3 channels.
    Rewritten in pure PyTorch to avoid massive numpy/librosa CPU bottlenecks.
    """
    sr = 16000
    n_fft = (resolution - 1) * 2
    hop_length = int(sr * 0.01 * 1.0 / resolution * 101)

    window = torch.hamming_window(n_fft)

    spect = torch.stft(
        waveform.squeeze(),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        return_complex=True,
    )

    spect = torch.abs(spect)
    spect = torch.log1p(spect)

    if spect.shape[1] < resolution:
        pad_amount = resolution - spect.shape[1]
        spect = F.pad(spect, (0, pad_amount))
    else:
        spect = spect[:, :resolution]

    spect = spect.unsqueeze(0)

    spect = torch.clamp(spect, max=3.0)
    spect /= 3.0
    spect = (spect * 255).int().float() / 255.0

    return spect.repeat(3, 1, 1)


class MCUNetGSC(torchaudio.datasets.SPEECHCOMMANDS):
    def __init__(
        self, root: str, subset: str, resolution: int, for_calib: bool = False
    ):
        super().__init__(root=root, subset=subset, download=True)
        self.resolution = resolution
        self.is_train = subset == "training"
        self.for_calib = for_calib

        # if self.is_train:
        #     self.freq_mask = torchaudio.transforms.FrequencyMasking(
        #         freq_mask_param=int(resolution * 0.15)
        #     )
        #     self.time_mask = torchaudio.transforms.TimeMasking(
        #         time_mask_param=int(resolution * 0.15)
        #     )

        self.labels = sorted(
            [
                "backward",
                "bed",
                "bird",
                "cat",
                "dog",
                "down",
                "eight",
                "five",
                "follow",
                "forward",
                "four",
                "go",
                "happy",
                "house",
                "learn",
                "left",
                "marvin",
                "nine",
                "no",
                "off",
                "on",
                "one",
                "right",
                "seven",
                "sheila",
                "six",
                "stop",
                "three",
                "tree",
                "two",
                "up",
                "visual",
                "wow",
                "yes",
                "zero",
            ]
        )
        self.label_to_idx = {label: i for i, label in enumerate(self.labels)}

    def __getitem__(self, n):
        waveform, sample_rate, label, speaker_id, utterance_number = (
            super().__getitem__(n)
        )

        if self.is_train and not self.for_calib:
            gain = torch.empty(1).uniform_(0.8, 1.2)
            waveform = waveform * gain

            noise_amp = torch.empty(1).uniform_(0.0, 0.005)
            waveform = waveform + (torch.randn_like(waveform) * noise_amp)

            shift_amount = int(torch.randint(-1600, 1600, (1,)).item())
            if shift_amount > 0:
                waveform = F.pad(
                    waveform[..., :-shift_amount], (shift_amount, 0), value=0.0
                )
            elif shift_amount < 0:
                shift_amount = abs(shift_amount)
                waveform = F.pad(
                    waveform[..., shift_amount:], (0, shift_amount), value=0.0
                )

        spectrogram = mcunet_spectrogram_transform(waveform, self.resolution)

        return spectrogram, self.label_to_idx[label]


#Changed: new class for regression dataset added. Mostly written by GPT
class BiomassDataset(Dataset):
    def __init__(
            self,
            root: str,
            split: str,
            resolution: int =24,
            kfold_id: int = 1
    ):
        self.root = Path(root)
        self.split = split
        self.resolution = resolution
        self.kfold_id = kfold_id


        # Loading of image data from .npz with 297 subplots

        with np.load(self.root / "patches_final.npz") as data:
            X = data["X"]
            y = data["y"]
            ids = data["ids"]
            bands = data["bands"].tolist()

        # load metadata
        # Metadata is merged CSV data with subplot_id,plot_id,soil,biomass_dry_weight_g_m2,kfold_id,role
        metadata = pd.read_csv(self.root / "metadata.csv")
        val_metadata = pd.read_csv(self.root / "val_ids.csv")

        # selecting of fold and role

        fold_data = metadata[
            metadata["kfold_id"] == kfold_id
            ]

        # Original training IDs
        train_full_ids = fold_data[
            fold_data["role"] == "train"
            ]["subplot_id"].to_numpy()

        # Original test IDs
        test_ids = fold_data[
            fold_data["role"] == "test"
            ]["subplot_id"].to_numpy()

        # Validation IDs
        val_ids = val_metadata[
            val_metadata["kfold_id"] == kfold_id
            ]["subplot_id"].to_numpy()


        # excluding of validation from training sample
        train_ids = np.setdiff1d(
            train_full_ids,
            val_ids
        )

        # Select requested split
        if split == "train":
            selected_ids = train_ids

        elif split == "train_full":
            selected_ids = train_full_ids

        elif split == "val":
            selected_ids = val_ids

        elif split == "test":
            selected_ids = test_ids

        else:
            raise ValueError(f"Invalid biomass split: {split}")


        # select image samples by subplots id

        mask = np.isin(ids, selected_ids)

        # select specters of images which will be used

        selected_bands = [
            "Green",
            "Red",
            "RedEdge",
            "NIR",
            "CHM",
            "R",
            "G",
            "B"
        ]

        band_indices = [
            bands.index(band)
            for band in selected_bands
        ]
        # converting to float and scaling of Y
        self.X = X[mask][..., band_indices].astype(np.float32)
        self.ids = ids[mask]
        self.y = y[mask].astype(np.float32)
        self.y /= globals.TARGET_SCALE


        train_mask = np.isin(ids, train_ids)

        X_train = X[train_mask][..., band_indices].astype(
            np.float32
        )

        # Normalization of Green, Red, RedEdge, NIR
        # MAx/Min normalization is used, scale [0;1]
        ms_min = X_train[..., :4].min(axis=(0, 1, 2))
        ms_max = X_train[..., :4].max(axis=(0, 1, 2))

        ms_range = ms_max - ms_min

        ms_range = np.where(
            ms_range > 0,
            ms_range,
            1.0
        )

        self.X[..., :4] = (self.X[..., :4] - ms_min) / ms_range

        self.X[..., :4] = np.clip(
            self.X[..., :4],
            0.0,
            1.0
        )

        # Normalization of CHM
        # There is an outlier of 3.8m CHM and folds with this outlier are overestimated with max/min
        # So quantil normalization is used

        chm_max = max(
            float(np.percentile(X_train[..., 4], 99.9)),
            1e-8
        )

        self.X[..., 4] /= chm_max

        self.X[..., 4] = np.clip(
            self.X[..., 4],
            0.0,
            1.0
        )

        # Nomalization of RGB
        self.X[..., 5:8] /= 255.0

        self.normalization = {
            "bands": selected_bands,
            "ms_min": ms_min.tolist(),
            "ms_max": ms_max.tolist(),
            "ms_range": ms_range.tolist(),
            "chm_max": chm_max,
            "rgb_scale": 255.0
        }


        # get soil_type from metadata

        soil_metadata = metadata[
            ["subplot_id", "soil"]
        ].drop_duplicates()

        soil_map = soil_metadata.set_index(
            "subplot_id"
        )["soil"]

        soil_classes = sorted(
            soil_metadata["soil"].unique()
        )


        soil_to_index = {
            soil: index
            for index, soil in enumerate(soil_classes)
        }

        self.soil_to_index = soil_to_index

        soil_indices = np.array([
            soil_to_index[soil_map.loc[subplot_id]]
            for subplot_id in self.ids
        ])

        # one-hot
        soil_one_hot = np.eye(
            globals.SOIL_CHANNELS,
            dtype=np.float32
        )[soil_indices]

        soil_channels = np.broadcast_to(
            soil_one_hot[:, None, None, :],
            (
                len(self.ids),
                self.X.shape[1],
                self.X.shape[2],
                globals.SOIL_CHANNELS
            )
        )
        #
        self.X = np.concatenate(
            [self.X, soil_channels],
            axis=-1
        )

        self.normalization["soil_to_index"] = soil_to_index



    def __len__(self):
        return len(self.y)
    # Numpy to torch
    def __getitem__(self, index):
        image = torch.from_numpy(self.X[index]).permute(2,0,1).contiguous()
        target = torch.tensor([self.y[index]], dtype=torch.float32)

        return image, target








def _get_cifar10_stratified_indices(
    data_path: str, val_size_per_class: int = 500, seed: int = 1602
):
    base_dataset = CIFAR10(
        root=os.path.join(data_path, "cifar10"), train=True, download=True
    )
    targets = np.array(base_dataset.targets)

    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []

    for class_idx in range(10):
        class_indices = np.where(targets == class_idx)[0]
        rng.shuffle(class_indices)

        val_indices.extend(class_indices[:val_size_per_class].tolist())
        train_indices.extend(class_indices[val_size_per_class:].tolist())

    return train_indices, val_indices


def get_datasets(dataset_name: str, resolution: int = 144, for_calib: bool = False, kfold_id: int = 1):


    DATA_PATH = os.environ.get("DATA_PATH", "data/")

    #Changed:Biomass set adjustments
    if dataset_name.startswith("biomass_"):
        split = dataset_name.removeprefix("biomass_")

        return BiomassDataset(
            root=DATA_PATH,
            split=split,
            resolution=resolution,
            kfold_id=kfold_id,

        )

    is_cifar = "cifar" in dataset_name
    is_vww = "vww" in dataset_name

    # standard normalization for everyone
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    train_transform_list = []
    if for_calib:
        train_transform_list = [transforms.Resize((resolution, resolution))]
    elif is_cifar:
        # autoAugment
        # train_transform_list = [
        #     transforms.RandomCrop(resolution, padding=4),
        #     transforms.RandomHorizontalFlip(),
        #     transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
        # ]

        # deutel paper
        train_transform_list = [
            transforms.Resize((resolution, resolution)),
            transforms.RandomCrop(resolution, padding=int(resolution // 8)),
            transforms.RandomHorizontalFlip(),
        ]
    elif is_vww:
        train_transform_list = [
            transforms.Resize((resolution, resolution)),
            transforms.RandomAffine(
                degrees=10,
                translate=(
                    0.05,
                    0.05,
                ),
                scale=(0.9, 1.1),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
        ]

    train_transform_list += [transforms.ToTensor(), normalize]
    # if is_vww:
    #     train_transform_list += [transforms.RandomErasing(p=0.15)]
    train_transform = transforms.Compose(train_transform_list)

    val_transform = transforms.Compose(
        [
            transforms.Resize(
                (resolution, resolution)
            ),  # center crop might exclude the person
            transforms.ToTensor(),
            normalize,
        ]
    )

    vww_root = os.path.join(DATA_PATH, "coco", "all2014")

    dataset_registry = {
        "vww_train_full": lambda: pyvww.pytorch.VisualWakeWordsClassification(
            root=vww_root,
            annFile=os.path.join(DATA_PATH, "vww", "instances_train.json"),
            transform=train_transform,
        ),
        "vww_train_split": lambda: pyvww.pytorch.VisualWakeWordsClassification(
            root=vww_root,
            annFile=os.path.join(
                DATA_PATH, "vww", "instances_train_without_new_val.json"
            ),
            transform=train_transform,
        ),
        "vww_val_out_of_train": lambda: pyvww.pytorch.VisualWakeWordsClassification(
            root=vww_root,
            annFile=os.path.join(DATA_PATH, "vww", "instances_val_out_of_train.json"),
            transform=val_transform,
        ),
        "vww_val_official": lambda: pyvww.pytorch.VisualWakeWordsClassification(
            root=vww_root,
            annFile=os.path.join(DATA_PATH, "vww", "instances_val.json"),
            transform=val_transform,
        ),
        "gsc_train": lambda: MCUNetGSC(
            root=os.path.join(DATA_PATH, "gsc"),
            subset="training",
            resolution=resolution,
            for_calib=for_calib,
        ),
        "gsc_val": lambda: MCUNetGSC(
            root=os.path.join(DATA_PATH, "gsc"),
            subset="validation",
            resolution=resolution,
            for_calib=for_calib,
        ),
        "gsc_test": lambda: MCUNetGSC(
            root=os.path.join(DATA_PATH, "gsc"),
            subset="testing",
            resolution=resolution,
            for_calib=for_calib,
        ),
        "cifar10_train_full": lambda: CIFAR10(
            root=os.path.join(DATA_PATH, "cifar10"),
            train=True,
            download=True,
            transform=train_transform,
        ),
        "cifar10_train": lambda: torch.utils.data.Subset(
            CIFAR10(
                root=os.path.join(DATA_PATH, "cifar10"),
                train=True,
                download=True,
                transform=train_transform,
            ),
            indices=_get_cifar10_stratified_indices(DATA_PATH, seed=1602)[0],
        ),
        "cifar10_val": lambda: torch.utils.data.Subset(
            CIFAR10(
                root=os.path.join(DATA_PATH, "cifar10"),
                train=True,
                download=True,
                transform=val_transform,
            ),
            indices=_get_cifar10_stratified_indices(DATA_PATH, seed=1602)[1],
        ),
        "cifar10_test": lambda: CIFAR10(
            root=os.path.join(DATA_PATH, "cifar10"),
            train=False,
            download=True,
            transform=val_transform,
        ),
    }

    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        if dataset_name not in dataset_registry:
            raise ValueError(
                f"Dataset '{dataset_name}' not recognized. Available datasets: {list(dataset_registry.keys())}"
            )

        dataset = dataset_registry[dataset_name]()

    return dataset


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loaders(
    dataset_type: str,
    split: str,
    resolution: int,
    batch_size: int,
    workers: int = globals.NUM_WORKERS,
    seed: int = 1602,
    for_calib: bool = False,
    kfold_id: int = 1,
):
    """
    build loader and wrap into hopefully deterministic pytorch loader
    """
    split = split.lower()

    if dataset_type == "vww":
        if split == "train":
            ds_name = "vww_train_split"
        elif split == "train_full":
            ds_name = "vww_train_full"
        elif split == "val":
            ds_name = "vww_val_out_of_train"
        elif split == "test":
            ds_name = "vww_val_official"
        else:
            raise ValueError(f"Invalid split '{split}' for dataset '{dataset_type}'")
    elif dataset_type == "gsc":
        if split == "train":
            ds_name = "gsc_train"
        elif split == "train_full":  # NOTE: its ugly but i dont care right now
            ds_name = "gsc_train"
        elif split == "val":
            ds_name = "gsc_val"
        elif split == "test":
            ds_name = "gsc_test"
        else:
            raise ValueError(f"Invalid split '{split}' for dataset '{dataset_type}'")
    elif dataset_type == "cifar":
        if split == "train":
            ds_name = "cifar10_train"
        elif split == "train_full":
            ds_name = "cifar10_train_full"
        elif split == "val":
            ds_name = "cifar10_val"
        elif split == "test":
            ds_name = "cifar10_test"
        else:
            raise ValueError(f"Invalid split '{split}' for dataset '{dataset_type}'")

    #Changed: Biomass dataset
    elif dataset_type == "biomass":

        if split in ["train", "train_full", "val", "test"]:
            ds_name = f"biomass_{split}"

        else:
            raise ValueError(
                f"Invalid split '{split}' "
                f"for dataset '{dataset_type}'"
            )
    # Changed: kfold_id argument added
    dataset = get_datasets(ds_name, resolution=resolution, for_calib=for_calib, kfold_id=kfold_id)

    g = torch.Generator()
    g.manual_seed(seed)

    kwargs = {
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "generator": g,
    }

    # NOTE: shuffle to true if train loader
    is_train = (split == "train") or (split == "train_full")

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=is_train, **kwargs
    )

    return loader
