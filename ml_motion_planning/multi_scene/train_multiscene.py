"""Train the existing Flow Matching model on the completed-scene snapshot."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE / 'data/splits_completed_164')
    parser.add_argument('--architecture', choices=['mlp', 'unet_attention'], default='mlp')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    import torch
    import train_flow as training

    training.MODEL_TYPE = args.architecture
    if args.architecture == 'unet_attention':
        training.MODEL_KWARGS = dict(channels=64, emb=128, heads=4)
    if args.output is None:
        folder = 'flow_completed_164' if args.architecture == 'mlp' else 'flow_unet_attention_164'
        args.output = HERE / 'runs' / folder

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; activate the GPU training environment.')
    training.TRAIN_PATH = args.data.resolve() / 'train_dataset.npz'
    training.VAL_PATH = args.data.resolve() / 'val_dataset.npz'
    for path in (training.TRAIN_PATH, training.VAL_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=True)
    training.MODEL_PATH = args.output.resolve() / 'flow_model.pth'
    if training.MODEL_PATH.exists():
        raise FileExistsError('Checkpoint exists; select a fresh --output directory.')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('Architecture:', training.MODEL_TYPE, flush=True)
    print('Training data:', training.TRAIN_PATH, flush=True)
    print('Validation data:', training.VAL_PATH, flush=True)
    print('Checkpoint:', training.MODEL_PATH, flush=True)
    training.main()


if __name__ == '__main__':
    main()
