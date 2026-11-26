"""Construct models from explicitly tagged checkpoints; old files are MLPs."""

from flow_model import FlowMatchingModel


def build_model(model_type, model_kwargs):
    if model_type == 'mlp':
        return FlowMatchingModel(**model_kwargs)
    if model_type == 'unet_attention':
        from unet_flow_model import UNetFlowMatchingModel
        return UNetFlowMatchingModel(**model_kwargs)
    raise ValueError(f'Unknown model_type: {model_type}')


def model_from_checkpoint(checkpoint):
    model = build_model(checkpoint.get('model_type', 'mlp'), checkpoint['model_kwargs'])
    model.load_state_dict(checkpoint['model'])
    return model
