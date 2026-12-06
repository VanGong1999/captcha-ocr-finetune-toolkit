"""Small-batch adaptation without destroying pretrained BatchNorm statistics."""
import paddle


def restart_schedule(scheduler, learning_rate):
    scheduler.set_state_dict({'last_epoch': 0, 'last_lr': float(learning_rate)})


def freeze_batchnorm_statistics(model):
    def before_forward(layer, inputs):
        for child in layer.sublayers():
            if isinstance(child, (paddle.nn.BatchNorm1D, paddle.nn.BatchNorm2D, paddle.nn.BatchNorm3D)):
                child.eval()
    model.register_forward_pre_hook(before_forward)
    return model
