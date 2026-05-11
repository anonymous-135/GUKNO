from configs.common import get_config as get_common_config
import ml_collections

"""
The parameters reported for KdV in the "Supplementary Information for 'Learning Hamiltonian Neural Koopman operator and
simultaneously sustaining and discovering conservation law'" [https://journals.aps.org/prresearch/supplemental/10.1103/PhysRevResearch.6.L012031/Supplemental_Information.pdf]
and the GitHub repository [https://github.com/jingddong-zhang/HNKO-Learning-Hamiltonian-neural-Koopman-operator/blob/main/KdV_64D/koopman_kdv_lift.py].
"""


def get_config():
    """Get the default hyperparameter configuration."""
    config = get_common_config()
    config.model = "HNKO"

    config.optim = optim = ml_collections.ConfigDict()
    optim.learning_rate = 1e-3
    optim.optimizer = "adam"
    optim.lr_schedule = "cosine"
    optim.warmup_steps = 1000
    optim.max_norm = 50.0
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.kernel_init = "xavier_normal"
    arch.koopman_dim = 84
    arch.r = 251.85 # computed from data, like in github repo: np.mean(np.max(np.sum(true_y**2,axis=2),axis=1)))
    arch.q = 42
    arch.dt = None
    arch.koopman_steps = None
    arch.stiefel_method = "exp"

    arch.encoder_args = {
        "num_layers" : 4,  # 64 -> 120, 120 -> 120, 120 -> 120, 120 -> 84
        "hidden_dim" : 120,
        "activation" : "tanh",
    }
    arch.decoder_args = {
        "num_layers" : 3,
        "hidden_dim" : 120,
        "activation" : "tanh",
    }

    config.dataloader.noise = 0.03

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    loss_fn.koopman_steps = 3
    loss_fn.repeat_steps = 1
    loss_fn.weights = weights = ml_collections.ConfigDict()
    weights.autoencoder_loss = 1.0
    weights.koop_loss = 1.0
    weights.sphere_loss = 1.0
    weights.deg_loss = 1.0

    return config
