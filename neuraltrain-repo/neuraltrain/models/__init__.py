# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# flake8: noqa: F401
# ruff: noqa: F401

# Import modules to ensure configs are registered with DiscriminatedModel
from . import bendr as _bendr  # noqa: F401
from . import common as _common  # noqa: F401
from . import conformer as _conformer  # noqa: F401
from . import conv_transformer as _conv_transformer  # noqa: F401
from . import diffusion_prior as _diffusion_prior  # noqa: F401
from . import fmri_mlp as _fmri_mlp  # noqa: F401
from . import freqbandnet as _freqbandnet  # noqa: F401
from . import green as _green  # noqa: F401
from . import labram as _labram  # noqa: F401
from . import linear as _linear  # noqa: F401
from . import luna as _luna  # noqa: F401
from . import mae as _mae  # noqa: F401
from . import preprocessor as _preprocessor  # noqa: F401
from . import reve as _reve  # noqa: F401
from . import simpleconv as _simpleconv  # noqa: F401
from . import simplerconv as _simplerconv  # noqa: F401
from . import sit as _sit  # noqa: F401
from . import transformer as _transformer  # noqa: F401
from .base import BaseBrainModelConfig as BaseBrainModelConfig
from .base import BaseModelConfig as BaseModelConfig  # used for configs
from .base import BrainModelBuildContext as BrainModelBuildContext
from .simpleconv import SimpleConvTimeAgg as SimpleConvTimeAgg
from . import cnn1d_pose as _cnn1d_pose  # noqa: F401

from . import ulhm_pose as _ulhm_pose  # noqa: F401 

from . import st_tcn_pose as _StTcnPoseModel  # noqa: F401
from . import neuraldrive_pose as _NeuralDrivePose

from . import st_lstm_pose as _StLstmPoseModel  # noqa: F401
from . import st_tcn_pose_cmixup as _StTcnPoseCMixupModel  # noqa: F401  (StTcnPose + C-Mixup)
from . import st_pose_transformer as _StPoseTransformerModel  # noqa: F401  (trunk + Conformer encoder, angle head)
from . import st_vel_transformer as _StVelTransformerModel  # noqa: F401  (same trunk, velocity decoder)
from . import emg_vel_transformer as _EmgVelTransformerModel  # noqa: F401  (StVelTransformer with a raw-signal channel gate)
from . import ca_emgmamba as _CaEmgMambaModel  # noqa: F401  (CNN + channel attention + bidirectional Mamba, pose/vel heads)
from . import ca_emgmamba_cmixup as _CaEmgMambaCMixupModel  # noqa: F401  (CaEmgMamba + C-Mixup training)
from . import emgformer as _EmgFormerModel  # noqa: F401  (EgoEMG EMGFormer: TDS featurizer + RoPE Transformer, optional zero-phase filter)
from . import selfattmamba as _SelfAttMambaModel  # noqa: F401  (per-electrode CNN + electrode self-attention + bidirectional Mamba, MLP head)
from . import selfattmamba_cond as _SelfAttMambaCondModel  # noqa: F401  (SelfAttMamba + REACT-style user conditioning: FiLM from calibration clips)
from . import chanattmamba as _ChanAttMambaModel  # noqa: F401  (SelfAttMamba with the SE/ECA channel-attention gate in place of electrode self-attention)
