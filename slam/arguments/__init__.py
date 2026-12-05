#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

class SLAMParameters():
    """Fixed settings shared by the tracker, the mapper and the loop closing"""

    def __init__(self):
        ## Model parameters ##
        self.sh_degree = 0
        
        ## Pipeline parameters ##
        
        ## Optimization parameters ##
        self.position_lr_init = 0.0000016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 10_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.lambda_dssim = 0.2
        self.semantic_feature_lr = 0.001
