"""Pose graph of the keyframes (GTSAM): a prior on the first keyframe, odometry factors and loop factors."""
import numpy as np
import gtsam


def getGraphNodePose(graph, idx):
    pose_out = np.eye(4, 4)
    pose = graph.atPose3(gtsam.symbol('x', idx))
    pose_out[:3, 3] = np.array([pose.x(), pose.y(), pose.z()])
    pose_out[:3, :3] = pose.rotation().matrix()
    return pose_out


class PoseGraphManager:
    def __init__(self, loop_noise):
        self.prior_cov = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6]))
        self.const_cov = np.array([1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3])
        self.const_cov_loop = np.array([loop_noise, loop_noise, loop_noise, loop_noise, loop_noise, loop_noise])
        self.odom_cov = gtsam.noiseModel.Diagonal.Sigmas(self.const_cov)
        self.loop_cov = gtsam.noiseModel.Diagonal.Sigmas(self.const_cov_loop)

        self.graph_factors = gtsam.NonlinearFactorGraph()
        self.graph_values = gtsam.Values()
        self.opt_param = gtsam.LevenbergMarquardtParams()
        self.graph_optimized = None

    def addPriorFactor(self, idx, pose):
        self.graph_values.insert(gtsam.symbol('x', idx), gtsam.Pose3(pose))
        self.graph_factors.add(gtsam.PriorFactorPose3(gtsam.symbol('x', idx), gtsam.Pose3(pose), self.prior_cov))

    def addOdometryFactor(self, idx_1, idx_2, relative_T, initial_T):
        """Odometry factor between consecutive keyframes, which also inserts the initial value of idx_2."""
        self.graph_values.insert(gtsam.symbol('x', idx_2), gtsam.Pose3(initial_T))
        self.graph_factors.add(gtsam.BetweenFactorPose3(gtsam.symbol('x', idx_1), gtsam.symbol('x', idx_2),
                                                        gtsam.Pose3(relative_T), self.odom_cov))

    def addOdometryFactor_re(self, idx_1, idx_2, relative_T):
        """Odometry factor between two keyframes that already have values."""
        self.graph_factors.add(gtsam.BetweenFactorPose3(gtsam.symbol('x', idx_1), gtsam.symbol('x', idx_2),
                                                        gtsam.Pose3(relative_T), self.odom_cov))

    def addLoopFactor(self, idx_1, idx_2, relative_T):
        self.graph_factors.add(gtsam.BetweenFactorPose3(gtsam.symbol('x', idx_1), gtsam.symbol('x', idx_2),
                                                        gtsam.Pose3(relative_T), self.loop_cov))

    def optimizePoseGraph(self):
        self.graph_optimized = gtsam.LevenbergMarquardtOptimizer(self.graph_factors, self.graph_values, self.opt_param).optimize()

    def getValues(self, num_values):
        return [getGraphNodePose(self.graph_optimized, i) for i in range(num_values)]
