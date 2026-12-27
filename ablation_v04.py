import pickle, numpy as np
import eval_v04
from vision_estimator import VisionEstimator
b=pickle.load(open('bc_policy_v0.3.pkl','rb'))

# 消融1: 速度观测置零
orig_update = VisionEstimator.update
def update_zero_vel(self, target_true, stage_name, grip_q):
    est, vel = orig_update(self, target_true, stage_name, grip_q)
    return est, np.zeros(3)
VisionEstimator.update = update_zero_vel
res = eval_v04.evaluate_v04(b['policy'],b['scaler_x'],b['scaler_y'],n=20,seed=999)
print('ABLATION zero_vel lift',np.mean([r['lifted'] for r in res]),'place',np.mean([r['placed'] for r in res]),flush=True)
VisionEstimator.update = orig_update

# 消融2: 目标区用真值（方块仍视觉）
orig_init = VisionEstimator.init_target
def init_truth(self, target_true, n=5):
    self.target_est = np.asarray(target_true,dtype=float)
    return self.target_est
VisionEstimator.init_target = init_truth
res = eval_v04.evaluate_v04(b['policy'],b['scaler_x'],b['scaler_y'],n=20,seed=999)
print('ABLATION truth_target lift',np.mean([r['lifted'] for r in res]),'place',np.mean([r['placed'] for r in res]),flush=True)
