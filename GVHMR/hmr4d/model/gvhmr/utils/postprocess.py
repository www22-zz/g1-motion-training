import torch
from torch.cuda.amp import autocast
from pytorch3d.transforms import (
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)

import hmr4d.utils.matrix as matrix
from hmr4d.utils.ik.ccd_ik import CCD_IK
from hmr4d.utils.geo_transform import get_sequence_cammat, transform_mat, apply_T_on_points
from hmr4d.utils.net_utils import gaussian_smooth
from hmr4d.model.gvhmr.utils.endecoder import EnDecoder

from hmr4d.utils.wis3d_utils import make_wis3d, add_motion_as_lines

# =============================================================================
# 推理后处理（只修 transl / body_pose，不动 betas）：
#   1) pp_static_joint      —— 相机在动：用"支撑脚/手腕应当静止"修正全局平移漂移
#   2) pp_static_joint_cam  —— 相机静止（demo 传 -s）：额外用"相机不动"先验，修得更狠
#   3) process_ik           —— 用 IK 微调 body_pose，让脚踩在"应当静止"的位置上
#
# 核心直觉：网络判定为"静止"的关节（踩地的脚），帧间位移本应为 0；
#          实测到的位移就是全局轨迹的漂移误差，把它从根平移里逐帧扣掉，人就不"漂"、脚不滑。
# =============================================================================


@autocast(enabled=False)  # 强制 FP32：softmax / clamp / 除法在 fp16 下容易出数值问题
def pp_static_joint(outputs, endecoder: EnDecoder, fps=30):
    """相机可能在动：只用"静止关节不应移动"一条先验修正全局 transl"""
    # Global FK：SMPL 参数 → 世界系 3D 关节位置 (B, L, J, 3)
    pred_w_j3d = endecoder.fk_v2(**outputs["pred_smpl_params_global"])
    L = pred_w_j3d.shape[1]
    joint_ids = [7, 10, 8, 11, 20, 21]  # [L_Ankle, L_foot, R_Ankle, R_foot, L_wrist, R_wrist] 可能触地/触物的 6 个关节
    pred_j3d_static = pred_w_j3d.clone()[:, :, joint_ids]  # (B, L, 6, 3) 只看这 6 个关节

    ######## update overall movement with static info, and make displacement ~[0,0,0]
    # 这些关节的帧间位移：静止的话理想值为 0，非 0 部分就是漂移
    pred_j_disp = pred_j3d_static[:, 1:] - pred_j3d_static[:, :-1]  # (B, L-1, 6, 3)

    static_conf_logits = outputs["static_conf_logits"][:, :-1].clone()  # 去掉最后一帧：帧间差分只有 L-1 个 # avoid non-contact frame
    static_label_ = static_conf_logits > 0  # (B, L-1, 6) logit>0 即概率>0.5，判定该关节此帧静止
    # 给"非静止"关节减 1e6：下面 softmax 后权重≈0（fp16 表示不了这么小的数，先转 float）
    static_conf_logits = static_conf_logits.float() - (~static_label_ * 1e6)  # fp16 cannot go through softmax
    is_static = static_label_.sum(dim=-1) > 0  # (B, L-1) 这一帧是否至少有一个静止关节

    # 在关节维(倒数第2维)做 softmax：静止关节按置信度归一化加权（权重和=1，非静止≈0）
    pred_disp = pred_j_disp * static_conf_logits[..., None].softmax(dim=-2)  # (B, L-1, 6, 3)
    pred_disp = pred_disp * is_static[..., None, None]  # 没有任何静止关节的帧不修正
    pred_disp = pred_disp.sum(-2)  # (B, L-1, 3) 加权平均位移 = 该帧"不该发生"的整体漂移
    ####################

    # Overwrite results: 从轨迹里把漂移逐帧扣掉
    if False:  # for-loop 参考实现，直观但慢，保留作说明
        post_w_transl = outputs["pred_smpl_params_global"]["transl"].clone()  # (B, L, 3)
        for i in range(1, L):
            post_w_transl[:, i:] -= pred_disp[:, i - 1 : i]  # 第 i-1 帧的漂移影响第 i 帧起的所有帧
    else:  # vectorized 上面循环的向量化等价写法："位移减漂移后从第 0 帧重新累加"
        pred_w_transl = outputs["pred_smpl_params_global"]["transl"].clone()  # (B, L, 3)
        pred_w_disp = pred_w_transl[:, 1:] - pred_w_transl[:, :-1]  # (B, L-1, 3) 根平移的帧间位移
        pred_w_disp_new = pred_w_disp - pred_disp  # 扣掉漂移
        post_w_transl = torch.cumsum(torch.cat([pred_w_transl[:, :1], pred_w_disp_new], dim=1), dim=1)  # 从第 0 帧位置重新累加
        # 只平滑水平方向 x/z（传入的是 (B,L) 的单坐标切片，沿时间维平滑）；y 交给下面落地对齐
        post_w_transl[..., 0] = gaussian_smooth(post_w_transl[..., 0], sigma=3 * fps / 30, dim=-1)
        post_w_transl[..., 2] = gaussian_smooth(post_w_transl[..., 2], sigma=3 * fps / 30, dim=-1)

    # Put the sequence on the ground by -min(y), this does not consider foot height, for o3d vis
    # 新旧 transl 的差同步挪关节（保持身体相对几何不变），再用全局最低关节的 y 当地面
    post_w_j3d = pred_w_j3d - pred_w_transl.unsqueeze(-2) + post_w_transl.unsqueeze(-2)
    ground_y = post_w_j3d[..., 1].flatten(-2).min(dim=-1)[0]  # (B,)  Minimum y value
    post_w_transl[..., 1] -= ground_y  # 整段下移使最低点贴 y=0（世界系 Y 轴向上）

    return post_w_transl


@autocast(enabled=False)
def pp_static_joint_cam(outputs, endecoder: EnDecoder, fps=30):
    """Use static joint and static camera assumption to postprocess the global transl
    相机静止时用：先拿"静态相机观测"校正世界轨迹漂移，再做静止关节修正"""
    # input
    pred_smpl_params_incam = outputs["pred_smpl_params_incam"].copy()  # copy：下面要平滑它的 transl，避免污染 outputs
    pred_smpl_params_global = outputs["pred_smpl_params_global"]
    static_conf_logits = outputs["static_conf_logits"].clone()[:, :-1]  # (B, L-1, J) 配合帧间差分
    joint_ids = [7, 10, 8, 11, 20, 21]  # [L_Ankle, L_foot, R_Ankle, R_foot, L_wrist, R_wrist]
    B, L = pred_smpl_params_incam["transl"].shape[:2]
    assert B == 1  # 下面的 for 循环有逐帧累积依赖，只能单样本处理

    # FK：世界系 / 相机系关节各算一套
    pred_w_j3d = endecoder.fk_v2(**pred_smpl_params_global)  # (B, L, J, 3)
    # smooth incam results, as this could be noisy
    pred_smpl_params_incam["transl"] = gaussian_smooth(pred_smpl_params_incam["transl"], sigma=5 * fps / 30, dim=-2)  # 保持平滑窗口的实际时长
    pred_c_j3d = endecoder.fk_v2(**pred_smpl_params_incam)  # (B, L, J, 3) 相机系关节

    # compute T_c2w (static) from first frame
    # 相机静止 ⇒ 相机→世界变换 T_c2w 全程恒定，用第 0 帧标定一次
    R_gv = axis_angle_to_matrix(pred_smpl_params_global["global_orient"][:, 0])  # (B, 3, 3) 第 0 帧根朝向（世界系）
    R_c = axis_angle_to_matrix(pred_smpl_params_incam["global_orient"][:, 0])  # (B, 3, 3) 第 0 帧根朝向（相机系）
    R_c2w = R_gv @ R_c.mT  # (B, 3, 3) 同一个根朝向在两套系下表示不同，相除得两系间旋转
    # 平移：让根位置在第 0 帧重合：t = w_root - R @ c_root
    t_c2w = pred_w_j3d[:, 0, 0] - torch.einsum("bij,bj->bi", R_c2w, pred_c_j3d[:, 0, 0])  # (B, 3)
    T_c2w = transform_mat(R_c2w, t_c2w)  # (B, 4, 4) 拼 4x4 变换矩阵
    pred_c_j3d_in_w = apply_T_on_points(pred_c_j3d, T_c2w[:, None])  # 相机系关节搬到世界系 = "静态相机看到的位置"（基准）

    # 1. Make transl similar to incam  第一步：世界轨迹向相机观测对齐
    post_w_transl = pred_smpl_params_global["transl"].clone()  # (B, L, 3)
    post_w_j3d = pred_w_j3d.clone()  # (B, L, J, 3) 随 transl 同步更新，供第二步使用
    cp_thr = torch.tensor([0.25, 0.25, 0.25]).to(post_w_j3d)  # Only update very bad pred 偏差 <25cm 视为噪声，不修
    for i in range(1, L):
        cp_diff = post_w_j3d[:, i, 0] - pred_c_j3d_in_w[:, i, 0]  # (B, 3) 根位置：世界轨迹 vs 相机观测
        cp_diff = cp_diff * ~((cp_diff > -cp_thr) * (cp_diff < cp_thr))  # 只保留超阈值的偏差
        max_correction = 0.02 * 30 / fps
        cp_diff = torch.clamp(cp_diff, -max_correction, max_correction)  # 按时间步调整修正上限
        post_w_transl[:, i:] -= cp_diff  # 从第 i 帧起整体扣除（漂移是累积的，影响之后所有帧）
        post_w_j3d[:, i:] -= (cp_diff)[:, None, None]  # 关节位置同步扣除

    # 2. Make stationary joint stay stationary  第二步：静止关节修正（思路同 pp_static_joint，写法更保守）
    # pred_j3d_static = pred_w_j3d.clone()[:, :, joint_ids]  # (B, L, J, 3)
    pred_j3d_static = post_w_j3d[:, :, joint_ids]  # (B, L, 6, 3) 用第一步更新后的关节
    pred_j_disp = pred_j3d_static[:, 1:] - pred_j3d_static[:, :-1]  # (B, L-1, 6, 3) 帧间位移

    static_label = static_conf_logits.sigmoid() > 0.8  # (B, L-1, 6) 概率>0.8 的高阈值（pp_static_joint 用的是 0.5）
    static_label_sumJ = static_label.sum(-1, keepdim=True)  # (B, L-1, 1) 每帧有几个静止关节
    static_label_sumJ = torch.clamp_min(static_label_sumJ, 1)  # replace 0 with 1 防除零：0 个时分子也是 0，均值自然为 0
    pred_disp_sumJ = (pred_j_disp * static_label[..., None]).sum(-2)  # (B, L-1, 3) 静止关节位移之和
    pred_disp = pred_disp_sumJ / static_label_sumJ  # (B, L-1, 3) 算术平均（不按置信度加权）
    pred_disp[:, :, 1] = 0  # do not modify y  y 方向交给落地对齐，不动

    # Overwrite results (for-loop) 逐帧扣漂移（有累积依赖，没法向量化）
    for i in range(1, L):
        post_w_transl[:, i:] -= pred_disp[:, [i - 1]]
        post_w_j3d[:, i:] -= pred_disp[:, [i - 1], None]

    # Put the sequence on the ground by -min(y), this does not consider foot height, for o3d vis
    ground_y = post_w_j3d[..., 1].flatten(-2).min(dim=-1)[0]  # (B,)  Minimum y value
    post_w_transl[..., 1] -= ground_y  # 贴地：全序列最低点 y=0

    return post_w_transl


@autocast(enabled=False)
def process_ik(outputs, endecoder, fps=30):
    """用 IK 微调 body_pose：让脚/手落在"应当静止"的目标位置上（配合上面修正过的 transl）"""
    static_conf = outputs["static_conf_logits"].sigmoid()  # (B, L, J) 静止概率
    # get_intermediate=True：额外返回各关节局部变换 local_mat 和全局旋转 post_w_mat
    post_w_j3d, local_mat, post_w_mat = endecoder.fk_v2(**outputs["pred_smpl_params_global"], get_intermediate=True)

    # sebas rollout merge 构造 IK 目标：静止置信度高 → 目标钉在上一帧位置；否则目标=当前预测
    joint_ids = [7, 10, 8, 11, 20, 21]  # [L_Ankle, L_foot, R_Ankle, R_foot, L_wrist, R_wrist]
    post_target_j3d = post_w_j3d.clone()
    for i in range(1, post_w_j3d.size(1)):
        prev = post_target_j3d[:, i - 1, joint_ids]  # 取"已修正过"的上一帧目标（故必须逐帧循环）
        this = post_w_j3d[:, i, joint_ids]
        c_prev = static_conf[:, i - 1, :, None]  # 上一帧的静止概率当混合权重
        if fps != 30:
            c_prev = c_prev.pow(30 / fps)  # Preserve the blend's approximate time constant.
        post_target_j3d[:, i, joint_ids] = prev * c_prev + this * (1 - c_prev)  # 概率越高越"钉住不动"

    # ik 对四条运动链分别解 CCD 逆运动学
    global_rot = matrix.get_rotation(post_w_mat)  # 各关节全局旋转矩阵
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]  # SMPL 骨架父子关系表
    left_leg_chain = [0, 1, 4, 7, 10]  # 骨盆-左髋-左膝-左踝-左脚
    right_leg_chain = [0, 2, 5, 8, 11]  # 骨盆-右髋-右膝-右踝-右脚
    left_hand_chain = [9, 13, 16, 18, 20]  # 胸-左锁骨-左肩-左肘-左腕
    right_hand_chain = [9, 14, 17, 19, 21]  # 胸-右锁骨-右肩-右肘-右腕

    def ik(local_mat, target_pos, target_rot, target_ind, chain):
        """对一条链解 IK：转关节角让末端关节向目标位置/朝向靠拢，结果写回 local_mat"""
        local_mat = local_mat.clone()
        IK_solver = CCD_IK(  # CCD：迭代调整链上关节角的逆运动学算法
            local_mat,
            parents,
            target_ind,
            target_pos,
            target_rot,
            kinematic_chain=chain,
            max_iter=2,  # 只做微调，不追求完全到位（避免姿态被拉变形）
        )

        chain_local_mat = IK_solver.solve()
        chain_rotmat = matrix.get_rotation(chain_local_mat)
        local_mat[:, :, chain[1:], :-1, :-1] = chain_rotmat[:, :, 1:]  # 只替换链上关节的旋转块（不动平移/缩放）
        return local_mat

    # 腿以踝+脚两个点为目标，手以腕一个点为目标，依次求解（每次在上一次结果上继续）
    local_mat = ik(local_mat, post_target_j3d[:, :, [7, 10]], global_rot[:, :, [7, 10]], [3, 4], left_leg_chain)
    local_mat = ik(local_mat, post_target_j3d[:, :, [8, 11]], global_rot[:, :, [8, 11]], [3, 4], right_leg_chain)
    local_mat = ik(local_mat, post_target_j3d[:, :, [20]], global_rot[:, :, [20]], [4], left_hand_chain)
    local_mat = ik(local_mat, post_target_j3d[:, :, [21]], global_rot[:, :, [21]], [4], right_hand_chain)

    # 从 IK 后的局部变换取旋转，转回 axis-angle 格式的 body_pose
    body_pose = matrix_to_axis_angle(matrix.get_rotation(local_mat[:, :, 1:]))  # (B, L, J-1, 3, 3) [:, :, 1:] 去掉根关节
    body_pose = body_pose.flatten(2)  # (B, L, (J-1)*3) 展平成 63 维

    return body_pose
