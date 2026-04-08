import h5py
import numpy as np
from tqdm import tqdm

def cosine_sim(a, b):
    """
    高性能余弦相似度计算（矩阵版，无循环）
    a: 用户向量 (U, D)
    b: 专业向量 (M, D)
    return: 相似度矩阵 (U, M)
    """
    # L2归一化
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    # 矩阵乘法得到所有相似度
    return np.matmul(a_norm, b_norm.T)

def topk_projection(user_embs, major_embs, k=10):
    """
    论文核心：Top-K 语义投影
    返回：每个用户Top-K专业索引 + 对应向量
    """
    sim_matrix = cosine_sim(user_embs, major_embs)
    # 取相似度最高的K个索引
    topk_indices = np.argsort(-sim_matrix, axis=1)[:, :k]
    # 取出对应的专业向量
    U, D = user_embs.shape[0], major_embs.shape[1]
    topk_embs = np.zeros((U, k, D), dtype=np.float32)
    for i in range(U):
        topk_embs[i] = major_embs[topk_indices[i]]
    return topk_indices, topk_embs

def load_embedding(file_path):
    """读取三级专业语义向量"""
    with h5py.File(file_path, 'r') as f:
        return f['embs'][:]

def save_projection(file_path, user_ids, topk_idx, topk_embs):
    """保存投影结果：用户ID + Top-K专业索引 + Top-K向量"""
    with h5py.File(file_path, 'w') as f:
        f.create_dataset('user_id', data=user_ids, dtype='int32')
        f.create_dataset('topk_index', data=topk_idx, dtype='int32')
        f.create_dataset('topk_embs', data=topk_embs, dtype='float32')
    print(f" 保存完成：{file_path} | 形状 {topk_embs.shape}")

def main():
    # ===================== 1. 加载用户向量（来自 make_user_embs.py）=====================
    print("🔍 加载用户行为聚合向量...")
    with h5py.File("/Volumes/study/AI_edu/bert/user_item_emb/user_item_emb.h5", "r") as f:
        user_ids = f["user_id"][:]
        user_embs = f["user_embs"][:]
    print(f"用户数量：{len(user_ids)} | 向量维度：{user_embs.shape}")

    # ===================== 2. 加载三级专业语义库（来自 bert_emb.py）=====================
    print("\n 加载三级专业语义空间...")
    level1_embs = load_embedding("/Volumes/study/AI_edu/bert/level1_embs.h5")  # 大类
    level2_embs = load_embedding("/Volumes/study/AI_edu/bert/level2_embs.h5")  # 专业
    level3_embs = load_embedding("/Volumes/study/AI_edu/bert/level3_embs.h5")  # 学科
    print("\n 加载三级专业语义空间完成")

    # ===================== 3. 论文核心：行为序列 → 三级专业空间投影 =====================
    print("\n开始投影：Level 1（大类）")
    l1_idx, l1_embs = topk_projection(user_embs, level1_embs)

    print("\n 开始投影：Level 2（专业）")
    l2_idx, l2_embs = topk_projection(user_embs, level2_embs)

    print("\n 开始投影：Level 3（学科）")
    l3_idx, l3_embs = topk_projection(user_embs, level3_embs)

    # ===================== 4. 保存最终投影结果 =====================
    print("\n 保存结果...")
    save_projection("user_level1_top10.h5", user_ids, l1_idx, l1_embs)
    save_projection("user_level2_top10.h5", user_ids, l2_idx, l2_embs)
    save_projection("user_level3_top10.h5", user_ids, l3_idx, l3_embs)

    print("\n 全部完成！")

if __name__ == "__main__":
    main()