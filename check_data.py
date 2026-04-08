import h5py
import numpy as np

def show_h5_head(filepath, n=5):
    with h5py.File(filepath, "r") as f:
        codes = [c.decode('utf-8') for c in f["codes"][:n]]
        names = [n.decode('utf-8') for n in f["names"][:n]]
        embs = f["embs"][:n]
        emb_dim = embs.shape[1]
        meta = eval(f["meta"][()].decode())
        total_num = len(f["codes"])  # 总条目数

    # 标题栏
    print("=" * 100)
    print(f"📄 文件: {filepath}")
    print(f"📊 总条目数: {total_num} | 向量维度: {emb_dim}")
    print(f"⚙️  模型信息: {meta['model']}")
    print("=" * 100)

    # 表头
    print(f"{'序号':<4} {'编码':<10} {'专业名称':<38} {'前10维向量（前10维）'}")
    print("-" * 100)

    # 内容
    for idx, (c, name, emb) in enumerate(zip(codes, names, embs)):
        emb_str = "  ".join(f"{v:>7.4f}" for v in emb[:10])
        print(f"{idx+1:<4} {c:<10} {name:<38} {emb_str}")

    print()

# 查看三个文件
show_h5_head("level1_embs.h5", n=10)
show_h5_head("level2_embs.h5", n=10)
show_h5_head("level3_embs.h5", n=10)