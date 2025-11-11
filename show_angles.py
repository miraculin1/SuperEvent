import matplotlib.pyplot as plt
import os
import numpy as np

angles = []

NPZ_FILENAME = "scene_angles.npz"
def visualize_angle_distribution(angles, bins=200, save_path=None, max=45, show_kde=True):
    """
    可视化角度误差分布（0~45°）
    
    参数：
        angles (array-like): 角度误差数组，单位为度，范围建议为 [0, 45]
        bins (int): 直方图分箱数
        show_kde (bool): 是否绘制核密度估计曲线
    """
    angles = np.asarray(angles)
    
    # 基本统计信息
    mean_angle = np.mean(angles)
    std_angle = np.std(angles)
    
    plt.figure(figsize=(7, 5))
    n, bins_edges, patches = plt.hist(
        angles, bins=bins, density=True, alpha=0.6, color='skyblue', edgecolor='black',
        label='Histogram'
    )

    # 绘制 KDE 曲线（可选）
    if show_kde:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(angles)
        x_vals = np.linspace(0, max, 500)
        plt.plot(x_vals, kde(x_vals), 'r-', linewidth=2, label='KDE')

    # 绘制均值和标准差线
    plt.axvline(mean_angle, color='k', linestyle='--', linewidth=1.5, label=f'Mean: {mean_angle:.2f}°')
    plt.axvline(mean_angle + std_angle, color='gray', linestyle=':', linewidth=1, label=f'+1σ')
    plt.axvline(mean_angle - std_angle, color='gray', linestyle=':', linewidth=1, label=f'-1σ')

    # 坐标轴与标题
    plt.title("Angle Error Distribution (0°–55°)", fontsize=13)
    plt.xlabel("Angle Error (°)")
    plt.ylabel("Density")
    plt.xlim(0, max)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path is None:
        plt.show()
    plt.savefig(os.path.join(save_path, "angles_vis.png"))

if __name__ == "__main__":
    path = "/workspace/SuperEvent"
    angles_file = os.path.join(path, "angles.npz")
    save_path = path
    angles = np.load(angles_file)['angles']
    visualize_angle_distribution(angles, save_path=save_path)
