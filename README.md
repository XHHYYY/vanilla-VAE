# 2025秋信息论课程大作业-VAE原理

按照题目要求实现并完成了各个题目，并完成了Wasserstein-2距离在VAE中的应用。

代码仓库位于`git@github.com:XHHYYY/vanilla-VAE.git`

## 代码运行方法

### 基础版代码vae_demo.py（BCE+KLD）

- `python vae_demo.py`：加载已有模型（vae_mnist.pth）并生成可视化
- `python vae_demo.py --train`：从头训练模型
- `python vae_demo.py --model-path <path>`：指定模型文件路径
- `python vae_demo.py --no-viz`：跳过可视化生成

### MSE损失版本vae_mse.py（MSE+KLD）

- `python vae_mse.py`：加载已有模型（vae_mse.pth）并生成可视化
- `python vae_mse.py --train`：从头训练模型
- `python vae_mse.py --model-path <path>`：指定模型文件路径
- `python vae_mse.py --no-viz`：跳过可视化生成

### Wasserstein距离版本vae_wasserstein.py（BCE+Wasserstein-2）

- `python vae_wasserstein.py`：加载已有模型（vae_wasserstein.pth）并生成可视化
- `python vae_wasserstein.py --train`：从头训练模型
- `python vae_wasserstein.py --model-path <path>`：指定模型文件路径
- `python vae_wasserstein.py --no-viz`：跳过可视化生成

### Rate-Distortion曲线绘制vae_R_D.py（MSE+KLD，多beta训练）

- `python vae_R_D.py`：使用不同beta值（1e-4到1e4）训练模型，生成RD.csv并绘制R(D)曲线（保存到imgs/RD/RD_curve.png）
- 修改 `if __name__ == "__main__":` 部分：取消注释 `plot_RD_curve()` 可仅从已有RD.csv绘制曲线
