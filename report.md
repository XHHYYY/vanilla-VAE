# VAE报告

## 问题一：VAE原理

### 1.1

#### 1.1.1

$$
\begin{align*}
D_{KL}(q(z|x)||p(z|x))&=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{q(z|x)}{p(z|x)}}\right]\\
&=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{q(z|x)}{p(x,z)}+\log{p(x)}}\right]\\
&=\log{p(x)}-\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{p(x,z)}{q(z|x)}}\right]
\end{align*}
$$

#### 1.1.2

一直KL散度$D_{KL}(f||g)\geq0$，当且仅当$f=g$几乎处处成立

所以有：
$$
D_{KL}(q(z|x)||p(z|x))=\log{p(x)}-\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{p(x,z)}{q(z|x)}}\right]\geq0
$$
即
$$
\log{p(x)}\geq{\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{p(x,z)}{q(z|x)}}\right]}
$$
当且仅当$q(z|x)=p(z|x)$几乎处处成立时取等。

### 1.2

#### 1.2.1

$$
\begin{align*}

\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{p(x,z)}{q(z|x)}}\right]
&=
\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{p(z)}{q(z|x)}}+\log{p(x|z)}\right]\\
&=-D_{KL}(q(z|x)||p(z))+\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{p(x|z)}\right]

\end{align*}
$$

所以有

$$
\log{p(x)}\geq -D_{KL}(q(z|x)||p(z))+\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{p(x|z)}\right]
$$

#### 1.2.2

$D_{KL}(q(z|x)||p(z))$表示已知先验信息$x$，从$x$分析出的隐参数$z$分布$q(z|x)$与其在全体数据集上的原始分布$p(z)$的匹配情况，因此称之为先验匹配项。

#### 1.2.3

$\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log p(x|z)\right]$表示在根据数据集生成的隐参数空间$q(z|x)$上，从隐参数空间采样得到隐参数后，重构生成数据的得分值，因此称之为重构项。

### 1.3

#### 1.3.1

$$
\begin{align*}
    &q(z|x)=\frac{1}{(\sqrt{2\pi})^d\lvert\Sigma\rvert^{\frac{1}{2}}}e^{-\frac{1}{2}(z-\mu)^\mathrm{T}\Sigma^{-1}(z-\mu)}\\
    &p(z)=\frac{1}{(\sqrt{2\pi})^d} e^{-\frac{1}{2}z^\mathrm{T}z}\\
\end{align*}
$$

带入得

$$
\begin{align*}
    D_{KL}(q(z|x)||p(z))&=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log\frac{q(z|x)}{p(z)}\right]\\
    &=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log\left(\frac{1}{\lvert\Sigma\rvert^{\frac{1}{2}}}e^{-\frac{1}{2}(z-\mu)^\mathrm{T}(\Sigma)^{-1}(z-\mu)+\frac{1}{2}z^\mathrm{T}z}\right)\right]\\
    &=\log\frac{1}{|\Sigma|^{\frac{1}{2}}}+\mathop{\mathbb{E}}\limits_{q(z|x)}\left[-\frac{1}{2}\sum\limits_{j=1}^d\sum\limits_{i=1}^d(z_j-\mu_j)(z_i-\mu_i))(\Sigma^{-1})_{ij}\right]+\frac{1}{2}\mathop{\mathbb{E}}\limits_{q(z|x)}\left[z^\mathrm{T}z\right])\\
    &=\log\frac{1}{|\Sigma|^{\frac{1}{2}}}-\frac{d}{2}+\frac{1}{2}\sum\limits_{i=1}^{d}(\sigma_i^2+\mu_i^2)\\
    &=\frac{1}{2}\sum\limits_{i=1}^{d}(\mu_i^2+\sigma_i^2-\log\sigma_i^2-1)
\end{align*}
$$

#### 1.3.2

为了实现产生的$z$服从$\mathcal{N}(\mu,\Sigma)$，可以使用标准差调制标准正态分布得到，即：
$$
z=\mu+\sigma\odot\varepsilon
$$

其中，$\odot$表示两个矢量点乘。$\varepsilon\sim\mathcal{N}(\mathrm{0},\mathrm{I})$，这样操作的好处在于对隐空间的采样操作转变为概率分布可导的调制操作，以实现网络的反向传播。

### 1.4

#### 1.4.1

假设$x$和$\hat{x}$均为$n$维，$\hat{x}$的每个维度独立，$\hat{X_i}$表示解码器输出第$i$个结果的颜色，$\hat{X_i}\in{\{1,0\}}$，1表示白色，0表示黑色，有：

$$
\begin{align*}
    \log{p(x|z)}&=\log\left({\prod\limits_{i=1}^d}p(\hat{x_i}|z)\right)\\
    &=\sum\limits_{i=1}^{d}{\log{p(\hat{x_i}|z)}}\\
    &=\sum\limits_{i=1}^{d}{\log{\mathrm{Pr}(\hat{X_i}=x_i|z)}}\\
    &=\sum\limits_{i=1}^{d}{\log{\left(\hat{x_i}^{x_i}\cdot(1-\hat{x_i})^{1-x_i}\right)}}\\
    &=\sum\limits_{i=1}^{d}{x_i\log{\hat{x_i}}+(1-x_i)\log{(1-\hat{x_i})}}
\end{align*}
$$

即负的二元交叉熵$-H_{BCE}(x,\hat{x})$，则：

$$
\begin{align*}
    \mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{p(x|z)}\right]&=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\sum\limits_{i=1}^{d}{x_i\log{\hat{x_i}}+(1-x_i)\log{(1-\hat{x_i})}}\right]\\
    &=\sum\limits_{i=1}^{d}{\left[x_i\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log\hat{x_i}\right]+(1-x_i)\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{(1-\hat{x_i})}\right]\right]}
\end{align*}
$$

即对$q(z|x)$求期望后的负的二元交叉熵，因此重构项与二元交叉熵等价。

#### 1.4.2

$$
\begin{align*}
    \mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{p(x|z)}\right]&=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\left(\frac{1}{\sqrt{2\pi}^{n}}e^{-\frac{1}{2}(x-\hat{x})^{\mathrm{T}}(x-\hat{x})}\right)}\right]\\
    &=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[-\frac{n}{2}\log{2\pi}-\frac{1}{2}(x-\hat{x})^{\mathrm{T}}(x-\hat{x})\right]\\
    &=-\frac{1}{2}\mathop{\mathbb{E}}\limits_{q(z|x)}\lVert x-\hat{x}\rVert_2^2-\frac{n}{2}\log{2\pi}
\end{align*}
$$

所以题目中表达式不严格成立，差了一个$\frac{1}{2}$，如果整体乘以$2$，则常数项为：
$$
C=-n\log{2\pi}
$$

## 问题二：VAE实现

### 代码补全

`reparameterize`函数：

```python
def reparameterize(self, mu, logvar):
    # calculate z based on mu and logvar
    sigma = torch.exp(0.5 * logvar)
    epsilon = torch.randn_like(sigma)
    z = mu + sigma * epsilon
    return z
```

`decode`函数：

```python
def decode(self, z):
    """
    Decode latent vector to reconstruction.
    Returns probability for each pixel (using sigmoid).
    """
    # calculate pixel-wise probabilities (reconstruction)
    h = F.relu(self.fc3(z))
    reconstruction = torch.sigmoid(self.fc4(h))
    return reconstruction
```

`loss_function`函数：

```python
def loss_function(reconstruction, x, mu, logvar):
    """
    VAE Loss = Reconstruction Loss + KL Divergence

    Reconstruction Loss: Binary Cross Entropy (treating pixels as Bernoulli)
    KL Divergence: Analytical KL between N(mu, sigma) and N(0, I)
    """
    sigma2 = torch.exp(logvar)
    BCE = F.binary_cross_entropy(reconstruction, x, reduction='sum')
    KLD = 0.5 * torch.sum(mu.pow(2) + sigma2 - logvar - 1)
    return BCE + KLD, BCE, KLD
```

### 2.1 训练过程中2个loss的变化

![loss](imgs/KLD/training_curves.png)

随着训练轮数增加，总LOSS逐渐减少并收敛于102附近，模型拟合效果较好。

### 2.2 对比$x$和$\hat{x}$

![reconstruction](imgs/KLD/reconstruction.png)

模型根据隐空间采样重构出来的结果与原图片相似度较高，说明模型准确通过隐空间掌握了图片特征。

### 2.3 隐空间进行采样结果

![latent](imgs/KLD/generated_samples.png)

### 2.4 $\mu$的可视化

![visualization-mu](imgs/KLD/latent_space.png)

从两个维度上来看隐空间数据混叠较大，但是通过不同颜色能够看出不同数字的数据点分别有聚集现象，不同颜色的点之间存在分隔，说明在更高维度可以区分不同数字。

### 2.5 隐变量插值

实现了`find_digit_images`、`interpolate_latent_space`、`visualize_interpolation`函数来插值并可视化。

![interpolation](imgs/KLD/interpolation_1_to_6.png)

符合预期，隐空间表征图片的特征，通过线性插值两个图片的隐空间矢量，应当能构呈现出从一个数字到另一个数字的渐变过程，插值结果很好地呈现了这一点。

## 问题三：不同度量

### 3.1

#### 3.1.1

对于JS散度，考虑第一项：

$$
\begin{align*}
    D_{KL}(q(z|x)||\frac{q(z|x)}{p(z)})&=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{2q(z|x)}{q(z|x)+p(z)}}\right]\\
    &=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{\frac{q(z|x)}{\frac{1}{\sqrt{2\pi}^d\lvert\Sigma\rvert^{\frac{1}{2}}}e^{-\frac{1}{2}(z-\mu)^{\mathrm{T}}\Sigma^{-1}(z-\mu)}+\frac{1}{\sqrt{2\pi}^d}e^{-\frac{1}{2}z^{\mathrm{T}}z}}}\right]
\end{align*}
$$

表达式中对数项与分母的指数项求和嵌套，难以化简为方便计算的形式，因此难以使用JS散度替换KL散度。

#### 3.1.2

已知：

$$
q(z|x)\sim N(\mu,\Sigma),p(z)\sim N(\mathbf{0,I})
$$

两个多元高斯分布的Wasserstein-2距离为：

$$
\mathcal{W}^2[p,q]=\lVert\mu_p-\mu_q\rVert^2+\mathrm{Tr}(\Sigma_p)+\mathrm{Tr}(\Sigma_q)-2\mathrm{Tr}\left((\Sigma_p^{\frac{1}{2}}\Sigma_q\Sigma_p^{\frac{1}{2}}\right)^{\frac{1}{2}}
$$

代入得

$$
\mathcal{W}^2[p,q]=\lVert\mu\rVert^2+d+\sum\limits_{i=1}^{d}{\sigma_i^2}-2\sum\limits_{i=1}^{d}{\sigma_i}
$$

所以p和q的w距离为：

$$
\mathcal{W}[p,q]=\sqrt{\sum\limits_{i=1}^{d}{\left(\mu_i^2+(\sigma_i-1)^2\right)}}
$$

#### 3.1.3

在MNIST上实现了基于Wasserstein-2距离的VAE，实现代码保存在vae_wasserstein.py中，关键代码如下：

```python
def loss_function(reconstruction, x, mu, logvar):
    """
    VAE Loss = Reconstruction Loss + Wasserstein Distance

    Reconstruction Loss: Binary Cross Entropy (treating pixels as Bernoulli)
    Wasserstein Distance: Analytical Wasserstein Distance between N(mu, sigma) and N(0, I)
    """
    sigma2 = torch.exp(logvar)
    BCE = F.binary_cross_entropy(reconstruction, x, reduction='sum')

    Wasserstein2 = torch.sqrt(torch.sum((mu.pow(2) + (torch.sqrt(sigma2) - 1).pow(2))))
    return BCE + Wasserstein2, BCE, Wasserstein2
```

具体结果如下：

##### 训练过程中2个loss的变化

![training_curves](imgs/WASSER/training_curves.png)

##### 训练完成后，对比$x$和$\hat{x}$

![reconstruction](imgs/WASSER/reconstruction.png)

##### 训练完成后，对隐空间采样，展示相应的生成结果

![latent](imgs/WASSER/generated_samples.png)

##### 训练完成后可视化

![visual](imgs/WASSER/latent_space.png)

##### 训练完成后隐变量插值

![interpolation](imgs/WASSER/interpolation_1_to_6.png)

#### 3.1.4

在MNIST上实现了基于MSE的VAE，将原有的BCE替换为了MSE，实现代码保存在vae_mse.py中，关键代码如下：

```python
def loss_function(reconstruction, x, mu, logvar):
    """
    VAE Loss = Reconstruction Loss + KL Divergence

    Reconstruction Loss: MSE
    KL Divergence: Analytical KL between N(mu, sigma) and N(0, I)
    """
    sigma2 = torch.exp(logvar)
    mse_lossfn = nn.MSELoss(reduction='sum')
    MSE = mse_lossfn(reconstruction, x)
    KLD = 0.5 * torch.sum(mu.pow(2) + sigma2 - logvar - 1)
    return KLD + MSE, MSE, KLD
```

这里需要具体说明一下训练过程中遇到的问题：最开始我将MSE设置为`mse_lossfn = nn.MSELoss(reduction='mean')`，即平方误差的均值，训练时发现loss快速减到0.0066，且mse的loss又开始接近0，KLD的loss从~10一轮训练减到0，然后loss不再变化。之后将代码改为`mse_lossfn = nn.MSELoss(reduction='sum')`，即平方误差的求和之后发现训练正常。分析发现KLD公式中采用的是求和，如果MSE采用均值的话相当于和KLD之间差了一个$N=28\times28=784$的系数，导致两边loss和梯度大小不平衡，优化器会大力优化KLD，并将其减到0附近，此时KLD和MSE的梯度都非常小，因此loss难以进一步降低。当改成sum以后MSE和KLD量级匹配，优化器可以同步优化两个loss，因此能够正常优化得到期望的结果。

具体结果如下：

##### 训练过程中2个loss的变化

![training_curves](imgs/MSE/training_curves.png)

##### 训练完成后，对比$x$和$\hat{x}$

![reconstruction](imgs/MSE/reconstruction.png)

##### 训练完成后，对隐空间采样，展示相应的生成结果

![latent](imgs/MSE/generated_samples.png)

##### 训练完成后可视化

![visual](imgs/MSE/latent_space.png)

##### 训练完成后隐变量插值

![interpolation](imgs/MSE/interpolation_1_to_6.png)

训练结果显示采用MSE也可以得到正常的结果，但是观察可以发现相较于采用BCE+KLD和BCE+Wasserstein-2的两种方案，这一种方案得到的结果略模糊一些，边界没有前两种方案锐利，可能的原因是BCE采用二值伯努利分布假设，因此得到的结果仅有0-1两种可能，而MSE采用连续分布假设（高斯），因此输出结果的范围在0~1间连续，因此出现了“模糊”的情况，即出现了灰度值。

## 问题4：VAE与率失真

### 4.1

将encoder的压缩过程视为一个压缩信道，输入为图像向量$x\in\mathrm{R}^{d_x}$，输出为隐空间向量$z\in\mathrm{R}^{d_z}$，定义失真为：
$$
d(\hat{x},x)=\mathop{\mathbb{E}}\limits_{i}\left[\lVert\hat{x}_i-x_i\rVert^2\right]
$$

则可以定义VAE的率失真函数为输出结果和输入图片的MSE：
$$
R(D)=\min\limits_{p(z|x):\mathop{\mathbb{E}}\limits_{i}\left[d(\hat{x_i},x_i)\right]}{I(X,Z)}
$$

我们假设图像服从分布：$x\sim\mathcal{N}(\mathrm{0,\Sigma})$，其中$\Sigma=\text{diag}(\sigma^2_i),i\in[1,\sqrt{d_x}]$。

由互信息定义：

$$
\begin{align*}
    I(X;Z)&=\int\int p(x,z)\log{\frac{p(x,z)}{p(x)q(z)}dxdz}\\
    &=\int\int q(z|x)p(x)\log{\frac{q(z|x)p(x)}{p(x)q(z)}dxdz}\\
    &=\int\int p(x)q(z|x)\log{\frac{q(z|x)p(z)}{q(z)p(z)}dxdz}\\
    &=\mathop{\mathbb{E}}\limits_{x}\left[\mathop{\mathbb{E}}\limits_{z|x}\left[\log{\frac{q(z|x)}{p(z)}}\right]\right]-\mathop{\mathbb{E}}\limits_{x,z}\left[\log{\frac{q(z)}{p(z)}}\right]\\
    &=\mathop{\mathbb{E}}\limits_{x}\left[D_{KL}(q(z|x)||p(z))\right]-D_{KL}(q(z)||p(z))\\
    &\leq\mathop{\mathbb{E}}\limits_{x}\left[D_{KL}(q(z|x)||p(z))\right]
\end{align*}
$$

可见输入图像与隐空间输出的互信息可以表示为**先验匹配项对输入数据的期望减去隐空间变量偏离真实隐空间的程度**。我们在实际操作过程中可以用ELBO的先验匹配项作为互信息的上界估计，并通过优化器最小化先验匹配项来逼近真实互信息。因此我们可以去先验互信息作为VAE的码率。

### 4.2

在前面的分析中，我们将ELBO分解为先验匹配项和重构项，即：

$$
\log{p(x)}\geq -D_{KL}(q(z|x)||p(z))+\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{p(x|z)}\right]
$$
我们训练中的主要动作就是最小化以下损失函数：
$$
\begin{align*}
    \mathcal{L}&=\min\limits_{q}\left[D_{KL}(q(z|x)||p(z))-\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{p(x|z)}\right]\right]\\
    &=\min\limits_{q}\left[\frac{1}{2}\sum\limits_{i=1}^{d}(\mu_i^2+\sigma_i^2-\log\sigma_i^2-1)+\text{MSE}(x,\hat{x})\right]\\
    &=\min\limits_{q}\left[\text{码率上界估计}+\text{失真}\right]
\end{align*}
$$

优化器同步优化这两个损失项。为了得到码率和失真的变化曲线，可以在码率上界估计（先验匹配项）前增加一个权重系数$\beta$，即：
$$
\mathcal{L}=\min\limits_{q}\left[\beta\cdot D_{KL}(q(z|x)||p(z))+\text{MSE}(x,\hat{x})\right]
$$

通过调整$\beta$的大小，可以调整优化器的优化重点：

1. $\beta\rightarrow0$，优化器几乎仅优化失真项，失真项趋近于0，此时得到$R(0)$。
2. $\beta$取正常范围值（~10），优化器同步优化两个loss，得到若干个$R(D)$的数据点。
3. $\beta\rightarrow\infty$，优化器几乎仅优化先验匹配项，即码率，此时码率趋近于0，得到$R(D_{max})$

为了画出$R(D)$曲线，实现了相关代码，位于vae_R_D.py文件。关键代码如下：

```python
def loss_function(reconstruction, x, mu, logvar):
    """
    VAE Loss = Reconstruction Loss + KL Divergence

    Reconstruction Loss: MSE
    KL Divergence: Analytical KL between N(mu, sigma) and N(0, I)
    """
    sigma2 = torch.exp(logvar)
    mse_lossfn = nn.MSELoss(reduction='sum')
    MSE = mse_lossfn(reconstruction, x)
    KLD = 0.5 * torch.sum(mu.pow(2) + sigma2 - logvar - 1)
    return beta*KLD + MSE, MSE, KLD
```

```python
def main():
    ...
    # R D initialization
    global beta
    global rate
    global distortion
    rate = []
    distortion = []
    beta_list = [1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3, 1e4]
    for beta in beta_list:
        print(f"\nTraining with beta = {beta}...")
        # Train model
        train_losses, test_losses, train_mses, train_klds = train_model(
            model, train_loader, test_loader, optimizer, device
        )
        rate.append(train_klds[-1])
        distortion.append(train_mses[-1])
    ...
```

画出不同$\beta$取值下$R(D)$的曲线如下图：
![R(D)](imgs/RD/RD_curve.png)

可以观察到随着失真增加，码率程递减的趋势。但部分数据点出现了失真和码率同步降低的情况（前四个数据点），不太清楚其中的原因，猜测可能是$\beta$从接近0增大的过程中增加了KLD的权重，使得优化器可以协同优化两个变量，并更好地使MSE降低，但$\beta$变得足够大时相应的潜在收益消耗殆尽并接近$R(D)$的理论边界，因此当$\beta$足够大时曲线与预期相符。这里贴一段AI的解释：

> 2. 优化动力学：梯度下降的“协同效应”
> 从优化角度，ELBO 损失函数是：
> $$ \mathcal{L} = \text{MSE} + \beta \cdot \text{KLD} $$
> 当 $\beta$ 较小时，MSE 项占主导。但 KLD 项并不是独立的——它和 MSE 项共享编码器参数 $\phi$。具体来说：
> - **MSE 的梯度**：$\nabla_\phi \text{MSE}$ 会推动编码器输出 $z$ 使得解码器能更好重构 $x$。
> - **KLD 的梯度**：$\nabla_\phi \text{KLD}$ 会推动编码器输出 $z$ 使得 $q(z|x)$ 更接近 $p(z)$。
> 在训练初期，这两个梯度方向可能**部分对齐**：
> - 如果解码器还没学会，MSE 很大，编码器可能输出“大”的 $z$（方差大）来提供更多信息。
> - 当解码器学会后，MSE 变小，编码器可以输出“小”的 $z$（方差小）来匹配先验，同时保持重构质量。
> 因此，在初期，MSE 和 KLD 会**同时下降**，因为优化过程在“协同”调整编码器和解码器，直到它们达到一个平衡点。
> ---
> 3. 为什么后期 KLD 不再下降？
> 当 $\beta$ 增大（如 $\beta=1, 10, 100$），KLD 项的权重变大，优化目标从“重构优先”转向“压缩优先”。此时：
> - **KLD 被强制降低**：编码器必须输出接近先验的 $z$，即使这会牺牲重构质量。
> - **MSE 开始上升**：因为 $z$ 被压缩得太“紧”，解码器无法从 $z$ 中恢复出 $x$，导致重构误差增大。
> 所以，后期曲线会呈现**KLD 降低、MSE 上升**的典型率失真权衡。
> ---
> 4. 总结：前四个点的物理意义
> 前四个点（$\beta$ 较小）的同步下降，本质上是 VAE 在**学习如何编码和解码**的过程：
> - **MSE 下降**：解码器在学会“解压缩”。
> - **KLD 下降**：编码器在学会“压缩”到先验。
> 当两者都学会后，模型进入“平衡状态”，此时再增大 $\beta$，就会开始牺牲重构质量来换取更低的码率（即后期的曲线）。
> ---
> 5. 一个通信类比
> 这就像在训练一个**信道编码器-解码器对**：
> - 初期：编码器和解码器都在“磨合”，编码器输出“大”的码字（高码率），解码器努力“纠错”（低失真）。
> - 后期：编码器学会输出“小”的码字（低码率），解码器努力“解压缩”（高失真）。
> 所以，前四个点的同步下降，其实是 VAE 在“学习如何通信”的初期阶段，而后期则是“如何高效通信”的阶段。
> ---
> 6. 数学表达（Latex）
> 如果用数学语言总结，前四个点的行为可以描述为：
> $$ \min_{\phi, \theta} \mathcal{L}(\phi, \theta) = \min_{\phi, \theta} \left( \text{MSE}(\phi, \theta) + \beta \cdot \text{KLD}(\phi) \right) $$
> 当 $\beta$ 较小时，$\text{MSE}$ 占主导，优化过程会同时调整 $\phi$ 和 $\theta$，使得两者都下降。当 $\beta$ 增大，$\text{KLD}$ 占主导，优化过程会牺牲 $\text{MSE}$ 来降低 $\text{KLD}$。

若忽略前四个点MSE下降的情况，曲线符合$R(D)$曲线的形状。随着允许的MSE（失真）的增加，码率单调下降，并且是D的下凸函数。根据数据可知当$R(D)=0$时，$D_{max}\approx52.75$。