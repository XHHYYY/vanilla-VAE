# 报告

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
\log{p(x)}\geq D_{KL}(q(z|x)||p(z))+\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log{p(x|z)}\right]
$$

#### 1.2.2

$D_{KL}(q(z|x)||p(z))$表示已知先验信息$x$，从$x$分析出的隐参数$z$分布$q(z|x)$与其在全体数据集上的原始分布$p(z)$的匹配情况，因此称之为先验匹配项。

#### 1.2.3

$\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log p(x|z)\right]$表示在根据数据集生成的隐参数空间$q(z|x)$上，从隐参数空间采样得到隐参数后，重构生成数据的得分值，因此称之为重构项。

### 1.3

#### 1.3.1

$$
\begin{align*}
    &q(z|x)=\frac{1}{(\sqrt{2\pi})^d|\Sigma|^{\frac{1}{2}}}e^{-\frac{1}{2}(z-\mu)^\mathrm{T}(\Sigma)^{-1}(z-\mu)}\\
    &p(z)=\frac{1}{(\sqrt{2\pi})^d} e^{-\frac{1}{2}z^\mathrm{T}z}\\
\end{align*}
$$

带入得

$$
\begin{align*}
    D_{KL}(q(z|x)||p(z))&=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log\frac{q(z|x)}{p(z)}\right]\\
    &=\mathop{\mathbb{E}}\limits_{q(z|x)}\left[\log\left(\frac{1}{|\Sigma|^{\frac{1}{2}}}e^{-\frac{1}{2}(z-\mu)^\mathrm{T}(\Sigma)^{-1}(z-\mu)+\frac{1}{2}z^\mathrm{T}z}\right)\right]\\
    &=\log\frac{1}{|\Sigma|^{\frac{1}{2}}}+\mathop{\mathbb{E}}\limits_{q(z|x)}\left[-\frac{1}{2}\sum\limits_{j=1}^d\sum\limits_{i=1}^d(z_j-\mu_j)(z_i-\mu_i))(\Sigma^{-1})_{ij}\right]+\frac{1}{2}\mathop{\mathbb{E}}\limits_{q(z|x)}\left[z^\mathrm{T}z\right])\\
    &=\log\frac{1}{|\Sigma|^{\frac{1}{2}}}-\frac{d}{2}+\frac{1}{2}\sum\limits_{i=1}^{d}(\sigma_i^2+\mu_i^2)\\
    &=\frac{1}{2}\sum\limits_{i=1}^{d}(\mu_i^2+\sigma_i^2-\log\sigma_i^2-1)
\end{align*}
$$

#### 1.3.2

为了实现产生的$z$服从$\mathcal{N}(\mu,\Sigma)$，可以从使用标准差调制标准正态分布得到，即：
$$
z=\mu+\sigma^\mathrm{T}\cdot\varepsilon
$$

其中，$\varepsilon\sim\mathcal{N}(\bm{0},\bm{I})$，这样操作的好处在于对隐空间的采样操作转变为概率分布可导的调制操作，以实现网络的反向传播。

### 1.4

#### 1.4.1
