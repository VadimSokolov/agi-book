# Results by chapter <small>AGI</small>

The results of [AGI: Algorithms, Learning and Architectures](https://vsokolov.org/books/agi_book/) that are new in the book, that come from the authors' own papers, or that correct one of those papers, as the book states them: 13 entries (13 proved). Results of other authors that the book presents are credited in the [chapter summaries](https://github.com/VadimSokolov/agi-book/tree/main/summaries).

Status: proved; conditional (proved assuming the named statements, which the book does not prove); open (stated as an open question); counterexample (a proved counterexample); withdrawn (found wrong after release; the entry says what was wrong and which version corrects it).

## Chapter 6. Regularization: From Tikhonov to the Horseshoe

<a id="horseshoe_density_bounds"></a>

### Horseshoe marginal density and two sided bounds

Theorem 6.1, page 47 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. First stated in Carvalho, Polson and Scott (2010), The horseshoe estimator for sparse signals, Biometrika 97(2).

Status: proved.

Statement. Let $\theta\mid\lambda\sim N(0,\lambda^2)$ with $\lambda\sim C^+(0,1)$ (standard half Cauchy), and let $K=(2\pi^3)^{-1/2}$. The marginal density of $\theta$ is $p(\theta)=K\,e^{\theta^2/2}\,E_1(\theta^2/2)$, where $E_1(x)=\int_1^\infty e^{-xt}/t\,dt$, and for every $\theta\neq 0$, $\frac{K}{2}\log\big(1+\frac{4}{\theta^2}\big) < p(\theta) < K\log\big(1+\frac{2}{\theta^2}\big)$. In particular $p(\theta)\to\infty$ as $\theta\to 0$, and $p(\theta)$ decays like $\theta^{-2}$ as $|\theta|\to\infty$.

Source: [`chapters/x/hs.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/x/hs.tex), label `thm:hsbounds`.

<a id="horseshoe_tail_robustness"></a>

### Tail robustness of the horseshoe posterior mean

Proposition 6.2, page 49 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. First stated in Carvalho, Polson and Scott (2010), The horseshoe estimator for sparse signals, Biometrika 97(2).

Status: proved.

Statement. Let $\theta\mid\lambda\sim N(0,\lambda^2)$ with $\lambda\sim C^+(0,1)$ (the standard horseshoe prior), let $y\mid\theta\sim N(\theta,1)$, and let $m(y)$ be the marginal density of $y$. Then $\mathbb{E}[\theta\mid y]=y+\frac{d}{dy}\log m(y)$, and $\big|\mathbb{E}[\theta\mid y]-y\big|\to 0$ as $|y|\to\infty$.

Source: [`chapters/x/hs.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/x/hs.tex), label `prop:hstail`.

## Chapter 9. Data Augmentation and Pólya Gamma Variables

<a id="polya_gamma_laplace_transform"></a>

### Laplace transform of the Pólya Gamma distribution

Theorem 9.2, page 75 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. First stated in Polson, Scott and Windle (2013), Bayesian inference for logistic models using Pólya Gamma latent variables, Journal of the American Statistical Association 108(504).

Status: proved.

Statement. Let $\omega$ have the Pólya Gamma distribution $\mathrm{PG}(b,0)$ with $b>0$, that is $\omega \overset{D}{=} \frac{1}{2\pi^2}\sum_{k=1}^\infty g_k/(k-1/2)^2$ with $g_k$ independent Gamma$(b,1)$ variables. Then $\mathbb{E}\big[e^{-\omega t}\big]=\cosh^{-b}\big(\sqrt{t/2}\big)$ for all $t\geq 0$.

Source: [`chapters/x/pg.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/x/pg.tex), label `thm:pglaplace`.

<a id="polya_gamma_identity"></a>

### Pólya Gamma identity for logistic and binomial likelihoods

Theorem 9.3, page 75 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. First stated in Polson, Scott and Windle (2013), Bayesian inference for logistic models using Pólya Gamma latent variables, Journal of the American Statistical Association 108(504).

Status: proved.

Statement. Let $b>0$, $a\in\mathbb{R}$ and $\psi\in\mathbb{R}$, and put $\kappa=a-b/2$. Then $\frac{(e^{\psi})^a}{(1+e^{\psi})^b}=2^{-b}e^{\kappa\psi}\int_0^\infty e^{-\omega\psi^2/2}\,p(\omega\mid b,0)\,d\omega$, where $p(\omega\mid b,0)$ is the density of $\mathrm{PG}(b,0)$. Moreover the density proportional to $e^{-\omega\psi^2/2}p(\omega\mid b,0)$ is the $\mathrm{PG}(b,\psi)$ density, where $\mathrm{PG}(b,c)$ is the law of $\frac{1}{2\pi^2}\sum_{k=1}^\infty g_k/\big((k-1/2)^2+c^2/(4\pi^2)\big)$ with $g_k$ independent Gamma$(b,1)$ variables, and under it $\mathbb{E}[\omega]=\frac{b}{2\psi}\tanh(\psi/2)$, read as its limit $b/4$ at $\psi=0$.

Source: [`chapters/x/pg.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/x/pg.tex), label `thm:pgid`.

## Chapter 10. Fast Compute: Scale Mixture EM

<a id="smem_monotone_descent"></a>

### Monotone descent of scale mixture EM for ridge logistic regression

Proposition 10.2, page 84 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. First stated in Polson and Sokolov (2026), Fast compute for ML optimization, arXiv:2602.14280.

Status: proved.

Statement. Let $X$ have rows $x_i^\top$, $y_i\in\{0,1\}$, $\tau>0$, and $\mathcal{L}(\beta)=\sum_{i=1}^n\big[\log(1+e^{z_i})-y_iz_i\big]+\frac{1}{2\tau^2}\|\beta\|^2$ with $z_i=x_i^\top\beta$. Let $\hat\omega(\xi)=\tanh(\xi/2)/(2\xi)$ with $\hat\omega(0)=1/4$, $\hat\Omega_t=\operatorname{diag}\big(\hat\omega(x_i^\top\beta^{(t)})\big)$ and $\kappa_i=y_i-\tfrac12$. Let $\beta^{(t+1)}$ solve $\big(X^\top\hat\Omega_tX+\tau^{-2}I\big)\beta=X^\top\kappa$. Then $\mathcal{L}(\beta^{(t+1)})\leq\mathcal{L}(\beta^{(t)})$, with strict inequality unless $\beta^{(t)}$ is the minimizer of $\mathcal{L}$.

Source: [`chapters/x/smem.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/x/smem.tex), label `prop:smem`.

## Chapter 14. Vertical Likelihood, Counting and Random Polynomial Time

<a id="vertical_representation"></a>

### Vertical representation of the marginal likelihood

Proposition 14.1, page 112 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. First stated in Polson and Scott (2014), Vertical likelihood Monte Carlo, arXiv:1409.3601.

Status: proved.

Statement. Let $L\ge 0$ be measurable, let $\pi$ be a probability measure, and let $X(\lambda)=\pi\{\theta: L(\theta)>\lambda\}$. Then $Z=\int L\,d\pi=\int_0^\infty X(\lambda)\,d\lambda$.

Source: [`chapters/x/vert.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/x/vert.tex), label `prop:vertical`.

## Chapter 15. Particle Learning and Sequential Inference

<a id="particle_learning_exact_resample_propagate"></a>

### Exactness of resample then propagate in particle learning

Proposition 15.1, page 122 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. First stated in Carvalho, Johannes, Lopes and Polson (2010), Particle learning and smoothing, Statistical Science 25(1).

Status: proved.

Statement. Consider a state space model in which, for fixed parameters, the states $x_t$ form a Markov chain with transition density $p(x_{t+1}\mid x_t)$ and each observation $y_t$ depends on the past only through the current state, with density $p(y_t\mid x_t)$, and write $y_{1:t}=(y_1,\ldots,y_t)$. The filtering distributions satisfy $p(x_{t+1}\mid y_{1:t+1})=\int p(x_{t+1}\mid x_t,y_{t+1})\,w_t(x_t)\,p(x_t\mid y_{1:t})\,dx_t$, where $w_t(x_t)=p(y_{t+1}\mid x_t)/p(y_{t+1}\mid y_{1:t})$. Consequently, drawing $x_t$ from the tilted distribution proportional to $p(y_{t+1}\mid x_t)\,p(x_t\mid y_{1:t})$ and then propagating it from $p(x_{t+1}\mid x_t,y_{t+1})$ produces a draw from $p(x_{t+1}\mid y_{1:t+1})$.

Source: [`chapters/x/pl.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/x/pl.tex), label `prop:plexact`.

## Chapter 17. Generative Bayesian Computation

<a id="check_loss_identifies_posterior_quantile_generator"></a>

### The check loss identifies the posterior quantile generator

Proposition 17.2, page 137 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. First stated in Polson and Sokolov (2025), Generative AI for Bayesian computation, Entropy 27.

Status: proved.

Statement. Let $(\theta,y)$ be drawn from the joint model with $\theta$ real and $\mathbb{E}|\theta|<\infty$, let $\rho_\tau(u)=u(\tau-\mathbb{1}\{u<0\})$ be the check loss, and let $\tau$ be uniform on $(0,1)$ and independent of $(\theta,y)$. Among all measurable functions $q(y,\tau)$, the expected loss $\mathbb{E}[\rho_\tau(\theta-q(y,\tau))]$ is minimized by $q(y,\tau)=G(y,\tau)=\inf\{t:F_{\theta\mid y}(t)\geq\tau\}$, where $F_{\theta\mid y}$ is the conditional distribution function of $\theta$ given $y$.

Source: [`chapters/x/gbc.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/x/gbc.tex), label `prop:gbcloss`.

## Chapter 42. Human Feedback, Verifiable Rewards and Verification

<a id="optimizing_a_biased_reward"></a>

### Optimizing a biased reward loses at most twice the bias

Proposition 42.1, page 312 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. New in this book.

Status: proved.

Statement. Let $r$ be the reward we care about and $\hat r=r+b$ a learned reward with error $b$. Let $\hat\pi$ maximize $\mathbb{E}_\pi \hat r$ over a class of policies and let $\pi^\star$ maximize $\mathbb{E}_\pi r$ over the same class. If $\|b\|_\infty\le\epsilon$ then $\mathbb{E}_{\pi^\star}r-\mathbb{E}_{\hat\pi}r\le 2\epsilon$. The bound is attained: there are rewards and biases of size $\epsilon$ for which the loss is exactly $2\epsilon$.

Source: [`chapters/chverify.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/chverify.tex), label `prop:verbias`.

<a id="learning_from_a_noisy_verifier"></a>

### Learning from a noisy but even handed verifier

Proposition 42.2, page 316 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. New in this book.

Status: proved.

Statement. Let $v(x,y)\in\{0,1\}$ indicate that answer $y$ to problem $x$ is correct. Let the reward be the verdict of a verifier that passes a correct answer with probability $\alpha$ and an incorrect answer with probability $\zeta<\alpha$, with these rates not depending on $(x,y)$ beyond its correctness. Then the expected reward of a policy $\pi$ is $\mathbb{E}_\pi[\text{verdict}]=\zeta+(\alpha-\zeta)\,\mathbb{E}_\pi[v]$. Consequently the optimal policy is the same as under the exact verifier, and the expected policy gradient is the exact one multiplied by $\alpha-\zeta$.

Source: [`chapters/chverify.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/chverify.tex), label `prop:verhv`.

<a id="best_of_k_candidates"></a>

### Best of k candidates with an exact verifier, optimal batch size

Proposition 42.5, page 320 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. New in this book.

Status: proved.

Statement. Suppose each candidate is correct independently with probability $p$, the verifier is exact, generating a candidate costs $c_g$, checking it costs $c_v$, and a verified answer is worth $W$. The probability that at least one of $k$ candidates verifies is $1-(1-p)^k$. The expected net value $W\{1-(1-p)^k\}-k(c_g+c_v)$ of generating $k$ candidates in a batch is maximized near $k^\star=\log\{(c_g+c_v)/(W\nu)\}/\log(1-p)$, where $\nu=-\log(1-p)$, provided the right side is positive, and otherwise at $k=0$.

Source: [`chapters/chverify.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/chverify.tex), label `prop:verbestk`.

<a id="checks_turn_exponential_work_into_linear_work"></a>

### Checking every step turns exponential work into linear work

Proposition 42.6, page 321 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. New in this book.

Status: proved.

Statement. A task has $n$ steps. Each attempt at a step succeeds independently with probability $p$, and a failure is silent unless it is checked. Checks are exact. Work is measured in steps attempted. (1) If the result is checked only at the end and a failed task is started again, the expected work is $n\,p^{-n}$. (2) If every step is checked and a failed step is repeated, the expected work is $n/p$. (3) If a check is made after every block of $m$ steps, where $m$ divides $n$, and costs $c_v$, and a failed block is repeated, the expected cost is $(n/m)(m+c_v)\,p^{-m}$. With $\lambda=-\log p$ and $m$ treated as continuous it is minimized at $m^\star=\{-\lambda c_v+\sqrt{\lambda^2c_v^2+4\lambda c_v}\}/(2\lambda)$, which is close to $\sqrt{c_v/\lambda}$ when $\lambda c_v$ is small, a square root rule of the form found by Young (1974) for the spacing of checkpoints.

Source: [`chapters/chverify.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/chverify.tex), label `prop:verhorizon`.

## Chapter 43. Recursive Self Improvement

<a id="gain_from_one_generation"></a>

### Expected gain of self modification with a noisy evaluator and the Bayes acceptance threshold

Proposition 43.4, page 335 of Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1. New in this book.

Status: proved.

Statement. Let the true effect of a proposed modification on capability be $\delta\sim N(\mu,\tau^2)$ with $\mu<0$, let the system observe $y=\delta+\varepsilon$ with $\varepsilon\sim N(0,\sigma_e^2)$ independent of $\delta$, and let it adopt the modification if $y>c$. Let $s^2=\tau^2+\sigma_e^2$, $z=(c-\mu)/s$, and let $\Phi$ and $\phi$ be the standard normal distribution function and density. The expected change in capability is $\mathbb{E}[\delta\,\mathbb{1}\{y>c\}]=\mu\{1-\Phi(z)\}+(\tau^2/s)\,\phi(z)$. With the naive threshold $c=0$ it is negative whenever $\sigma_e$ is large enough, and it tends to $\mu/2$ as $\sigma_e\to\infty$. It is maximized over $c$ by the Bayes threshold $c^\star=-\mu\sigma_e^2/\tau^2$, which accepts a modification exactly when its posterior mean effect is positive, and at $c^\star$ the expected gain is positive for every $\sigma_e$.

Source: [`chapters/chrsi.tex`](https://github.com/VadimSokolov/agi-book/blob/v1.0.0/chapters/chrsi.tex), label `prop:rsigain`.

***

<small>License: Text, figures and PDF: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code: [MIT](https://opensource.org/license/mit).</small>

<small>This page is generated from the book's repository ([main](https://github.com/VadimSokolov/agi-book/tree/main)). The numbers and pages are those of the PDF, [version 1.0.0](https://github.com/VadimSokolov/agi-book/releases/tag/v1.0.0).</small>

<!-- Generated by bookrepo.py from book.yaml and results.yaml. Edit those files, not this one. -->
