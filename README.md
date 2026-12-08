# Quantized Log-Domain Sinkhorn Scaling: Birkhoff–Hilbert Stalling Bounds, Convex-LSE Jensen Bias, and Stochastic Rounding

**Author:** Josh Roberts  
**Repository:** `https://github.com/jrobert1430-cyber/sinkhorn-quantization-stalling`

Analytic proofs, reproducible symbolic/numerical verification suite, and standalone arXiv-ready LaTeX manuscript ([`paper/main.pdf`](paper/main.pdf)) for:

> **Quantized Log-Domain Sinkhorn Scaling: Birkhoff–Hilbert Stalling Bounds, Convex-LSE Jensen Bias, and Stochastic Rounding**

## Summary of Results

Analyzing uniform fixed-point quantization ($\eta\mathbb{Z}$) of stored log-domain Sinkhorn dual potentials with exact FP64 $\mathrm{LSE}$ accumulation:

1. **Deterministic Stalling Upper Bound (Theorem 3.1):**
   Round-to-nearest (RTN) obeys the universal global Hilbert stalling upper bound
   $$\limsup_{t \to \infty} \operatorname{osc}(u^{(t)} - u^*) \le \frac{\eta}{1 - \tau(K_\varepsilon)} = \frac{\eta}{2}\bigl(1 + e^{\Delta_0/(2\varepsilon)}\bigr),$$
   yielding a worst-case sufficient temperature $\varepsilon_{\mathrm{suff}}^{\mathrm{det}}(\eta, \delta_{\mathrm{tol}}) \sim \Delta_0 / (2\ln(2\delta_{\mathrm{tol}}/\eta))$ (while cold-start RTN error exhibits quasi-periodic lattice alignment and finite-diameter clamping $\le \Delta(K_\varepsilon) + \eta$).
2. **Stochastic-Rounding Variance Reduction & Convex-LSE Jensen Bias (Theorem 4.1):**
   Unbiased stochastic rounding reduces linearized stationary RMS Hilbert error to $O(\eta / \sqrt{1 - \tau^4}) = O(\eta e^{\Delta_0/(4\varepsilon)})$ with lag-1 correlation timescale $(1 - \tau^2)^{-1} = \Theta(e^{\Delta/2})$, while strict convexity of $\mathrm{LSE}$ induces a strictly non-zero $O(\eta^2)$ one-step drift and $O(\eta^2/(1-\tau^2))$ stationary Jensen bias (verified across $\eta \in \{2^{-3}, 2^{-4}, 2^{-5}\}$ at $z = 7.05, 4.47, 3.31$).
3. **Asymptotic Ratio of Sufficient Temperatures:**
   $\varepsilon_{\mathrm{suff}}^{\mathrm{SR}}(\eta, \delta_{\mathrm{tol}}) / \varepsilon_{\mathrm{suff}}^{\mathrm{det}}(\eta, \delta_{\mathrm{tol}}) \to 1/2$ as $\delta_{\mathrm{tol}}/\eta \to \infty$ (a ratio of upper-bound sufficiency thresholds, not a lower bound on all initializations).
4. **Complete Multidimensional $n \times n$ OT Benchmarks ($n \in \{8, 16, 32\}$, $\eta = 2^{-7}$):**
   - Two-cluster bottleneck OT (all 12 rows): RTN/SR Hilbert error ratio spans **$1.80\times$–$19.41\times$**.
   - Smooth 1D quadratic Wasserstein OT (all 9 rows): RTN/SR ratio spans **$0.80\times$–$4.19\times$** (with RTN beating SR at $n = 32, \varepsilon = 0.04$).

## Reproducibility

```bash
# Requires Python 3.10+, numpy, sympy
python3 verify/verify_sinkhorn_stalling.py --read-only
```

Omit `--read-only` to regenerate `verify/verification_receipt.json`.

## License & Citation

Dual-licensed under `Apache-2.0` (code) and `CC-BY-4.0` (manuscript prose); see `LICENSE` and `CITATION.cff`.

## AI-Assistance and Reproducible Verification Disclosure

Portions of the symbolic exploration, numerical benchmarking scripts, and manuscript preparation were assisted by custom locally trained reasoning models and an automated verification harness developed by the author, alongside general-purpose large language model assistants (Gemini and Claude). All proofs are self-contained and every symbolic identity, $2\times 2$ sweep, Jensen-bias measurement, and multidimensional OT benchmark is independently reproduced by `verify/verify_sinkhorn_stalling.py`; none of these models or tools are required to verify any result in the paper.
